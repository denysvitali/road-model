//! Which road the car was on at each moment, and where things are along it.

use crate::osm::{Roads, Way};
use crate::track::{LocalFrame, Pose};

/// Usual distance of the car from the middle of a road as it is mapped, metres. GPS and map
/// errors, and lanes.
const ASIDE: f64 = 6.0;
/// Roads farther away don't come into question.
const REACH: f64 = 30.0;
/// Usual difference between the car's heading and the road's, radians, and the largest.
const TURN: f64 = 0.15;
const MAX_TURN: f64 = 0.9;
/// Price of going on to a road that touches the last one, of jumping to one that doesn't, and of
/// driving the wrong way. Being off by the usual distance costs 0.5.
const NEXT: f64 = 0.7;
const JUMP: f64 = 7.0;
const WRONG_WAY: f64 = 12.0;
/// Price of being on no mapped road.
const NOWHERE: f64 = 9.0;

/// A place relative to a road.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// Index into the ways.
    pub way: usize,
    /// Metres along the way from its first node.
    pub along: f64,
    /// Metres to the right of the way, seen in its own direction.
    pub right: f64,
    /// Direction of the way there, clockwise from north, radians.
    pub direction: f64,
}

/// The nearest place on a way.
pub fn project(way: usize, line: &Way, at: (f64, f64)) -> Option<Spot> {
    let ground = LocalFrame::new(at.0, at.1);
    let points: Vec<_> = line.line.iter().map(|p| ground.to_local(p.0, p.1)).collect();
    let mut best: Option<(f64, Spot)> = None;
    let mut before = 0.0;
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy);
        if length < 1e-6 {
            continue;
        }
        // The place itself is the origin.
        let part = (-(a[0] * dx + a[1] * dy) / (length * length)).clamp(0.0, 1.0);
        let near = [a[0] + part * dx, a[1] + part * dy];
        let distance = near[0].hypot(near[1]);
        if best.as_ref().is_none_or(|(least, _)| distance < *least) {
            let side = -(near[0] * dy - near[1] * dx);
            let spot =
                Spot { way, along: before + part * length, right: distance.copysign(side), direction: dx.atan2(dy) };
            best = Some((distance, spot));
        }
        before += length;
    }
    best.map(|(_, spot)| spot)
}

/// Difference of two directions, -π to π.
fn turn(from: f64, to: f64) -> f64 {
    (to - from + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// Whether the car goes along the way (or against it).
pub fn is_forward(spot: &Spot, heading_deg: f64) -> bool {
    turn(spot.direction, heading_deg.to_radians()).abs() < std::f64::consts::FRAC_PI_2
}

/// The likeliest road at each pose (Viterbi). `None` where the car was off all roads.
pub fn route(roads: &Roads, poses: &[Pose]) -> Vec<Option<Spot>> {
    // Boxes around the ways, to skip far ones quickly.
    const MARGIN: f64 = 0.0005;
    let boxes: Vec<_> = roads
        .ways
        .iter()
        .map(|way| {
            let edge = |f: fn(f64, f64) -> f64, from: f64| {
                way.line.iter().fold((from, from), |e, p| (f(e.0, p.0), f(e.1, p.1)))
            };
            (edge(f64::min, f64::MAX), edge(f64::max, f64::MIN))
        })
        .collect();
    // Per pose the choices, each with its price so far and the choice before.
    let mut steps: Vec<Vec<(Option<Spot>, f64, usize)>> = Vec::with_capacity(poses.len());
    for pose in poses {
        let (latitude, longitude) = (pose.latitude, pose.longitude);
        let mut choices = vec![(None, NOWHERE)];
        for (i, (low, high)) in boxes.iter().enumerate() {
            let near = latitude > low.0 - MARGIN
                && latitude < high.0 + MARGIN
                && longitude > low.1 - MARGIN
                && longitude < high.1 + MARGIN;
            let Some(spot) = near.then(|| project(i, &roads.ways[i], (latitude, longitude))).flatten() else {
                continue;
            };
            let off = turn(spot.direction, pose.heading_deg.to_radians()).abs();
            let forward = off < std::f64::consts::FRAC_PI_2;
            let off = if forward { off } else { std::f64::consts::PI - off };
            if spot.right.abs() > REACH || off > MAX_TURN {
                continue;
            }
            let oneway = roads.ways[i].oneway();
            let wrong = oneway != 0 && forward != (oneway > 0);
            let price = (spot.right / ASIDE).powi(2) / 2.0 + (off / TURN).powi(2) / 2.0;
            choices.push((Some(spot), price + if wrong { WRONG_WAY } else { 0.0 }));
        }
        let step = choices.into_iter().map(|(spot, price)| {
            let Some(last) = steps.last() else { return (spot, price, 0) };
            let change = |from: &Option<Spot>| match (from, &spot) {
                (Some(a), Some(b)) if a.way == b.way => 0.0,
                (Some(a), Some(b)) => {
                    let (a, b) = (&roads.ways[a.way], &roads.ways[b.way]);
                    let touch = a.id == b.id || a.nodes.iter().any(|node| b.nodes.contains(node));
                    if touch { NEXT } else { JUMP }
                }
                (None, None) => 0.0,
                _ => JUMP / 2.0,
            };
            let before = last.iter().enumerate().map(|(i, (from, so_far, _))| (so_far + change(from), i));
            let (so_far, i) = before.min_by(|a, b| a.0.total_cmp(&b.0)).expect("there is always the choice of no road");
            (spot, so_far + price, i)
        });
        let step = step.collect();
        steps.push(step);
    }
    let mut route = vec![None; steps.len()];
    let cheapest = steps.last().and_then(|last| (0..last.len()).min_by(|&a, &b| last[a].1.total_cmp(&last[b].1)));
    let Some(mut choice) = cheapest else { return route };
    for (step, spot) in steps.iter().zip(&mut route).rev() {
        (*spot, choice) = (step[choice].0, step[choice].2);
    }
    route
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;

    fn way(id: i64, nodes: &[i64], line: &[[f64; 2]], tags: &[(&str, &str)]) -> Way {
        let ground = LocalFrame::new(46.0, 9.0);
        let tags = tags.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Way { id, tags, nodes: nodes.to_vec(), line: line.iter().map(|p| ground.to_global(*p)).collect() }
    }

    fn drive(places: &[[f64; 2]]) -> Vec<Pose> {
        let ground = LocalFrame::new(46.0, 9.0);
        let heading = |i: usize| {
            let (a, b) = (places[i.min(places.len() - 2)], places[i.min(places.len() - 2) + 1]);
            (b[0] - a[0]).atan2(b[1] - a[1]).to_degrees()
        };
        let pose = |(i, p): (usize, &[f64; 2])| {
            let (latitude, longitude) = ground.to_global(*p);
            let heading_deg = heading(i);
            Pose { time: i as f64, unix: None, latitude, longitude, heading_deg, telemetry: Telemetry::default() }
        };
        places.iter().enumerate().map(pose).collect()
    }

    #[test]
    fn sides_and_distance_along() {
        let road = way(1, &[1, 2, 3], &[[0.0, 0.0], [0.0, 100.0], [100.0, 100.0]], &[]);
        let ground = LocalFrame::new(46.0, 9.0);
        let spot = project(0, &road, ground.to_global([4.0, 30.0])).unwrap();
        assert!((spot.along - 30.0).abs() < 0.01 && (spot.right - 4.0).abs() < 0.01 && spot.direction.abs() < 1e-6);
        let spot = project(0, &road, ground.to_global([50.0, 103.0])).unwrap();
        assert!((spot.along - 150.0).abs() < 0.01 && (spot.right + 3.0).abs() < 0.01, "{spot:?}");
        assert!(is_forward(&spot, 100.0) && !is_forward(&spot, 270.0));
    }

    #[test]
    fn stays_on_its_road() {
        // Two carriageways 12 m apart, mapped in their directions, and a road that crosses.
        let roads = Roads {
            ways: vec![
                way(1, &[1, 2], &[[0.0, 0.0], [0.0, 300.0]], &[("oneway", "yes")]),
                way(2, &[3, 4], &[[-12.0, 300.0], [-12.0, 0.0]], &[("oneway", "yes")]),
                way(3, &[5, 6], &[[-100.0, 150.0], [100.0, 150.0]], &[]),
            ],
            points: vec![],
        };
        // GPS puts the car nearer to the wrong one for a while.
        let places: Vec<_> = (0..14).map(|i| [if (5..9).contains(&i) { -7.0 } else { 2.0 }, 20.0 * i as f64]).collect();
        let found = route(&roads, &drive(&places));
        assert!(found.iter().all(|spot| spot.is_some_and(|s| s.way == 0)), "{found:?}");
        // Far from everything there is no road.
        let away: Vec<_> = (0..6).map(|i| [500.0, 20.0 * i as f64]).collect();
        assert!(route(&roads, &drive(&away)).iter().all(Option::is_none));
    }
}
