//! Compares the number of lanes beside the car with the one in OpenStreetMap.

use std::collections::BTreeMap;
use std::fmt;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::compare::{distance, seen_from};
use crate::osm::{Roads, Way};
use crate::route::route;
use crate::track::Pose;

/// Lanes are looked for this far to either side of the car, metres.
const ASIDE: f64 = 15.0;
/// The distance driven is off by this much at most, metres: times in the GeoJSON are rounded to
/// 0.1 s, and bends are cut a bit.
const SLACK: f64 = 15.0;

/// Frames on one kind of road.
#[derive(Default, Debug, PartialEq)]
pub struct Count {
    pub frames: usize,
    pub right: usize,
    /// Right, or off by one.
    pub close: usize,
    /// Without any lane.
    pub none: usize,
}

/// By `highway` and `lanes`.
#[derive(Debug, PartialEq)]
pub struct Counts(BTreeMap<(String, usize), Count>);

struct Lane {
    line: Vec<(f64, f64)>,
    /// Metres the car had driven at the middle of the lane, and half the length of the lane.
    middle: f64,
    half: f64,
}

/// Takes the output of `markings` for the whole drive: a frame without a lane counts as wrong.
pub fn count(json: &Value, roads: &Roads, poses: &[Pose]) -> Result<Counts> {
    let driven: Vec<f64> = poses
        .iter()
        .scan(None, |last: &mut Option<((f64, f64), f64)>, pose| {
            let at = (pose.latitude, pose.longitude);
            let so_far = last.map_or(0.0, |(before, so_far)| so_far + distance(before, at));
            *last = Some((at, so_far));
            Some(so_far)
        })
        .collect();
    let features = json["features"].as_array().context("not a GeoJSON feature collection")?;
    let lanes = features.iter().filter(|f| f["properties"]["kind"] == "lane");
    let lanes = lanes.map(|f| read(f, poses, &driven).context("lane without line, time or length"));
    let lanes = lanes.collect::<Result<Vec<_>>>()?;

    let mut counts = BTreeMap::<_, Count>::new();
    for ((pose, spot), driven) in poses.iter().zip(route(roads, poses)).zip(&driven) {
        let Some(way) = spot.map(|spot| &roads.ways[spot.way]) else { continue };
        let Some(mapped) = painted_lanes(way) else { continue };
        // The car may come by again, so a lane has to be from this time.
        let now = lanes.iter().filter(|lane| (lane.middle - driven).abs() <= lane.half + SLACK);
        let seen = now.filter(|lane| is_beside(&lane.line, pose)).count();
        let count = counts.entry((way.tag("highway").unwrap_or_default().to_owned(), mapped)).or_default();
        count.frames += 1;
        count.right += usize::from(seen == mapped);
        count.close += usize::from(seen.abs_diff(mapped) <= 1);
        count.none += usize::from(seen == 0);
    }
    Ok(Counts(counts))
}

fn read(feature: &Value, poses: &[Pose], driven: &[f64]) -> Option<Lane> {
    let points = feature["geometry"]["coordinates"].as_array()?;
    let line = points.iter().map(|p| Some((p[1].as_f64()?, p[0].as_f64()?))).collect::<Option<_>>()?;
    let time = feature["properties"]["time_s"].as_f64()?;
    let next = poses.partition_point(|p| p.time < time);
    let middle = match (next.checked_sub(1), poses.get(next)) {
        (Some(last), Some(pose)) => {
            let part = (time - poses[last].time) / (pose.time - poses[last].time);
            driven[last] + part * (driven[next] - driven[last])
        }
        (None, _) => *driven.first()?,
        (_, None) => *driven.last()?,
    };
    Some(Lane { line, middle, half: feature["properties"]["length_m"].as_f64()? / 2.0 })
}

/// Lanes of both directions, unless nobody knows or they aren't painted.
fn painted_lanes(way: &Way) -> Option<usize> {
    let lanes = way.tag("lanes")?.parse().ok()?;
    (lanes > 0 && way.tag("lane_markings") != Some("no")).then_some(lanes)
}

/// Whether a line passes the car on its left or right.
fn is_beside(line: &[(f64, f64)], pose: &Pose) -> bool {
    let mut points = line.iter().map(|&at| seen_from(pose, at));
    let Some(mut last) = points.next() else { return false };
    points.any(|next| {
        let [a, b] = [std::mem::replace(&mut last, next), next];
        // Lanes that follow each other don't both count where they meet.
        (a[1] < 0.0) != (b[1] < 0.0) && (a[0] - a[1] * (b[0] - a[0]) / (b[1] - a[1])).abs() < ASIDE
    })
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<16}{:>5}{:>8}{:>8}{:>12}{:>9}", "road", "lanes", "frames", "right", "off by <=1", "no lane")?;
        for ((highway, lanes), count) in &self.0 {
            let share = |part: usize| 100.0 * part as f64 / count.frames as f64;
            let (right, close, none) = (share(count.right), share(count.close), share(count.none));
            write!(f, "\n{highway:<16}{lanes:>5}{:>8}{right:>7.0}%{close:>11.0}%{none:>8.0}%", count.frames)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::LocalFrame;
    use serde_json::json;

    fn road(id: i64, nodes: [i64; 2], along: [f64; 2], tags: &[(&str, &str)]) -> Way {
        let ground = LocalFrame::new(46.0, 9.0);
        let tags = tags.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Way { id, tags, nodes: nodes.to_vec(), line: along.map(|north| ground.to_global([0.0, north])).to_vec() }
    }

    /// Frames 10 m and 1 s apart on a road to the north.
    fn drive(along: impl Iterator<Item = (f64, f64)>) -> Vec<Pose> {
        let ground = LocalFrame::new(46.0, 9.0);
        along
            .enumerate()
            .map(|(i, (north, heading_deg))| {
                let (latitude, longitude) = ground.to_global([0.0, north]);
                Pose { time: i as f64, unix: None, latitude, longitude, heading_deg, telemetry: Default::default() }
            })
            .collect()
    }

    fn lane(kind: &str, east: f64, [from, to]: [f64; 2], time: f64) -> Value {
        let ground = LocalFrame::new(46.0, 9.0);
        let at = |north: f64| {
            let (latitude, longitude) = ground.to_global([east, north]);
            json!([longitude, latitude])
        };
        json!({
            "geometry": { "type": "LineString", "coordinates": [at(from), at(to)] },
            "properties": { "kind": kind, "length_m": to - from, "time_s": time },
        })
    }

    #[test]
    fn counts_lanes_beside_the_car() {
        let roads = Roads {
            ways: vec![
                road(1, [1, 2], [-50.0, 195.0], &[("highway", "motorway"), ("lanes", "2")]),
                road(2, [2, 3], [195.0, 450.0], &[("highway", "service")]),
            ],
            points: vec![],
        };
        let poses = drive((0..40).map(|i| (10.0 * f64::from(i), 0.0)));
        // The car's lane comes in two pieces that meet at a frame. The one beside it ends early.
        let found = json!({ "features": [
            lane("lane", 0.0, [-5.0, 100.0], 4.75),
            lane("lane", 0.0, [100.0, 155.0], 12.75),
            lane("lane", 3.5, [-5.0, 55.0], 2.5),
            lane("shoulder", 7.0, [-5.0, 155.0], 7.5),
            lane("lane", 40.0, [-5.0, 155.0], 7.5),
        ] });
        let counts = count(&found, &roads, &poses).unwrap();
        // Nothing is known about the second road.
        let expected = Count { frames: 20, right: 6, close: 16, none: 4 };
        assert_eq!(counts.0, [(("motorway".to_owned(), 2), expected)].into());
    }

    #[test]
    fn lanes_of_another_time_do_not_count() {
        let tags = [("highway", "primary"), ("lanes", "2")];
        let roads = Roads { ways: vec![road(1, [1, 2], [-50.0, 450.0], &tags)], points: vec![] };
        // There and back, seeing both lanes each time.
        let there = (0..40).map(|i| (10.0 * f64::from(i), 0.0));
        let poses = drive(there.clone().chain(there.rev().map(|(north, _)| (north, 180.0))));
        let whole = [-5.0, 395.0];
        let found = json!({ "features": [
            lane("lane", 0.0, whole, 19.5), lane("lane", -3.5, whole, 19.5),
            lane("lane", 0.0, whole, 59.5), lane("lane", 3.5, whole, 59.5),
        ] });
        let counts = count(&found, &roads, &poses).unwrap();
        let Count { frames, right, .. } = counts.0[&("primary".to_owned(), 2)];
        // Only where the car turns are both times near.
        assert!(frames == 80 && right >= 76, "{right} of {frames}");
    }

    #[test]
    fn only_painted_lanes_with_a_number() {
        let lanes = |tags: &[(&str, &str)]| painted_lanes(&road(1, [1, 2], [0.0, 1.0], tags));
        assert_eq!(lanes(&[("lanes", "3")]), Some(3));
        assert_eq!(lanes(&[("lanes", "2"), ("lane_markings", "no")]), None);
        assert_eq!(lanes(&[("lanes", "1.5")]), None);
        assert_eq!(lanes(&[]), None);
    }
}
