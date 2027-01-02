//! Count lanes beside the car from a whole drive's geometry and optionally its images.

use anyhow::{Context, Result};
use serde_json::Value;

use crate::compare::{distance, seen_from};
use crate::track::Pose;

mod dashes;

#[derive(Clone, Copy)]
pub enum Check<'a> {
    None,
    /// Infer lanes beyond dashes from the fitted markings alone.
    BeyondDashes,
    /// Look for the repeating pattern in keyframes from this video.
    Image(&'a std::path::Path),
}

/// Lanes are looked for this far to either side of the car, metres.
const ASIDE: f64 = 15.0;
/// The distance driven is off by this much at most, metres: times in the GeoJSON are rounded to
/// 0.1 s, and bends are cut a bit.
const SLACK: f64 = 15.0;
/// Minimum speed for motorway width and longer smoothing windows, m/s.
const FAST: f64 = 22.0;
/// Frames and metres to either side, along the same stretch.
const LOCAL: (usize, f64) = (12, 200.0);
const FAR: (usize, f64) = (32, 600.0);
/// Two lane centrelines closer than this overlap on the same lane, metres.
const OVERLAP: f64 = 1.8;

/// Minimum length of a motorway edge line used to bound the carriageway, metres.
const EDGE: f64 = 100.0;

struct Path {
    line: Vec<(f64, f64)>,
    /// Metres the car had driven at the middle of the lane, and half the length of the lane.
    middle: f64,
    half: f64,
}

struct LanePath {
    path: Path,
    half_width: f64,
    long: bool,
    left_solid: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Stripe {
    Edge,
    Solid,
    Yellow,
    Divider,
    LongDivider,
    Other,
}

impl Stripe {
    fn is_solid(self) -> bool {
        matches!(self, Self::Edge | Self::Solid | Self::Yellow)
    }

    fn is_divider(self) -> bool {
        matches!(self, Self::Divider | Self::LongDivider)
    }

    fn from_properties(p: &Value) -> Self {
        if p["pattern"] == "solid" {
            if p["colour"] == "yellow" {
                return Self::Yellow;
            }
            if p["length_m"].as_f64().is_some_and(|l| l >= EDGE) {
                return Self::Edge;
            }
            return Self::Solid;
        }
        // A motorway dash repeats about every 12 to 18 m. In glare one
        // or more periods can go missing. Reject short edge dashes and
        // long pieces of a broken solid line.
        if p["pattern"] == "dashed"
            && let (Some(dash), Some(gap)) = (p["dash_m"].as_f64(), p["gap_m"].as_f64())
            && (1.5..=8.0).contains(&dash)
            && (5.0..=60.0).contains(&gap)
            && dash + gap >= 10.0
        {
            return if dash <= 6.0 { Self::Divider } else { Self::LongDivider };
        }
        Self::Other
    }
}

#[derive(Default)]
struct Span {
    lanes: usize,
    /// A pair of solid edges can rule out a wider road.
    edges: Option<usize>,
    /// Minimum count implied by the dashes, if other frames support it.
    divided: usize,
}

/// The raw count and an estimate from nearby frames, in pose order.
pub struct Estimate {
    pub raw: usize,
    pub lanes: usize,
}

pub fn estimate(json: &Value, poses: &[Pose], check: Check<'_>) -> Result<Vec<Estimate>> {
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
    let lanes = lanes.map(|f| {
        let path = read(f, poses, &driven).context("lane without line, time or length")?;
        let p = &f["properties"];
        let half_width = p["width_m"].as_f64().unwrap_or(3.75) / 2.0;
        let long = path.half * 2.0 >= EDGE;
        Ok(LanePath { path, half_width, long, left_solid: p["left"] == "solid" })
    });
    let lanes = lanes.collect::<Result<Vec<_>>>()?;
    let lines: Vec<_> = features
        .iter()
        .filter_map(|f| {
            let p = &f["properties"];
            if p["kind"] != "marking" || p["class"] != "lane" || p["length_m"].as_f64()? < 40.0 {
                return None;
            }
            Some((read(f, poses, &driven)?, Stripe::from_properties(p)))
        })
        .collect();

    let mut frames: Vec<_> = poses
        .iter()
        .zip(&driven)
        .map(|(pose, driven)| {
            let seen = if pose.telemetry.speed_mps >= FAST {
                let stripes: Vec<_> =
                    lines.iter().filter_map(|(line, stripe)| Some((beside(line, pose, *driven)?, *stripe))).collect();
                let here: Vec<_> = lanes
                    .iter()
                    .filter_map(|lane| {
                        Some((beside(&lane.path, pose, *driven)?, lane.half_width, lane.long, lane.left_solid))
                    })
                    .collect();
                carriageway_lanes(&here, &stripes)
            } else {
                lanes.iter().filter(|lane| beside(&lane.path, pose, *driven).is_some()).count()
            };
            Estimate { raw: seen, lanes: seen }
        })
        .collect();
    let sights = match check {
        Check::Image(video) => dashes::read(video, poses)?,
        _ => Vec::new(),
    };
    let spans: Vec<_> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            span(&lines, &poses[i], driven[i], f.raw, |stripes| match check {
                Check::None => 0,
                Check::BeyondDashes => beyond_dashes(stripes),
                Check::Image(_) => sights[i].lanes(stripes),
            })
        })
        .collect();
    // Stay on one continuous stretch, even if the car returns to the same spot.
    let mut start = 0;
    for run in poses
        .chunk_by(|a, b| b.time - a.time < 4.0 && distance((a.latitude, a.longitude), (b.latitude, b.longitude)) < 60.0)
    {
        let end = start + run.len();
        smooth(&mut frames[start..end], &driven[start..end], run, &spans[start..end], check);
        start = end;
    }
    Ok(frames)
}

/// A median ignores brief misses. On a fast road look farther when the
/// nearby frames disagree, unless they show a widening. Distant lanes
/// at the edge of the picture are easily lost.
fn smooth(frames: &mut [Estimate], driven: &[f64], poses: &[Pose], spans: &[Span], check: Check<'_>) {
    let nearby = |i: usize, (neighbours, reach): (usize, f64)| {
        let start = i.saturating_sub(neighbours);
        let end = (i + neighbours + 1).min(poses.len());
        (start..end)
            .filter(move |&j| (poses[i].time - poses[j].time).abs() <= 20.0 && (driven[i] - driven[j]).abs() <= reach)
    };
    for (i, frame) in frames.iter_mut().enumerate() {
        frame.lanes = spans[i].lanes;
        if matches!(check, Check::BeyondDashes) && poses[i].telemetry.speed_mps >= FAST {
            let least = repeated::<2>(nearby(i, FAR).map(|j| &spans[j]));
            frame.lanes = frame.lanes.max(least);
        }
    }
    let mut votes = Vec::with_capacity(2 * FAR.0 + 1);
    let evidence: Vec<_> = frames.iter().map(|f| f.lanes).collect();
    for i in 0..frames.len() {
        let fast = poses[i].telemetry.speed_mps >= FAST;
        for (window, local) in [(LOCAL, true), (FAR, false)] {
            votes.clear();
            votes.extend(nearby(i, window).map(|j| evidence[j]).filter(|&count| count != 0));
            if votes.len() < 3 {
                if local && fast {
                    continue;
                }
                break;
            }
            votes.sort_unstable();
            // Of all integer medians, keep the one nearest the raw count.
            let median = frames[i].raw.clamp(votes[(votes.len() - 1) / 2], votes[votes.len() / 2]);
            let agree = votes.iter().filter(|&&v| v == median).count() * 3 >= votes.len() * 2;
            if local || (agree && median > frames[i].lanes) {
                frames[i].lanes = median;
            }
            if !fast || agree {
                break;
            }
        }
        // Only apply an image-based lower bound locally, after smoothing,
        // so a distant median cannot carry these votes onto a ramp.
        if matches!(check, Check::Image(_)) && poses[i].telemetry.speed_mps >= FAST {
            let least = repeated::<3>(nearby(i, LOCAL).map(|j| &spans[j]));
            frames[i].lanes = frames[i].lanes.max(least);
        }
    }
}

/// Count distinct lanes within the local motorway carriageway, ignoring lanes beyond
/// a long solid white edge that bounds a lane with a dashed divider on the inside.
fn carriageway_lanes(here: &[(f64, f64, bool, bool)], stripes: &[(f64, Stripe)]) -> usize {
    let has =
        |at: f64, want: fn(Stripe) -> bool| stripes.iter().any(|&(sx, kind)| want(kind) && (sx - at).abs() <= 0.7);
    let left_edge = here
        .iter()
        .filter(|&&(x, hw, long, ls)| {
            x <= 1.5
                && has(x + hw, Stripe::is_divider)
                && (has(x - hw, |s| s == Stripe::Edge)
                    || (long && ls && !has(x - hw, |s| s.is_divider() || s == Stripe::Yellow)))
        })
        .map(|&(x, hw, ..)| x - hw)
        .fold(f64::NEG_INFINITY, f64::max);
    let right_edge = here
        .iter()
        .filter(|&&(x, hw, ..)| x >= -1.5 && has(x - hw, Stripe::is_divider) && has(x + hw, |s| s == Stripe::Edge))
        .map(|&(x, hw, ..)| x + hw)
        .fold(f64::INFINITY, f64::min);
    let mut xs: Vec<f64> = here.iter().map(|&(x, ..)| x).filter(|&x| x >= left_edge && x <= right_edge).collect();
    distinct_lanes(&mut xs)
}

/// Count distinct lanes, merging overlapping duplicates closer than [`OVERLAP`].
fn distinct_lanes(xs: &mut [f64]) -> usize {
    xs.sort_by(f64::total_cmp);
    let mut count = 0;
    let mut last = f64::NEG_INFINITY;
    for &x in xs.iter() {
        if x - last >= OVERLAP {
            count += 1;
            last = x;
        }
    }
    count
}

/// A distant divider may appear only briefly. Take the highest lower
/// bound supported by N frames, unless a pair of edges contradicts it.
fn repeated<'a, const N: usize>(spans: impl Iterator<Item = &'a Span>) -> usize {
    let mut highest = [0; N];
    let mut limit = usize::MAX;
    for span in spans {
        if let Some(edges) = span.edges {
            limit = limit.min(edges);
        }
        if span.divided > highest[0] {
            highest[0] = span.divided;
            highest.sort_unstable();
        }
    }
    if highest[0] <= limit { highest[0] } else { 0 }
}

fn read(feature: &Value, poses: &[Pose], driven: &[f64]) -> Option<Path> {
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
    Some(Path { line, middle, half: feature["properties"]["length_m"].as_f64()? / 2.0 })
}

/// On a fast road, an unseen dash can break up a row of lanes. Use the
/// distance between lines across the car when it fits whole motorway lanes.
fn span(
    lines: &[(Path, Stripe)],
    pose: &Pose,
    driven: f64,
    seen: usize,
    divided: impl FnOnce(&[(f64, Stripe)]) -> usize,
) -> Span {
    if pose.telemetry.speed_mps < FAST {
        return Span { lanes: seen, ..Default::default() };
    }
    let mut stripes = Vec::new();
    let mut crossing = false;
    for (line, stripe) in lines {
        let Some(x) = beside(line, pose, driven) else { continue };
        if x.abs() < 0.8 {
            crossing = true;
        } else {
            stripes.push((x, *stripe));
        }
    }
    // Two solid edges bound the road. Otherwise the span only gives a
    // lower bound, since more lanes can lie beyond the dashes.
    let mut between_edges = None;
    let mut narrow = false;
    let mut least = seen;
    for &(l, left) in stripes.iter().filter(|(x, _)| *x < 0.0) {
        for &(r, right) in stripes.iter().filter(|(x, _)| *x > 0.0) {
            let Some(lanes) = fits(r - l) else { continue };
            if left.is_solid() && right.is_solid() {
                // A single lane between solids can be a ramp or just a
                // restriction on changing lanes. Only veto extra lanes.
                if lanes == 1 {
                    narrow = true;
                } else {
                    between_edges = Some(lanes.min(between_edges.unwrap_or(lanes)));
                }
            }
            if lanes >= 2 {
                least = least.max(lanes);
            }
        }
    }
    Span {
        lanes: between_edges.unwrap_or(least),
        edges: if narrow { Some(1) } else { between_edges },
        divided: if crossing { 0 } else { divided(&stripes) },
    }
}

fn fits(width: f64) -> Option<usize> {
    let lanes = (width / 3.75).round();
    (lanes >= 1.0 && (3.4..=4.05).contains(&(width / lanes))).then_some(lanes as usize)
}

/// A solid edge can leave too little room for a lane beyond the divider.
fn room_beyond(x: f64, stripes: &[(f64, Stripe)]) -> bool {
    !stripes.iter().any(|&(y, kind)| kind.is_solid() && x.signum() == y.signum() && y.abs() < x.abs() + 2.0)
}

/// A divider beside the car means at least two lanes. Two dividers
/// in the same frame have another lane outside each, even when both
/// are on the same side of the car, provided a divider lies beside the car.
fn beyond_dashes(stripes: &[(f64, Stripe)]) -> usize {
    // Look only as far as the second divider. Leave room for the
    // outside lane before a solid edge, and ignore paint beyond it.
    let mut dividers: Vec<f64> = Vec::new();
    let mut near = false;
    for &(x, stripe) in stripes {
        if stripe != Stripe::Divider || x.abs() > 6.5 {
            continue;
        }
        if !room_beyond(x, stripes) {
            continue;
        }
        near |= x.abs() <= 2.7;
        dividers.push(x);
    }
    if !near {
        return 0;
    }
    let mut least = 2;
    for (i, &x) in dividers.iter().enumerate() {
        for &y in &dividers[..i] {
            if let Some(lanes) = fits((x - y).abs()) {
                least = least.max(lanes + 2);
            }
        }
    }
    least
}

/// Metres to the right where the line passes the car on this visit.
fn beside(path: &Path, pose: &Pose, driven: f64) -> Option<f64> {
    if (path.middle - driven).abs() > path.half + SLACK {
        return None;
    }
    let mut points = path.line.iter().map(|&at| seen_from(pose, at));
    let mut last = points.next()?;
    points.find_map(|next| {
        let [a, b] = [std::mem::replace(&mut last, next), next];
        // Lanes that follow each other don't both count where they meet.
        if (a[1] < 0.0) == (b[1] < 0.0) {
            return None;
        }
        let x = a[0] - a[1] * (b[0] - a[0]) / (b[1] - a[1]);
        (x.abs() < ASIDE).then_some(x)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;

    fn drive(frames: usize, step: f64) -> (Vec<f64>, Vec<Pose>) {
        let driven: Vec<_> = (0..frames).map(|i| i as f64 * step).collect();
        let poses = driven
            .iter()
            .map(|d| Pose {
                time: d / 30.0,
                unix: None,
                latitude: 46.0,
                longitude: 9.0,
                heading_deg: 0.0,
                telemetry: Telemetry { speed_mps: 30.0, ..Default::default() },
            })
            .collect();
        (driven, poses)
    }

    fn road(counts: &[usize]) -> Vec<usize> {
        let mut frames: Vec<_> = counts.iter().map(|&raw| Estimate { raw, lanes: raw }).collect();
        let (driven, poses) = drive(counts.len(), 20.0);
        let spans: Vec<_> = counts.iter().map(|&lanes| Span { lanes, ..Default::default() }).collect();
        smooth(&mut frames, &driven, &poses, &spans, Check::None);
        frames.into_iter().map(|frame| frame.lanes).collect()
    }

    #[test]
    fn missing_lanes_and_brief_extra_lanes() {
        assert_eq!(road(&[3, 3, 0, 3, 4, 3, 2, 3, 3]), [3; 9]);
        assert_eq!(road(&[0, 0, 3, 0]), [0, 0, 3, 0]);
        assert_eq!(road(&[0; 20]), [0; 20]);
        // On a fast road, a long glare dropout can still recover from the wider agreed stretch.
        let mut glare = [3; 41];
        glare[10..31].fill(0);
        assert_eq!(road(&glare)[20], 3);
    }

    #[test]
    fn a_longer_stretch_can_settle_a_close_vote() {
        let mut counts = [3; 61];
        counts[24..37].fill(2);
        assert_eq!(road(&counts)[30], 3);
        counts[20..41].fill(2);
        assert_eq!(road(&counts)[30], 2);
    }

    #[test]
    fn a_third_or_fourth_lane_can_come_and_go() {
        for (base, wide) in [(2, 3), (3, 4)] {
            let mut lanes = [base; 81];
            lanes[32..49].fill(wide);
            assert_eq!(road(&lanes), lanes);
        }
    }

    #[test]
    fn overlapping_lanes_count_once() {
        assert_eq!(distinct_lanes(&mut [-1.16, -0.02, 3.69, 6.92]), 3);
        assert_eq!(distinct_lanes(&mut [-2.42, -0.58]), 2);
        assert_eq!(distinct_lanes(&mut []), 0);
    }

    #[test]
    fn carriageway_edges_exclude_oncoming_and_shoulder_lanes() {
        use Stripe::{Divider, Edge, LongDivider, Other, Yellow};
        let lp = |x, hw, long, ls| (x, hw, long, ls);
        // Two-lane motorway with an oncoming lane beyond the left solid white edge
        // and a hard shoulder beyond the right solid white edge.
        let lanes = [
            lp(-7.5, 1.9, true, false),
            lp(-3.75, 1.9, true, true),
            lp(0.0, 1.9, true, false),
            lp(3.75, 1.9, true, true),
        ];
        let stripes = [(-5.6, Edge), (-1.9, LongDivider), (1.9, Edge)];
        assert_eq!(carriageway_lanes(&lanes, &stripes), 2);
        // Brief marking break (Stripe::Other, e.g. metal guardrail) along a long left carriageway
        // edge lane still excludes the oncoming lane when a motorway divider bounds its inside.
        let broken = [(-5.6, Other), (-1.9, LongDivider), (1.9, Edge)];
        assert_eq!(carriageway_lanes(&lanes, &broken), 2);
        // Without a motorway divider on the inside, do not clip a real lane to the left.
        let non_divider = [(-5.6, Other), (-1.9, Other), (1.9, Edge)];
        assert_eq!(carriageway_lanes(&lanes, &non_divider), 4);
        // Roadworks solid yellow edge and solid interior lines must not clip interior lanes.
        let work_lanes = [lp(0.0, 1.7, true, true), lp(3.4, 1.7, true, true), lp(6.8, 1.7, true, true)];
        let work_stripes = [(-1.7, Yellow), (1.7, Edge), (5.1, Edge)];
        assert_eq!(carriageway_lanes(&work_lanes, &work_stripes), 3);
        // Auxiliary lane beyond a dashed divider on the right is kept.
        let aux_lanes = [lp(-3.75, 1.9, true, true), lp(0.0, 1.9, true, false), lp(3.75, 1.9, true, false)];
        let aux_stripes = [(-5.6, Edge), (-1.9, Divider), (1.9, Divider), (5.6, Edge)];
        assert_eq!(carriageway_lanes(&aux_lanes, &aux_stripes), 3);
    }

    #[test]
    fn count_the_lanes_outside_parallel_dividers() {
        use Stripe::{Divider, Solid};
        assert_eq!(beyond_dashes(&[(1.9, Divider)]), 2);
        assert_eq!(beyond_dashes(&[(5.6, Divider), (1.9, Divider)]), 3);
        assert_eq!(beyond_dashes(&[(-5.6, Divider), (1.9, Divider)]), 4);
        assert_eq!(beyond_dashes(&[(-5.6, Divider), (1.9, Divider), (5.6, Divider)]), 5);
        // Two distant stripes with no divider beside the car must not pair up.
        assert_eq!(beyond_dashes(&[(-5.6, Divider), (5.6, Divider)]), 0);
        // A distant stripe on its own, a shoulder and a badly spaced pair.
        assert_eq!(beyond_dashes(&[(5.6, Divider)]), 0);
        assert_eq!(beyond_dashes(&[(-1.9, Divider), (1.9, Solid), (5.6, Divider)]), 2);
        assert_eq!(beyond_dashes(&[(-1.9, Divider), (1.9, Divider), (2.8, Solid)]), 2);
        assert_eq!(beyond_dashes(&[(-1.9, Divider), (3.0, Divider)]), 2);
    }

    #[test]
    fn require_two_sightings_and_respect_narrower_edges() {
        let count = |divided, edges| Span { lanes: 1, divided, edges };
        let mut spans = [count(0, None), count(4, None), count(0, None)];
        assert_eq!(repeated::<2>(spans.iter()), 0);
        spans[2].divided = 3;
        assert_eq!(repeated::<2>(spans.iter()), 3);
        spans[0].edges = Some(2);
        assert_eq!(repeated::<2>(spans.iter()), 0);
    }

    #[test]
    fn image_votes_stay_local_and_out_of_the_median() {
        let (driven, mut poses) = drive(30, 25.0);
        poses[9].telemetry.speed_mps = 18.0;
        let mut spans: Vec<_> = poses.iter().map(|_| Span { lanes: 2, ..Default::default() }).collect();
        let counts = |spans: &[Span]| {
            let mut frames: Vec<_> = poses.iter().map(|_| Estimate { raw: 2, lanes: 2 }).collect();
            smooth(&mut frames, &driven, &poses, spans, Check::Image(std::path::Path::new("unused")));
            frames.into_iter().map(|f| f.lanes).collect::<Vec<_>>()
        };
        spans[10].divided = 4;
        spans[11].divided = 4;
        assert_eq!(counts(&spans), [2; 30]);
        spans[12].divided = 3;
        let got = counts(&spans);
        assert_eq!(got[9], 2);
        assert_eq!(got[10], 3);
        assert_eq!(got[18], 3);
        assert_eq!(got[19], 2);
        spans[16].edges = Some(2);
        assert_eq!(counts(&spans)[10], 2);
    }
}
