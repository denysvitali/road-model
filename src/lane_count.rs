//! Count lanes beside the car from the geometry of a whole drive.

use anyhow::{Context, Result};
use serde_json::Value;

use crate::compare::{distance, seen_from};
use crate::track::Pose;

/// Lanes are looked for this far to either side of the car, metres.
const ASIDE: f64 = 15.0;
/// The distance driven is off by this much at most, metres: times in the GeoJSON are rounded to
/// 0.1 s, and bends are cut a bit.
const SLACK: f64 = 15.0;

struct Lane {
    line: Vec<(f64, f64)>,
    /// Metres the car had driven at the middle of the lane, and half the length of the lane.
    middle: f64,
    half: f64,
}

/// The raw count and an estimate from nearby frames, in pose order.
pub struct Estimate {
    pub raw: usize,
    pub lanes: usize,
}

pub fn estimate(json: &Value, poses: &[Pose]) -> Result<Vec<Estimate>> {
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

    let mut frames: Vec<_> = poses
        .iter()
        .zip(&driven)
        .map(|(pose, driven)| {
            // The car may come by again, so a lane has to be from this time.
            let now = lanes.iter().filter(|lane| (lane.middle - driven).abs() <= lane.half + SLACK);
            let seen = now.filter(|lane| is_beside(&lane.line, pose)).count();
            Estimate { raw: seen, lanes: seen }
        })
        .collect();
    // Stay on one continuous stretch, even if the car returns to the same spot.
    let mut start = 0;
    for run in poses
        .chunk_by(|a, b| b.time - a.time < 4.0 && distance((a.latitude, a.longitude), (b.latitude, b.longitude)) < 60.0)
    {
        let end = start + run.len();
        smooth(&mut frames[start..end], &driven[start..end], run);
        start = end;
    }
    Ok(frames)
}

/// A median ignores brief misses. On a fast road look farther when the
/// nearby frames disagree, unless they show a widening. Distant lanes
/// at the edge of the picture are easily lost.
fn smooth(frames: &mut [Estimate], driven: &[f64], poses: &[Pose]) {
    let mut votes = Vec::with_capacity(65);
    for i in 0..frames.len() {
        for (neighbours, reach, local) in [(12, 200.0, true), (32, 600.0, false)] {
            votes.clear();
            let start = i.saturating_sub(neighbours);
            let end = (i + neighbours + 1).min(frames.len());
            for j in start..end {
                if (poses[i].time - poses[j].time).abs() <= 20.0
                    && (driven[i] - driven[j]).abs() <= reach
                    && frames[j].raw != 0
                {
                    votes.push(frames[j].raw);
                }
            }
            if votes.len() < 3 {
                break;
            }
            votes.sort_unstable();
            // Of all integer medians, keep the one nearest the raw count.
            let median = frames[i].raw.clamp(votes[(votes.len() - 1) / 2], votes[votes.len() / 2]);
            let agree = votes.iter().filter(|&&v| v == median).count() * 3 >= votes.len() * 2;
            if local || agree {
                frames[i].lanes = median;
            }
            if poses[i].telemetry.speed_mps < 22.0 || median >= 4 || agree {
                break;
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;

    fn road(counts: &[usize]) -> Vec<usize> {
        let mut frames: Vec<_> = counts.iter().map(|&raw| Estimate { raw, lanes: raw }).collect();
        let driven: Vec<_> = (0..counts.len()).map(|i| i as f64 * 20.0).collect();
        let poses: Vec<_> = driven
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
        smooth(&mut frames, &driven, &poses);
        frames.into_iter().map(|frame| frame.lanes).collect()
    }

    #[test]
    fn missing_lanes_and_brief_extra_lanes() {
        assert_eq!(road(&[3, 3, 0, 3, 4, 3, 2, 3, 3]), [3; 9]);
        assert_eq!(road(&[0, 0, 3, 0]), [0, 0, 3, 0]);
        assert_eq!(road(&[0; 20]), [0; 20]);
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
    fn a_fourth_lane_can_come_and_go() {
        let mut lanes = [3; 81];
        lanes[32..49].fill(4);
        assert_eq!(road(&lanes), lanes);
    }
}
