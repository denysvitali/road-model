//! Compares the number of lanes beside the car with the one in OpenStreetMap.

use std::collections::BTreeMap;
use std::fmt;

use anyhow::Result;
use serde_json::Value;

use crate::osm::{Roads, Way};
use crate::route::route;
use crate::track::Pose;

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
pub struct Counts {
    roads: BTreeMap<(String, usize), Count>,
    poses: usize,
    missing: usize,
}

/// Takes the output of `markings` for the whole drive: a frame without a lane counts as wrong.
pub fn count(json: &Value, roads: &Roads, poses: &[Pose], smooth: bool) -> Result<Counts> {
    let estimates = crate::lane_count::estimate(json, poses)?;
    let mut counts = BTreeMap::<_, Count>::new();
    let mut missing = 0;
    for (spot, estimate) in route(roads, poses).into_iter().zip(estimates) {
        let seen = if smooth { estimate.lanes } else { estimate.raw };
        missing += usize::from(seen == 0);
        let Some(way) = spot.map(|spot| &roads.ways[spot.way]) else { continue };
        let Some(mapped) = painted_lanes(way) else { continue };
        let count = counts.entry((way.tag("highway").unwrap_or_default().to_owned(), mapped)).or_default();
        count.frames += 1;
        count.right += usize::from(seen == mapped);
        count.close += usize::from(seen.abs_diff(mapped) <= 1);
        count.none += usize::from(seen == 0);
    }
    Ok(Counts { roads: counts, poses: poses.len(), missing })
}

/// Lanes of both directions, unless nobody knows or they aren't painted.
fn painted_lanes(way: &Way) -> Option<usize> {
    let lanes = way.tag("lanes")?.parse().ok()?;
    (lanes > 0 && way.tag("lane_markings") != Some("no")).then_some(lanes)
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<16}{:>5}{:>8}{:>8}{:>12}{:>9}", "road", "lanes", "frames", "right", "off by <=1", "no lane")?;
        let (mut frames, mut right, mut close, mut none) = (0, 0, 0, 0);
        for ((highway, lanes), count) in &self.roads {
            frames += count.frames;
            right += count.right;
            close += count.close;
            none += count.none;
            let share = |part: usize| 100.0 * part as f64 / count.frames as f64;
            let (right, close, none) = (share(count.right), share(count.close), share(count.none));
            write!(f, "\n{highway:<16}{lanes:>5}{:>8}{right:>7.0}%{close:>11.0}%{none:>8.0}%", count.frames)?;
        }
        write!(f, "\nTotal {frames} frames, {right} right, {close} off by at most one, {none} without a prediction")?;
        write!(
            f,
            "\n{} positioned frames, {} without a reference, {} without a prediction",
            self.poses,
            self.poses - frames,
            self.missing
        )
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
        let counts = count(&found, &roads, &poses, false).unwrap();
        // Nothing is known about the second road.
        let expected = Count { frames: 20, right: 6, close: 16, none: 4 };
        assert_eq!(counts.roads, [(("motorway".to_owned(), 2), expected)].into());
        assert_eq!((counts.poses, counts.missing), (40, 24));
    }

    #[test]
    fn motorway_edges_recover_a_missing_lane_and_exclude_a_shoulder() {
        let mut poses = drive((0..20).map(|i| (10.0 * f64::from(i), 0.0)));
        let edge = |east, pattern| {
            let mut line = lane("marking", east, [-5.0, 195.0], 9.5);
            line["properties"]["class"] = json!("lane");
            line["properties"]["pattern"] = json!(pattern);
            line
        };
        let found = json!({"features":[
            lane("lane", 0.0, [-5.0,195.0],9.5),
            edge(-9.375, "solid"), edge(1.875,"solid"), edge(5.625,"solid"),
        ]});
        let estimate = |poses: &[Pose]| crate::lane_count::estimate(&found, poses).unwrap();
        assert_eq!(estimate(&poses)[5].lanes, 1);
        for pose in &mut poses {
            pose.telemetry.speed_mps = 30.0;
        }
        assert!(estimate(&poses).iter().all(|e| e.raw == 1 && e.lanes == 3));
        let mut dashed = found;
        dashed["features"][2]["properties"]["pattern"] = json!("dashed");
        let estimates = crate::lane_count::estimate(&dashed, &poses).unwrap();
        assert!(estimates.iter().all(|e| e.lanes == 4));
    }

    fn stripe(east: f64, from: f64, dashes: Option<(f64, f64)>) -> Value {
        // Two frames on a road driven at 25 m/s.
        let mut line = lane("marking", east, [from, from + 50.0], (from + 25.0) / 25.0);
        let p = &mut line["properties"];
        p["class"] = json!("lane");
        if let Some((dash, gap)) = dashes {
            p["pattern"] = json!("dashed");
            p["dash_m"] = json!(dash);
            p["gap_m"] = json!(gap);
        } else {
            p["pattern"] = json!("solid");
        }
        line
    }

    #[test]
    fn brief_parallel_dashes_can_survive_a_long_gap_in_the_paint() {
        let mut poses = drive((0..50).map(|i| (25.0 * f64::from(i), 0.0)));
        let found = json!({"features":[
            lane("lane", 0.0, [-5.0, 1245.0], 24.8),
            stripe(1.875, 95.0, Some((4.5, 7.5))),
            stripe(5.625, 95.0, Some((3.0, 21.0))),
        ]});
        let counts = |poses: &[Pose]| crate::lane_count::estimate(&found, poses).unwrap();
        assert!(counts(&poses).iter().all(|e| e.lanes == 1));
        for pose in &mut poses {
            pose.telemetry.speed_mps = 25.0;
        }
        let estimates = counts(&poses);
        assert!(estimates.iter().all(|e| e.raw == 1));
        assert_eq!(estimates[16].lanes, 3);
        assert_eq!(estimates[45].lanes, 1);
        for pose in &mut poses[10..] {
            pose.time += 5.0;
        }
        assert_eq!(counts(&poses)[16].lanes, 1);
    }

    #[test]
    fn do_not_join_dashes_across_a_lane_change_or_widen_a_ramp() {
        let mut poses = drive((0..16).map(|i| (25.0 * f64::from(i), 0.0)));
        for pose in &mut poses {
            pose.telemetry.speed_mps = 25.0;
        }
        let count = |lines: Vec<Value>| {
            let mut features = vec![lane("lane", 0.0, [-5.0, 395.0], 7.8)];
            features.extend(lines);
            crate::lane_count::estimate(&json!({ "features": features }), &poses).unwrap()[8].lanes
        };
        let dash = Some((4.5, 7.5));
        assert_eq!(count(vec![stripe(-1.875, 45.0, dash), stripe(1.875, 245.0, dash)]), 2);
        assert_eq!(count(vec![stripe(1.875, 45.0, dash), stripe(0.1, 45.0, dash)]), 1);
        assert_eq!(count(vec![stripe(1.875, 45.0, Some((1.0, 0.75)))]), 1);
        assert_eq!(count(vec![stripe(1.875, 45.0, Some((7.5, 7.5)))]), 1);
        assert_eq!(count(vec![stripe(1.875, 45.0, dash), stripe(-1.875, 245.0, None), stripe(1.875, 245.0, None)]), 1);
    }

    #[test]
    fn never_borrow_lanes_across_a_break_in_the_drive() {
        let mut poses = drive((0..10).map(|i| (10.0 * f64::from(i), 0.0)));
        for pose in &mut poses[5..] {
            pose.time += 10.0;
        }
        let found = json!({"features": [lane("lane", 0.0, [-5.0, 35.0], 1.5)]});
        let estimates = crate::lane_count::estimate(&found, &poses).unwrap();
        let track = crate::geojson::track(&poses, Some(&estimates));
        let points: Vec<_> = track["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| &p["properties"])
            .filter(|p| p["kind"] == "frame")
            .collect();
        assert_eq!(points[4]["lanes_raw"], 0);
        assert_eq!(points[4]["lanes"], 1);
        assert_eq!(points[5]["lanes"], 0);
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
        let counts = count(&found, &roads, &poses, false).unwrap();
        let Count { frames, right, .. } = counts.roads[&("primary".to_owned(), 2)];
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
