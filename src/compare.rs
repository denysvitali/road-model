//! Lists where a drive and OpenStreetMap disagree about zebra crossings, for a person to look at.

use std::collections::HashSet;

use anyhow::{Context, Result};
use serde_json::{Value, json};

use crate::attach::middle;
use crate::osm::Roads;
use crate::route::route;
use crate::track::{LocalFrame, Pose};

/// A crossing on the map this close is the same one, metres. Mappers may place it at a kerb.
const SAME: f64 = 15.0;
/// Paint this close to a mapped crossing belongs to it, metres.
const PAINTED: f64 = 10.0;
/// The view from above has to hold most of a crossing: this far ahead, and at most this far to the
/// side, metres. `BEST` shows most of it.
const LOOKED: std::ops::Range<f64> = 6.0..26.0;
const BEST: f64 = 14.0;
const ASIDE: f64 = 4.0;

/// Takes the output of `markings`, best after `attach` has marked the unlikely ones.
pub fn compare(json: &Value, roads: &Roads, poses: &[Pose]) -> Result<Value> {
    let features = json["features"].as_array().context("not a GeoJSON feature collection")?;
    let zebras = |kind: &'static str| {
        let of_kind = features.iter().map(|f| (f, &f["properties"])).filter(move |(_, p)| p["kind"] == kind);
        of_kind.filter(|(_, p)| p["class"] == "zebra" && p["unlikely"] != true)
    };
    let mut differences = Vec::new();

    let crossings: Vec<_> = roads.points.iter().filter(|p| p.is_crossing()).collect();
    for (feature, properties) in zebras("marking") {
        let at = middle(&feature["geometry"]).context("crossing without a place")?;
        if crossings.iter().all(|c| distance(at, c.at) > SAME) {
            let time = properties["time_s"].as_f64().context("crossing without time")?;
            differences.push(difference(at, "not_in_osm", time, json!({ "osm_way": properties["osm_way"] })));
        }
    }

    let paint: Vec<_> = zebras("paint").filter_map(|(feature, _)| middle(&feature["geometry"])).collect();
    // Only on roads that the car took: others may pass above or below.
    let taken: HashSet<usize> = route(roads, poses).into_iter().flatten().map(|spot| spot.way).collect();
    let nodes: HashSet<i64> = taken.iter().flat_map(|&way| &roads.ways[way].nodes).copied().collect();
    for crossing in crossings.iter().filter(|c| !c.way && nodes.contains(&c.id) && c.has_markings()) {
        let looks = poses.iter().filter_map(|pose| {
            let [right, ahead] = seen_from(pose, crossing.at);
            (LOOKED.contains(&ahead) && right.abs() < ASIDE).then_some(((ahead - BEST).abs(), pose.time))
        });
        let Some((_, time)) = looks.min_by(|a, b| a.0.total_cmp(&b.0)) else { continue };
        if paint.iter().all(|p| distance(*p, crossing.at) > PAINTED) {
            let properties = json!({ "osm_node": crossing.id, "osm_tags": crossing.tags });
            differences.push(difference(crossing.at, "no_paint_seen", time, properties));
        }
    }
    Ok(json!({ "type": "FeatureCollection", "features": differences }))
}

fn difference(at: (f64, f64), what: &str, time: f64, mut properties: Value) -> Value {
    properties["class"] = json!("zebra");
    properties["difference"] = json!(what);
    // To look it up with `frames`.
    properties["time_s"] = json!((time * 1000.0).round() / 1000.0);
    let degrees = |v: f64| (v * 1e7).round() / 1e7;
    let geometry = json!({ "type": "Point", "coordinates": [degrees(at.1), degrees(at.0)] });
    json!({ "type": "Feature", "geometry": geometry, "properties": properties })
}

pub fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let [east, north] = LocalFrame::new(a.0, a.1).to_local(b.0, b.1);
    east.hypot(north)
}

/// Metres to the right and ahead of the car.
pub fn seen_from(pose: &Pose, at: (f64, f64)) -> [f64; 2] {
    let [east, north] = LocalFrame::new(pose.latitude, pose.longitude).to_local(at.0, at.1);
    let (sin, cos) = pose.heading_deg.to_radians().sin_cos();
    [east * cos - north * sin, east * sin + north * cos]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::osm::{Place, Way};

    #[test]
    fn finds_what_the_other_lacks() {
        // A road to the north. Paint 100 m along it, mapped crossings 200 m and 300 m along.
        let ground = LocalFrame::new(46.0, 9.0);
        let at = |along: f64| ground.to_global([0.0, along]);
        let tags = |k: &str, v: &str| [(k.to_owned(), v.to_owned())].into();
        let crossing = |id: i64, along: f64| Place { id, tags: tags("highway", "crossing"), at: at(along), way: false };
        let line = vec![at(0.0), at(200.0), at(300.0), at(400.0)];
        let road = Way { id: 1, tags: tags("highway", "residential"), nodes: vec![10, 11, 12, 13], line };
        // The last is on a bridge above the road.
        let mut roads =
            Roads { ways: vec![road], points: vec![crossing(11, 200.0), crossing(12, 300.0), crossing(99, 250.0)] };
        let poses: Vec<_> = (0..40)
            .map(|i| {
                let (latitude, longitude) = at(f64::from(i) * 10.0);
                Pose {
                    time: f64::from(i),
                    unix: None,
                    latitude,
                    longitude,
                    heading_deg: 0.0,
                    telemetry: Default::default(),
                }
            })
            .collect();
        let zebra = |kind: &str, along: f64| {
            let (latitude, longitude) = at(along);
            json!({
                "geometry": { "type": "Point", "coordinates": [longitude, latitude] },
                "properties": { "kind": kind, "class": "zebra", "time_s": 1.0 },
            })
        };
        let found = json!({ "features": [zebra("marking", 100.0), zebra("paint", 101.0), zebra("paint", 302.0)] });
        let list = |roads: &Roads| -> Vec<_> {
            let list = compare(&found, roads, &poses).unwrap();
            let features = list["features"].as_array().unwrap();
            features
                .iter()
                .map(|f| (f["properties"]["difference"].clone(), f["properties"]["osm_node"].as_i64()))
                .collect()
        };
        assert_eq!(list(&roads), [(json!("not_in_osm"), None), (json!("no_paint_seen"), Some(11))]);
        // A footpath over the road may be all that is mapped.
        roads.points.push(Place { id: 5, tags: tags("footway", "crossing"), at: at(104.0), way: true });
        assert_eq!(list(&roads), [(json!("no_paint_seen"), Some(11))]);
    }
}
