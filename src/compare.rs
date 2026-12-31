//! Lists where a drive and OpenStreetMap disagree about zebra crossings, and signs that the map
//! lacks, for a person to look at.

use std::collections::HashSet;

use anyhow::{Context, Result};
use serde_json::{Value, json};

use crate::attach::middle;
use crate::osm::{Place, Roads, Way};
use crate::route::{Spot, route};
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
/// A sign stands beside the road, but is mapped on it, at the line or the junction. Metres.
const SIGN: f64 = 25.0;
/// This close to mapped traffic lights a sign only counts while they are off, and only they are
/// mapped, metres.
const LIGHTS: f64 = 30.0;
/// A speed limit is for the road the car is on this far past the sign, metres. Mappers split roads
/// near the sign.
const PAST: std::ops::Range<f64> = 15.0..60.0;

/// Takes the output of `markings`, best after `attach` has marked the unlikely ones, and that of
/// `detect` if there is one.
pub fn compare(json: &Value, signs: Option<&Value>, roads: &Roads, poses: &[Pose]) -> Result<Value> {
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
            differences.push(difference(at, "zebra", "not_in_osm", time, json!({ "osm_way": properties["osm_way"] })));
        }
    }

    let paint: Vec<_> = zebras("paint").filter_map(|(feature, _)| middle(&feature["geometry"])).collect();
    // Only on roads that the car took: others may pass above or below.
    let route = route(roads, poses);
    let taken: HashSet<usize> = route.iter().flatten().map(|spot| spot.way).collect();
    let nodes: HashSet<i64> = taken.iter().flat_map(|&way| &roads.ways[way].nodes).copied().collect();
    for crossing in crossings.iter().filter(|c| !c.way && nodes.contains(&c.id) && c.has_markings()) {
        let looks = poses.iter().filter_map(|pose| {
            let [right, ahead] = seen_from(pose, crossing.at);
            (LOOKED.contains(&ahead) && right.abs() < ASIDE).then_some(((ahead - BEST).abs(), pose.time))
        });
        let Some((_, time)) = looks.min_by(|a, b| a.0.total_cmp(&b.0)) else { continue };
        if paint.iter().all(|p| distance(*p, crossing.at) > PAINTED) {
            let properties = json!({ "osm_node": crossing.id, "osm_tags": crossing.tags });
            differences.push(difference(crossing.at, "zebra", "no_paint_seen", time, properties));
        }
    }
    if let Some(signs) = signs {
        differences.extend(missing_signs(signs, roads, poses, &route)?);
    }
    Ok(json!({ "type": "FeatureCollection", "features": differences }))
}

/// Stop and give-way signs that aren't mapped, and speed limits of roads for which the map has none.
/// A different limit is no mistake of the map: many are for ramps, lorries or roadworks.
fn missing_signs(json: &Value, roads: &Roads, poses: &[Pose], route: &[Option<Spot>]) -> Result<Vec<Value>> {
    let mut missing = Vec::new();
    let mut limits = HashSet::new();
    let mut listed = Vec::new();
    for feature in json["features"].as_array().context("signs are not a GeoJSON feature collection")? {
        let properties = &feature["properties"];
        let class = properties["class"].as_str().context("sign without class")?;
        let Some(at) = middle(&feature["geometry"]) else { continue };
        let time = properties["time_s"].as_f64().context("sign without time")?;
        let highway = match class {
            "stop" => "stop",
            "yield" => "give_way",
            _ if class.starts_with("maxspeed:") => {
                if let Some(way) = road_past(at, time, roads, poses, route)
                    && !way.tags.keys().any(|key| key.contains("maxspeed"))
                    // Its limit is repeated along the road, and on both sides.
                    && limits.insert((way.id, class))
                {
                    missing.push(difference(at, class, "not_in_osm", time, json!({ "osm_way": way.id })));
                }
                continue;
            }
            _ => continue,
        };
        let near = |value: &str, reach: f64| {
            let is = |p: &Place| p.tags.get("highway").is_some_and(|v| v == value);
            roads.points.iter().any(|p| is(p) && distance(at, p.at) <= reach)
        };
        // One that was hidden for a while is found twice.
        let again = listed.iter().any(|&(other, place)| other == class && distance(at, place) <= SIGN);
        if !near(highway, SIGN) && !near("traffic_signals", LIGHTS) && !again {
            listed.push((class, at));
            missing.push(difference(at, class, "not_in_osm", time, json!({})));
        }
    }
    Ok(missing)
}

/// The road after a sign, unless the car turned off there: then the sign may be for another one.
fn road_past<'a>(
    at: (f64, f64),
    time: f64,
    roads: &'a Roads,
    poses: &[Pose],
    route: &[Option<Spot>],
) -> Option<&'a Way> {
    let first = poses.partition_point(|p| p.time < time);
    let before = poses.get(first)?.heading_deg;
    let past = (first..poses.len()).find(|&i| -seen_from(&poses[i], at)[1] >= PAST.start)?;
    let straight = (poses[past].heading_deg - before).to_radians().cos() > std::f64::consts::FRAC_1_SQRT_2;
    let near = distance(at, (poses[past].latitude, poses[past].longitude)) < PAST.end;
    (straight && near).then_some(route[past]).flatten().map(|spot| &roads.ways[spot.way])
}

fn difference(at: (f64, f64), class: &str, what: &str, time: f64, mut properties: Value) -> Value {
    properties["class"] = json!(class);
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
            let list = compare(&found, None, roads, &poses).unwrap();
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

    #[test]
    fn suggests_signs_that_the_map_lacks() {
        let ground = LocalFrame::new(46.0, 9.0);
        let at = |east: f64, north: f64| ground.to_global([east, north]);
        let tags = |list: &[(&str, &str)]| list.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let road = |id: i64, from: f64, to: f64, more: &[(&str, &str)]| Way {
            id,
            tags: tags(&[&[("highway", "residential")], more].concat()),
            nodes: vec![id, id + 1],
            line: vec![at(0.0, from), at(0.0, to)],
        };
        // The limit is mapped on the second of three parts of a road to the north.
        let ways =
            vec![road(1, 0.0, 200.0, &[]), road(2, 200.0, 400.0, &[("maxspeed", "50")]), road(3, 400.0, 700.0, &[])];
        let give_way = Place { id: 9, tags: tags(&[("highway", "give_way")]), at: at(0.0, 110.0), way: false };
        let lights = Place { id: 8, tags: tags(&[("highway", "traffic_signals")]), at: at(0.0, 580.0), way: false };
        let roads = Roads { ways, points: vec![give_way, lights] };
        let drive = |turn_after: f64| -> Vec<_> {
            let pose = |i: i32| {
                let north = f64::from(i) * 10.0;
                let turned = north > turn_after;
                let (latitude, longitude) = if turned { at(north - turn_after, turn_after) } else { at(0.0, north) };
                let heading_deg = if turned { 90.0 } else { 0.0 };
                Pose { time: i.into(), unix: None, latitude, longitude, heading_deg, telemetry: Default::default() }
            };
            (0..60).map(pose).collect()
        };
        let sign = |class: &str, north: f64| {
            let (latitude, longitude) = at(4.0, north);
            json!({
                "geometry": { "type": "Point", "coordinates": [longitude, latitude] },
                "properties": { "kind": "sign", "class": class, "time_s": north / 10.0 - 1.0 },
            })
        };
        let list = |signs: &[Value], poses: &[Pose]| -> Vec<_> {
            let signs = json!({ "features": signs });
            let list = compare(&json!({ "features": [] }), Some(&signs), &roads, poses).unwrap();
            let features = list["features"].as_array().unwrap().iter().map(|f| &f["properties"]);
            features.map(|p| (p["class"].as_str().unwrap().to_owned(), p["osm_way"].as_i64())).collect()
        };
        let mut unknown = sign("stop", 300.0);
        unknown["geometry"] = Value::Null;
        let signs = [
            sign("yield", 120.0),
            sign("stop", 120.0),
            // The same one, seen again.
            sign("stop", 126.0),
            unknown,
            // Just before the part with the limit.
            sign("maxspeed:50", 195.0),
            sign("maxspeed:30", 300.0),
            sign("maxspeed:70", 420.0),
            sign("maxspeed:70", 500.0),
            sign("no_parking", 500.0),
            // For when the traffic lights are off.
            sign("yield", 560.0),
        ];
        assert_eq!(list(&signs, &drive(1e9)), [("stop".to_owned(), None), ("maxspeed:70".to_owned(), Some(3))]);
        // Turning off right after the sign, nobody knows which road it is for.
        assert_eq!(list(&[sign("maxspeed:70", 100.0)], &drive(105.0)), []);
        assert_eq!(list(&[sign("maxspeed:70", 100.0)], &drive(1e9)), [("maxspeed:70".to_owned(), Some(1))]);
    }
}
