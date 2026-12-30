//! Tells which OpenStreetMap road signs and markings belong to.

use anyhow::{Context, Result};
use serde_json::{Value, json};

use crate::osm::Roads;
use crate::route::{Spot, is_forward, project, route};
use crate::track::Pose;

/// Farther from the road than this, something belongs to another one, metres.
const REACH: f64 = 25.0;

/// Adds the road the car was on when it last saw each feature. Returns how many have one.
pub fn attach(json: &mut Value, roads: &Roads, poses: &[Pose]) -> Result<usize> {
    let route = route(roads, poses);
    let features = json["features"].as_array_mut().context("not a GeoJSON feature collection")?;
    let mut count = 0;
    for feature in features {
        let time = feature["properties"]["time_s"].as_f64().context("feature without time")?;
        // Not every sign was seen well enough to know its place.
        let Some(at) = middle(&feature["geometry"]) else { continue };
        let next = poses.partition_point(|p| p.time < time).min(poses.len() - 1);
        // The car may have turned off by now: of the roads it took around then, the nearest.
        let nearby = route[next.saturating_sub(1)..(next + 4).min(route.len())].iter().flatten();
        let spots = nearby.filter_map(|spot| project(spot.way, &roads.ways[spot.way], at));
        let nearest = spots.min_by(|a, b| a.right.abs().total_cmp(&b.right.abs()));
        if let Some(spot) = nearest.filter(|spot| spot.right.abs() <= REACH) {
            let properties = feature["properties"].as_object_mut().context("feature without properties")?;
            describe(properties, &spot, roads, poses[next].heading_deg);
            count += 1;
        }
    }
    Ok(count)
}

fn describe(properties: &mut serde_json::Map<String, Value>, spot: &Spot, roads: &Roads, heading_deg: f64) {
    let way = &roads.ways[spot.way];
    let forward = is_forward(spot, heading_deg);
    let right = if forward { spot.right } else { -spot.right };
    let tenth = |v: f64| (v * 10.0).round() / 10.0;
    let class = properties.get("class").unwrap_or(&Value::Null).as_str().unwrap_or_default();
    let unlikely = is_unlikely(class, way.tag("highway").unwrap_or_default());
    properties.insert("unlikely".into(), json!(unlikely));
    properties.insert("osm_way".into(), json!(way.id));
    properties.insert("osm_highway".into(), json!(way.tag("highway")));
    properties.insert("osm_name".into(), json!(way.tag("name").or(way.tag("ref"))));
    // For whom it is: traffic along the way as mapped, or against it.
    properties.insert("osm_direction".into(), json!(if forward { "forward" } else { "backward" }));
    // Seen by the driver.
    properties.insert("right_of_road_m".into(), json!(tenth(right)));
    properties.insert("along_way_m".into(), json!(tenth(spot.along)));
}

/// Whether a marking makes no sense on such a road, so that the map gives it away as a mistake.
fn is_unlikely(class: &str, highway: &str) -> bool {
    match highway {
        "motorway" => matches!(class, "zebra" | "stop" | "give_way"),
        "motorway_link" | "trunk" => class == "zebra",
        _ => false,
    }
}

/// Latitude and longitude of the middle of a geometry's points.
pub fn middle(geometry: &Value) -> Option<(f64, f64)> {
    let coordinates = &geometry["coordinates"];
    let points: Vec<&Value> = match geometry["type"].as_str()? {
        "Point" => vec![coordinates],
        "LineString" => coordinates.as_array()?.iter().collect(),
        "Polygon" => coordinates[0].as_array()?.iter().skip(1).collect(),
        _ => return None,
    };
    let mean = |k: usize| Some(points.iter().map(|p| p[k].as_f64()).sum::<Option<f64>>()? / points.len() as f64);
    Some((mean(1)?, mean(0)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nobody_walks_over_a_motorway() {
        assert!(is_unlikely("zebra", "motorway") && is_unlikely("zebra", "motorway_link"));
        // A ramp ends somewhere, and a sign may say anything.
        assert!(!is_unlikely("stop", "motorway_link") && !is_unlikely("crossing", "motorway"));
        assert!(!is_unlikely("zebra", "residential"));
    }

    #[test]
    fn middles() {
        let line = json!({ "type": "LineString", "coordinates": [[9.0, 46.0], [9.2, 46.4]] });
        let (latitude, longitude) = middle(&line).unwrap();
        assert!((latitude - 46.2).abs() < 1e-9 && (longitude - 9.1).abs() < 1e-9);
        // The last point of an outline is the first again.
        let square =
            json!({ "type": "Polygon", "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]] });
        assert_eq!(middle(&square), Some((1.0, 1.0)));
        assert_eq!(middle(&json!({ "type": "Point", "coordinates": [9.0, 46.0] })), Some((46.0, 9.0)));
    }
}
