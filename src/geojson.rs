//! GeoJSON for QGIS and other GIS software.

use serde_json::{Value, json};

use crate::atlas::{Layer, Marking};
use crate::lanes::{Lane, Pattern};
use crate::locate::{Located, PixelBox};
use crate::paint::Paint;
use crate::track::Pose;

/// The driven line in pieces, and a point per frame.
pub fn track(poses: &[Pose], counts: Option<&[crate::lane_count::Estimate]>) -> Value {
    let position = |p: &Pose| json!([round(p.longitude, 7), round(p.latitude, 7)]);
    // A line across a long pause would cut corners.
    let lines = poses.chunk_by(|a, b| b.time - a.time < 6.0).filter(|run| run.len() > 1).map(|run| {
        feature(
            json!({ "type": "LineString", "coordinates": run.iter().map(position).collect::<Vec<_>>() }),
            json!({ "kind": "track", "start_s": round(run[0].time, 3), "end_s": round(run[run.len() - 1].time, 3) }),
        )
    });
    let points = poses.iter().enumerate().map(|(i, p)| {
        let mut point = feature(
            json!({ "type": "Point", "coordinates": position(p) }),
            json!({
                "kind": "frame",
                "time_s": round(p.time, 3),
                "unix": p.unix.map(|t| round(t, 3)),
                "frame": p.telemetry.frame,
                "heading_deg": round(p.heading_deg, 2),
                "speed_kmh": round(p.telemetry.speed_mps * 3.6, 1),
            }),
        );
        if let Some(counts) = counts {
            point["properties"]["lanes_raw"] = json!(counts[i].raw);
            point["properties"]["lanes"] = json!(counts[i].lanes);
        }
        point
    });
    json!({ "type": "FeatureCollection", "features": lines.chain(points).collect::<Vec<_>>() })
}

/// A sign from a person's labels or from the finder.
pub struct Sign<'a> {
    pub id: String,
    pub class: &'a str,
    /// When the car last saw it, in seconds of video.
    pub time: f64,
    /// Without it, the sign is in the video but not on the map.
    pub at: Option<Located>,
    /// Of the finder, 0 to 1.
    pub score: Option<f32>,
    /// Milliseconds and box in each frame that shows it, to look it up in the video.
    pub views: Vec<(u64, PixelBox)>,
}

pub fn signs(signs: &[Sign]) -> Value {
    let features = signs.iter().map(|Sign { id, class, time, at, score, views }| {
        feature(
            json!(at.map(|at| json!({ "type": "Point", "coordinates": [round(at.longitude, 7), round(at.latitude, 7)] }))),
            json!({
                "kind": "sign",
                "id": id,
                "class": class,
                "time_s": round(*time, 3),
                "std_m": at.map(|at| round(at.std, 2)),
                "misfit": at.map(|at| round(at.misfit, 2)),
                "height_m": at.map(|at| round(at.height, 1)),
                "size_m": at.map(|at| at.size.map(|side| round(side, 2))),
                "views": views.iter().map(|(ms, b)| json!({ "ms": ms, "box": b.map(|v| round(v, 1)) })).collect::<Vec<_>>(),
                "score": score.map(|s| round(f64::from(s), 2)),
            }),
        )
    });
    json!({ "type": "FeatureCollection", "features": features.collect::<Vec<_>>() })
}

fn pattern(pattern: Pattern) -> &'static str {
    if pattern == Pattern::Solid { "solid" } else { "dashed" }
}

pub fn markings(markings: &[Marking], lanes: &[Lane]) -> Value {
    let line = |points: &[(f64, f64)]| -> Vec<_> {
        points.iter().map(|(lat, lon)| json!([round(*lon, 7), round(*lat, 7)])).collect()
    };
    let lanes = lanes.iter().map(|lane| {
        feature(
            json!({ "type": "LineString", "coordinates": line(&lane.points) }),
            json!({
                "kind": if lane.shoulder { "shoulder" } else { "lane" },
                "place": lane.place,
                "left": lane.left.map(pattern),
                "right": lane.right.map(pattern),
                "width_m": round(lane.width, 2),
                "length_m": round(lane.length, 1),
                "hidden_m": round(lane.hidden, 1),
                "time_s": round(lane.time, 1),
            }),
        )
    });
    let features = markings.iter().map(|m| {
        let mut points = line(&m.points);
        let geometry = if m.layer == Layer::Marking && m.kind == Paint::Line {
            json!({ "type": "LineString", "coordinates": points })
        } else {
            points.extend(points.first().cloned());
            json!({ "type": "Polygon", "coordinates": [points] })
        };
        let dashes = m.pattern.and_then(|p| if let Pattern::Dashed(dashes) = p { dashes } else { None });
        feature(
            geometry,
            json!({
                "kind": if m.layer == Layer::Paint { "paint" } else { "marking" },
                "class": m.kind.name(),
                "pattern": m.pattern.map(pattern),
                "dash_m": dashes.map(|d| d.0),
                "gap_m": dashes.map(|d| d.1),
                "double": m.double,
                "colour": if m.yellow { "yellow" } else { "white" },
                "width_m": round(m.width, 2),
                "length_m": round(m.length, 1),
                "patches": m.patches,
                "score": round(f64::from(m.score), 2),
                "time_s": round(m.time, 1),
            }),
        )
    });
    json!({ "type": "FeatureCollection", "features": features.chain(lanes).collect::<Vec<_>>() })
}

fn feature(geometry: Value, properties: Value) -> Value {
    json!({ "type": "Feature", "geometry": geometry, "properties": properties })
}

fn round(v: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (v * scale).round() / scale
}
