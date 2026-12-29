//! GeoJSON for QGIS and other GIS software.

use serde_json::{Value, json};

use crate::track::Pose;

/// The driven line in pieces, and a point per frame.
pub fn track(poses: &[Pose]) -> Value {
    let position = |p: &Pose| json!([round(p.longitude, 7), round(p.latitude, 7)]);
    // A line across a long pause would cut corners.
    let lines = poses.chunk_by(|a, b| b.time - a.time < 6.0).filter(|run| run.len() > 1).map(|run| {
        feature(
            json!({ "type": "LineString", "coordinates": run.iter().map(position).collect::<Vec<_>>() }),
            json!({ "kind": "track", "start_s": round(run[0].time, 3), "end_s": round(run[run.len() - 1].time, 3) }),
        )
    });
    let points = poses.iter().map(|p| {
        feature(
            json!({ "type": "Point", "coordinates": position(p) }),
            json!({
                "kind": "frame",
                "time_s": round(p.time, 3),
                "unix": p.unix.map(|t| round(t, 3)),
                "frame": p.telemetry.frame,
                "heading_deg": round(p.telemetry.heading_deg, 2),
                "speed_kmh": round(p.telemetry.speed_mps * 3.6, 1),
            }),
        )
    });
    json!({ "type": "FeatureCollection", "features": lines.chain(points).collect::<Vec<_>>() })
}

fn feature(geometry: Value, properties: Value) -> Value {
    json!({ "type": "Feature", "geometry": geometry, "properties": properties })
}

fn round(v: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (v * scale).round() / scale
}
