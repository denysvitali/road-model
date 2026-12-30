//! Hand-labelled paint in the view from above, to test with and to learn from.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::atlas::segment;
use crate::paint::Paint;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PaintLabels {
    pub frames: Vec<Labelled>,
}

/// The paint a person saw in one view. All in metres to the right and ahead of the camera.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labelled {
    pub ms: u64,
    pub shapes: Vec<Shape>,
    /// Boxes with paint of one kind, too intricate to outline.
    pub zones: Vec<Zone>,
    /// Boxes where nobody could tell: left, near, right, far.
    pub unsure: Vec<[f64; 4]>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Shape {
    Line { kind: Paint, width: f64, points: Vec<[f64; 2]> },
    Area { kind: Paint, outline: Vec<[f64; 2]> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Zone {
    pub kind: Paint,
    pub area: [f64; 4],
}

impl PaintLabels {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
    }
}

impl Shape {
    pub fn kind(&self) -> Paint {
        match self {
            Self::Line { kind, .. } | Self::Area { kind, .. } => *kind,
        }
    }

    /// Metres from its paint, 0 inside.
    pub fn distance(&self, p: [f64; 2]) -> f64 {
        let along = |points: &[[f64; 2]], closed: bool| {
            let count = if closed { points.len() } else { points.len() - 1 };
            (0..count).map(|i| segment(p, points[i], points[(i + 1) % points.len()])).fold(f64::MAX, f64::min)
        };
        match self {
            Self::Line { width, points, .. } => (along(points, false) - width / 2.0).max(0.0),
            Self::Area { outline, .. } if inside(p, outline) => 0.0,
            Self::Area { outline, .. } => along(outline, true),
        }
    }
}

fn inside(p: [f64; 2], outline: &[[f64; 2]]) -> bool {
    let crossings = (0..outline.len()).filter(|&i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        (a[1] <= p[1]) != (b[1] <= p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
    });
    crossings.count() % 2 == 1
}

pub fn within(p: [f64; 2], [left, near, right, far]: [f64; 4]) -> bool {
    (left..=right).contains(&p[0]) && (near..=far).contains(&p[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances() {
        let line = Shape::Line { kind: Paint::Line, width: 0.2, points: vec![[0.0, 0.0], [0.0, 10.0]] };
        assert_eq!(line.distance([0.05, 5.0]), 0.0);
        assert!((line.distance([0.5, 5.0]) - 0.4).abs() < 1e-9);
        let area = Shape::Area { kind: Paint::Zebra, outline: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 3.0], [0.0, 3.0]] };
        assert_eq!(area.distance([0.5, 1.0]), 0.0);
        assert!((area.distance([2.0, 1.0]) - 1.0).abs() < 1e-9);
    }
}
