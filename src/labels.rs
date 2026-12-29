//! Hand-checked signs of a video, as a JSON file. See `docs/labels.md`.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::camera;
use crate::locate::PixelBox;
use crate::track::Pose;

/// How far a label's time may be from its frame, seconds.
const TIME_TOLERANCE: f64 = 0.02;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labels {
    /// From and to, in seconds. Every readable sign in between is labelled.
    pub stretches: Vec<[f64; 2]>,
    pub signs: Vec<Sign>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sign {
    pub id: String,
    pub class: String,
    pub views: Vec<View>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    /// Of the frame in the video, as in the names of saved frames.
    pub ms: u64,
    #[serde(rename = "box")]
    pub pixels: PixelBox,
}

impl Labels {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("in {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let labels: Self = serde_json::from_str(text)?;
        ensure!(!labels.stretches.is_empty(), "no stretches");
        ensure!(labels.stretches.iter().all(|[from, to]| from < to), "a stretch ends before it starts");
        let mut ids = HashSet::new();
        for sign in &labels.signs {
            ensure!(ids.insert(&sign.id), "two signs are called {}", sign.id);
            ensure!(!sign.class.is_empty() && !sign.views.is_empty(), "{} has no class or views", sign.id);
            let mut times = HashSet::new();
            for View { ms, pixels: [left, top, width, height] } in &sign.views {
                ensure!(times.insert(ms), "{} is twice in the frame at {ms} ms", sign.id);
                let inside = *left >= 0.0
                    && *top >= 0.0
                    && *width > 0.0
                    && *height > 0.0
                    && left + width <= f64::from(camera::SIZE.0)
                    && top + height <= f64::from(camera::SIZE.1);
                ensure!(inside, "{} leaves the frame at {ms} ms", sign.id);
            }
        }
        Ok(labels)
    }
}

/// The pose of the frame at `ms`.
pub fn pose_at(poses: &[Pose], ms: u64) -> Option<&Pose> {
    let time = ms as f64 / 1000.0;
    let next = poses.partition_point(|p| p.time < time - TIME_TOLERANCE);
    poses.get(next).filter(|p| p.time <= time + TIME_TOLERANCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(view: &str) -> Result<Labels> {
        Labels::parse(&format!(r#"{{"stretches":[[0,5]],"signs":[{{"id":"a","class":"stop","views":[{view}]}}]}}"#))
    }

    #[test]
    fn accepts_good_labels_only() {
        assert_eq!(parse(r#"{"ms":500,"box":[10,20,30,30]}"#).unwrap().signs[0].views[0].ms, 500);
        assert!(parse("").is_err(), "no views");
        assert!(parse(r#"{"ms":500,"box":[1270,20,30,30]}"#).is_err(), "outside");
        assert!(parse(r#"{"ms":5,"box":[1,2,3,3]},{"ms":5,"box":[1,2,3,3]}"#).is_err(), "same frame twice");
        assert!(parse(r#"{"ms":5,"box":[1,2,3,3],"typo":1}"#).is_err(), "unknown field");
    }
}
