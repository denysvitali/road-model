//! How many labelled signs the finder sees, frame by frame.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;

use crate::detect::Boxes;
use crate::labels::Labels;
use crate::locate::PixelBox;
use crate::model::{Finder, overlap};
use crate::video;

/// Shared area over joint area from which a box counts as found.
const OVERLAP: f64 = 0.4;
/// Heights that sort signs into small, medium and large, pixels.
const SIZES: [(&str, f64); 3] = [("under 25 px", 25.0), ("25 to 50 px", 50.0), ("over 50 px", f64::INFINITY)];

pub fn evaluate(path: &Path, labels: &Labels, model: &Finder, thresholds: &[f32]) -> Result<()> {
    let mut frames: BTreeMap<u64, Vec<PixelBox>> = BTreeMap::new();
    for view in labels.signs.iter().flat_map(|s| &s.views) {
        frames.entry(view.ms).or_default().push(view.pixels);
    }
    let boxes = Boxes::find(path, model, |time| frames.contains_key(&video::millis(time)))?.0;
    let seen: Vec<_> = frames.iter().filter_map(|(ms, truth)| Some((truth, boxes.get(ms)?))).collect();
    for &threshold in thresholds {
        let (mut found, mut total, mut extra) = ([0; 3], [0; 3], 0);
        for (truth, boxes) in &seen {
            let boxes: Vec<_> = boxes.iter().filter(|(_, score)| *score >= threshold).map(|(b, _)| b).collect();
            for sign in truth.iter() {
                let size = SIZES.iter().position(|(_, to)| sign[3] < *to).unwrap_or(SIZES.len() - 1);
                total[size] += 1;
                found[size] += usize::from(boxes.iter().any(|b| overlap(b, sign) >= OVERLAP));
            }
            extra += boxes.iter().filter(|b| truth.iter().all(|t| overlap(b, t) < 0.2)).count();
        }
        let part = |found: usize, total: usize| format!("{found}/{total}");
        print!("score {threshold:.2}  found {:8}", part(found.iter().sum(), total.iter().sum()));
        for (i, (name, _)) in SIZES.iter().enumerate() {
            print!("  {name} {:7}", part(found[i], total[i]));
        }
        // Some of these are signs too far away to be labelled.
        println!("  unlabelled {:.1} per frame", extra as f64 / seen.len() as f64);
    }
    Ok(())
}
