//! How well the reader finds hand-labelled paint in the view from above.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use burn::tensor::Device;
use serde::Deserialize;

use crate::atlas::segment;
use crate::ground::{COLUMNS, ROWS, View, place};
use crate::paint::{COARSE, Paint, Reader};
use crate::video;

/// Paint this far off still counts, metres. Lines of double lines are as close as that.
const TOLERANCE: f64 = 0.15;
/// Share of a zone that has to be painted: it holds stripes or letters with gaps between.
const FILLED: f64 = 0.1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PaintLabels {
    frames: Vec<Frame>,
}

/// All in metres to the right and ahead of the camera.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    ms: u64,
    shapes: Vec<Shape>,
    /// Boxes with paint of one kind, too intricate to outline.
    zones: Vec<Zone>,
    /// Boxes where nobody could tell: left, near, right, far.
    unsure: Vec<[f64; 4]>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Shape {
    Line { kind: Paint, width: f64, points: Vec<[f64; 2]> },
    Area { kind: Paint, outline: Vec<[f64; 2]> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Zone {
    kind: Paint,
    area: [f64; 4],
}

impl PaintLabels {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
    }
}

impl Shape {
    fn kind(&self) -> Paint {
        match self {
            Self::Line { kind, .. } | Self::Area { kind, .. } => *kind,
        }
    }

    /// Metres from its paint, 0 inside.
    fn distance(&self, p: [f64; 2]) -> f64 {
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

fn within(p: [f64; 2], [left, near, right, far]: [f64; 4]) -> bool {
    (left..=right).contains(&p[0]) && (near..=far).contains(&p[1])
}

#[derive(Default, Clone, Copy)]
struct Count {
    /// Labelled places, and those found.
    labelled: usize,
    found: usize,
    /// Places the model painted, and those that are right.
    painted: usize,
    right: usize,
}

/// Draws what it sees to `folder`, if there is one.
pub fn evaluate(video: &Path, labels: &PaintLabels, reader: &Reader, folder: Option<&Path>) -> Result<()> {
    let device = Device::flex();
    let frames: HashMap<u64, &Frame> = labels.frames.iter().map(|f| (f.ms, f)).collect();
    // The place of `Nothing` counts paint of any kind.
    let mut counts = [Count::default(); Paint::ALL.len()];
    video::read_frames(
        video,
        |time| frames.contains_key(&video::millis(time)),
        |time, image| {
            let ms = video::millis(time);
            let view = View::new(&image);
            let paint = reader.read(&view, &device);
            compare(frames[&ms], &view, &paint, &mut counts);
            if let Some(folder) = folder {
                draw(&view, &paint).save(folder.join(format!("{ms:08}.jpg")))?;
            }
            Ok(())
        },
    )?;
    for (kind, count) in Paint::ALL.iter().zip(counts).filter(|(_, c)| c.labelled + c.painted > 0) {
        let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
        println!(
            "{:8} found {:3.0} % of {:5} places   right {:3.0} % of {:5} painted",
            if *kind == Paint::Nothing { "any".into() } else { format!("{kind:?}").to_lowercase() },
            percent(count.found, count.labelled),
            count.labelled,
            percent(count.right, count.painted),
            count.painted
        );
    }
    Ok(())
}

fn compare(frame: &Frame, view: &View, paint: &[Paint], counts: &mut [Count]) {
    let columns = COLUMNS / COARSE;
    let cells: Vec<_> = (0..paint.len())
        .filter_map(|cell| {
            let (row, column) = (cell / columns * COARSE, cell % columns * COARSE);
            let p = place(row as f64 + 1.0, column as f64 + 1.0);
            let known = view.seen[row * COLUMNS + column] && !frame.unsure.iter().any(|area| within(p, *area));
            known.then_some((p, paint[cell]))
        })
        .collect();
    let painted_near = |p: [f64; 2], kind: Option<Paint>| {
        let wanted = |k: Paint| kind.map_or(k != Paint::Nothing, |kind| k == kind);
        cells.iter().any(|(q, k)| wanted(*k) && (q[0] - p[0]).hypot(q[1] - p[1]) <= TOLERANCE + 0.1)
    };
    for (p, kind) in cells.iter().copied() {
        if kind != Paint::Nothing {
            let count = &mut counts[kind as usize];
            count.painted += 1;
            let here = |s: &Shape| s.kind() == kind && s.distance(p) <= TOLERANCE;
            // Zones hold their borders as well, which may be lines.
            let zone = |z: &Zone| within(p, z.area) && (z.kind == kind || kind == Paint::Line);
            count.right += usize::from(frame.shapes.iter().any(here) || frame.zones.iter().any(zone));
            let any = &mut counts[Paint::Nothing as usize];
            any.painted += 1;
            any.right += usize::from(
                frame.shapes.iter().any(|s| s.distance(p) <= TOLERANCE)
                    || frame.zones.iter().any(|z| within(p, z.area)),
            );
        }
        if frame.shapes.iter().any(|s| s.distance(p) < 0.03) {
            let any = &mut counts[Paint::Nothing as usize];
            any.labelled += 1;
            any.found += usize::from(painted_near(p, None));
        }
        for shape in frame.shapes.iter().filter(|s| s.distance(p) < 0.03) {
            let count = &mut counts[shape.kind() as usize];
            count.labelled += 1;
            count.found += usize::from(kind == shape.kind() || painted_near(p, Some(shape.kind())));
        }
    }
    for zone in &frame.zones {
        let here: Vec<_> = cells.iter().filter(|(p, _)| within(*p, zone.area)).collect();
        let share = here.iter().filter(|(_, k)| *k == zone.kind).count() as f64 / here.len().max(1) as f64;
        let count = &mut counts[zone.kind as usize];
        count.labelled += here.len();
        count.found += (here.len() as f64 * (share / FILLED).min(1.0)) as usize;
    }
}

/// The view, and next to it what was found.
fn draw(view: &View, paint: &[Paint]) -> image::RgbImage {
    image::RgbImage::from_fn(2 * COLUMNS as u32, ROWS as u32, |x, y| {
        let (row, column) = (y as usize, x as usize % COLUMNS);
        image::Rgb(if (x as usize) < COLUMNS {
            view.pixels[row * COLUMNS + column]
        } else {
            paint[row / COARSE * (COLUMNS / COARSE) + column / COARSE].colour()
        })
    })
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
