//! How well the reader finds hand-labelled paint in the view from above.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, ensure};
use burn::tensor::Device;

use crate::ground::{COLUMNS, ROWS, View, place};
use crate::paint::{COARSE, Paint, Reader};
use crate::paint_labels::{Labelled, PaintLabels, Shape, Zone, within};
use crate::video;

/// Paint this far off still counts, metres. Lines of double lines are as close as that.
const TOLERANCE: f64 = 0.15;
/// How far to the side and ahead the labels go, metres.
const LABELLED: [f64; 4] = [-6.4, 0.0, 6.4, 27.6];
/// Share of a zone that has to be painted: it holds stripes or letters with gaps between.
const FILLED: f64 = 0.1;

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
    let frames: HashMap<u64, &Labelled> = labels.frames.iter().map(|f| (f.ms, f)).collect();
    ensure!(!frames.is_empty(), "no labelled views");
    ensure!(frames.len() == labels.frames.len(), "duplicate labelled time");
    let mut remaining = frames.clone();
    // The place of `Nothing` counts paint of any kind.
    let mut counts = [Count::default(); Paint::ALL.len()];
    video::read_frames(
        video,
        |time| frames.contains_key(&video::millis(time)),
        |time, image| {
            let ms = video::millis(time);
            let view = View::new(&image);
            let paint = reader.read(&view, &device);
            if let Some(frame) = remaining.remove(&ms) {
                compare(frame, &view, &paint, &mut counts);
            }
            if let Some(folder) = folder {
                draw(&view, &paint).save(folder.join(format!("{ms:08}.jpg")))?;
            }
            Ok(())
        },
    )?;
    ensure!(remaining.is_empty(), "{} labelled views missing from video", remaining.len());
    for (kind, count) in Paint::ALL.iter().zip(counts).filter(|(_, c)| c.labelled + c.painted > 0) {
        let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
        println!(
            "{:8} found {:5} / {:5} ({:5.1} %)   right {:5} / {:5} ({:5.1} %)",
            if *kind == Paint::Nothing { "any".into() } else { format!("{kind:?}").to_lowercase() },
            count.found,
            count.labelled,
            percent(count.found, count.labelled),
            count.right,
            count.painted,
            percent(count.right, count.painted)
        );
    }
    Ok(())
}

fn compare(frame: &Labelled, view: &View, paint: &[Paint], counts: &mut [Count]) {
    let columns = COLUMNS / COARSE;
    let cells: Vec<_> = (0..paint.len())
        .filter_map(|cell| {
            let (row, column) = (cell / columns * COARSE, cell % columns * COARSE);
            let p = place(row as f64 + 1.0, column as f64 + 1.0);
            let known = view.seen[row * COLUMNS + column]
                && within(p, LABELLED)
                && !frame.unsure.iter().any(|area| within(p, *area));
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
