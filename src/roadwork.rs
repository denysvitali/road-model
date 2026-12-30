//! Training pictures for road markings: paint on real roads, seen from above.

use anyhow::{Result, ensure};
use fastrand::Rng;
use image::RgbImage;

use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, View, upright};
use crate::paint::Paint;

/// Metres to the right and ahead.
type Point = [f64; 2];

pub struct Scene {
    /// RGB, 0..=1. Rows by columns.
    pub pixels: Vec<[f32; 3]>,
    /// What is painted there. `None` where nobody knows.
    pub paint: Vec<Option<Paint>>,
}

impl Scene {
    /// The picture and next to it the truth, to look at.
    pub fn to_image(&self) -> RgbImage {
        RgbImage::from_fn(2 * COLUMNS as u32, ROWS as u32, |x, y| {
            let at = y as usize * COLUMNS + x as usize % COLUMNS;
            image::Rgb(if (x as usize) < COLUMNS {
                self.pixels[at].map(|v| (v * 255.0) as u8)
            } else {
                self.paint[at].map_or([90, 0, 90], Paint::colour)
            })
        })
    }
}

/// Paints roads.
pub struct Crew {
    roads: Vec<(View, Vec<bool>)>,
    rng: Rng,
}

impl Crew {
    pub fn new(views: Vec<View>, seed: u64) -> Result<Self> {
        ensure!(!views.is_empty(), "no roads to paint");
        let roads = views.into_iter().map(|view| {
            let bright = view.bright();
            // What stands upright surely isn't paint, so the network can learn that.
            let maybe = bright.iter().zip(upright(&bright)).map(|(b, up)| *b && !up).collect();
            (view, maybe)
        });
        let roads = roads.collect();
        Ok(Self { roads, rng: Rng::with_seed(seed) })
    }

    pub fn scene(&mut self) -> Scene {
        let rng = &mut self.rng;
        let (view, bright) = &self.roads[rng.usize(..self.roads.len())];
        let mirror = rng.bool();
        let source = |at: usize| if mirror { at / COLUMNS * COLUMNS + COLUMNS - 1 - at % COLUMNS } else { at };
        let mut pixels: Vec<[f32; 3]> =
            (0..ROWS * COLUMNS).map(|at| view.pixels[source(at)].map(|v| f32::from(v) / 255.0)).collect();
        // Real paint is there already, but we don't know of what kind.
        let mut paint: Vec<_> = (0..ROWS * COLUMNS)
            .map(|at| (view.seen[source(at)] && !near(bright, source(at))).then_some(Paint::Nothing))
            .collect();

        if rng.f32() < 0.5 {
            sunshine(&mut pixels, rng);
        }
        let road = Road::random(rng);
        let shapes = road.markings(rng);
        let coat = Coat::random(rng);
        for (kind, outline) in shapes {
            coat.apply(&road.bend(&outline), kind, &mut pixels, &mut paint, &|at| view.seen[source(at)]);
        }
        develop(&mut pixels, rng);
        Scene { pixels, paint }
    }
}

/// Whether a place or one next to it is set.
fn near(set: &[bool], at: usize) -> bool {
    let (row, column) = (at / COLUMNS, at % COLUMNS);
    let rows = row.saturating_sub(1)..(row + 2).min(ROWS);
    rows.flat_map(|r| (column.saturating_sub(2)..(column + 3).min(COLUMNS)).map(move |c| r * COLUMNS + c))
        .any(|i| set[i])
}

/// Where the lanes go. Shapes are drawn as if it went straight ahead, then bent.
struct Road {
    /// Of its middle at the car, metres.
    shift: f64,
    angle: f64,
    curve: f64,
}

impl Road {
    fn random(rng: &mut Rng) -> Self {
        let mut around = |by: f64| (rng.f64() * 2.0 - 1.0) * by;
        let turn = around(1.0);
        // Mostly straight, sometimes a bend or a junction seen from the side.
        let (angle, curve) = match around(1.0).abs() {
            x if x < 0.6 => (around(0.04), turn * 0.002),
            x if x < 0.9 => (around(0.2), turn * 0.02),
            _ => (around(1.4), 0.0),
        };
        Self { shift: around(3.0), angle, curve }
    }

    fn bend(&self, outline: &[Point]) -> Vec<Point> {
        let mut bent = Vec::new();
        for (i, a) in outline.iter().enumerate() {
            let b = outline[(i + 1) % outline.len()];
            let steps = ((a[1] - b[1]).abs() / 1.0).ceil().max(1.0) as usize;
            for step in 0..steps {
                let part = step as f64 / steps as f64;
                let [x, z] = [0, 1].map(|k| a[k] + (b[k] - a[k]) * part);
                // Turned around a place in the middle of the picture.
                let along = z - 16.0;
                let (sin, cos) = self.angle.sin_cos();
                let x = x + self.shift + self.curve * along * along / 2.0;
                bent.push([x * cos + along * sin, 16.0 + along * cos - x * sin]);
            }
        }
        bent
    }

    fn markings(&self, rng: &mut Rng) -> Vec<(Paint, Vec<Point>)> {
        let lane = 2.8 + rng.f64() * 1.1;
        let lanes = rng.i32(1..=3);
        let left = -lane * f64::from(lanes) / 2.0;
        let (start, end) = (-14.0, 46.0);
        let mut shapes = Vec::new();
        for i in 0..=lanes {
            if rng.f32() < 0.15 {
                continue;
            }
            let x = left + lane * f64::from(i);
            let width = [0.10, 0.12, 0.15, 0.15, 0.20, 0.25][rng.usize(..6)];
            let double = rng.f32() < 0.2;
            for k in 0..=usize::from(double) {
                let x = x + if double { (k as f64 - 0.5) * (width + 0.12 + 0.1 * rng.f64()) } else { 0.0 };
                line(&mut shapes, x, width, (start, end), rng.f32() < 0.5, rng);
            }
        }
        let right = -left;
        let at = 8.0 + rng.f64() * 18.0;
        let kind = rng.f32();
        if kind < 0.22 {
            // Zebra crossing: stripes along the road.
            let (length, stripe) = (2.4 + rng.f64() * 2.0, 0.45 + rng.f64() * 0.12);
            let from = left - rng.f64();
            let gap = stripe * (0.9 + 0.25 * rng.f64());
            for i in 0..((right - from) / (stripe + gap)) as i32 + 1 {
                shapes.push((Paint::Zebra, bar(from + f64::from(i) * (stripe + gap), at, stripe, length)));
            }
        } else if kind < 0.38 {
            let x = left + lane * f64::from(rng.i32(0..lanes));
            shapes.push((Paint::Stop, bar(x + 0.1, at, lane - 0.2, 0.3 + rng.f64() * 0.4)));
        } else if kind < 0.52 {
            // Teeth of a yield line, pointing at who has to wait.
            let (base, height) = (0.4 + rng.f64() * 0.25, 0.5 + rng.f64() * 0.3);
            let x = left + lane * f64::from(rng.i32(0..lanes));
            for i in 0..(lane / (base * 1.45)) as i32 {
                let x = x + 0.1 + f64::from(i) * base * 1.45;
                shapes.push((Paint::Yield, vec![[x, at + height], [x + base, at + height], [x + base / 2.0, at]]));
            }
        }
        if rng.f32() < 0.35 {
            let x = left + lane * (f64::from(rng.i32(0..lanes)) + 0.5);
            let at = 7.0 + rng.f64() * 16.0;
            if rng.f32() < 0.7 {
                shapes.push((Paint::Arrow, arrow(x, at, 3.0 + rng.f64() * 3.5, rng)));
            } else {
                letters(&mut shapes, x, at, rng);
            }
        }
        if rng.f32() < 0.25 {
            // Hatched area beside a lane.
            let side = if rng.bool() { 1.0 } else { -1.0 };
            let (from, width) = (side * (right + 0.2 - lane * f64::from(rng.i32(0..=1))), 1.0 + rng.f64() * 4.0);
            // From nearly across the road to steep, with thin or broad stripes.
            let (stripe, gap, slant) = (0.3 + rng.f64() * 0.8, 0.8 + rng.f64() * 2.0, side * 2.0 * (rng.f64() - 0.2));
            let mut z = -10.0;
            while z < 40.0 {
                let (a, b) = (from, from + side * width);
                let tilt = slant * side * width;
                shapes.push((Paint::Hatch, vec![[a, z], [b, z + tilt], [b, z + tilt + stripe], [a, z + stripe]]));
                z += stripe + gap;
            }
        }
        shapes
    }
}

/// Strips of light and shadow over the road, as trees, poles and houses throw. No paint.
fn sunshine(pixels: &mut [[f32; 3]], rng: &mut Rng) {
    for _ in 0..rng.i32(1..=4) {
        let gain = if rng.bool() { 0.5 + 0.35 * rng.f32() } else { 1.2 + 0.6 * rng.f32() };
        let warm = 1.0 + 0.12 * rng.f32();
        // Rows of its middle and half its depth, from a pole to a house.
        let (middle, half) = (rng.f32() * ROWS as f32, 1.0 + 25.0 * rng.f32().powi(3));
        let slope = (rng.f32() - 0.5) * 0.8;
        let (wave, phase) = (0.02 + 0.08 * rng.f32(), 6.3 * rng.f32());
        let swing = 5.0 * rng.f32().powi(2);
        let (from, to) = (rng.i32(-100..COLUMNS as i32 / 2), rng.i32(COLUMNS as i32 / 2..COLUMNS as i32 + 100));
        let soft = 0.6 + 2.0 * rng.f32();
        for (at, pixel) in pixels.iter_mut().enumerate() {
            let (row, column) = ((at / COLUMNS) as f32, (at % COLUMNS) as f32);
            if !(from..to).contains(&(column as i32)) {
                continue;
            }
            let centre = middle + (column - COLUMNS as f32 / 2.0) * slope * 0.5 + swing * (column * wave + phase).sin();
            let share = ((half - (row - centre).abs()) / soft + 0.5).clamp(0.0, 1.0);
            let gain = 1.0 + (gain - 1.0) * share;
            let warm = if gain > 1.0 { 1.0 + (warm - 1.0) * share } else { 1.0 };
            *pixel = [pixel[0] * gain * warm, pixel[1] * gain, pixel[2] * gain / warm].map(|v| v.min(1.0));
        }
    }
}

fn bar(x: f64, z: f64, width: f64, length: f64) -> Vec<Point> {
    vec![[x, z], [x + width, z], [x + width, z + length], [x, z + length]]
}

fn line(
    shapes: &mut Vec<(Paint, Vec<Point>)>,
    x: f64,
    width: f64,
    (start, end): (f64, f64),
    dashed: bool,
    rng: &mut Rng,
) {
    if !dashed {
        shapes.push((Paint::Line, bar(x - width / 2.0, start, width, end - start)));
        return;
    }
    // Lengths of dashes and gaps in use: on motorways, main roads, in towns and at junctions.
    let (dash, gap) = [(4.5, 7.5), (3.0, 4.5), (3.0, 3.0), (1.0, 1.0), (1.0, 1.5), (4.5, 3.0)][rng.usize(..6)];
    let mut z = start - rng.f64() * (dash + gap);
    while z < end {
        shapes.push((Paint::Line, bar(x - width / 2.0, z, width, dash)));
        z += dash + gap;
    }
}

/// Straight on, or turning, stretched as they are on roads.
fn arrow(x: f64, z: f64, length: f64, rng: &mut Rng) -> Vec<Point> {
    let (shaft, head) = (0.08 + rng.f64() * 0.06, 0.25 + rng.f64() * 0.15);
    let outline: Vec<Point> = if rng.f32() < 0.55 {
        vec![[-shaft, 0.0], [shaft, 0.0], [shaft, 0.6], [head, 0.6], [0.0, 1.0], [-head, 0.6], [-shaft, 0.6]]
    } else {
        let side = 0.75;
        vec![
            [-shaft, 0.0],
            [shaft, 0.0],
            [shaft, 0.52],
            [side * 0.6, 0.66],
            [side * 0.6, 0.55],
            [side, 0.76],
            [side * 0.6, 0.95],
            [side * 0.6, 0.82],
            [-shaft, 0.64],
        ]
    };
    let mirror = if rng.bool() { 1.0 } else { -1.0 };
    outline.iter().map(|[a, b]| [x + mirror * a, z + b * length]).collect()
}

/// Strokes of letters and symbols, such as BUS, STOP or a bicycle.
fn letters(shapes: &mut Vec<(Paint, Vec<Point>)>, x: f64, z: f64, rng: &mut Rng) {
    let count = rng.i32(1..=4);
    let (wide, high, stroke) = (0.35 + rng.f64() * 0.3, 1.2 + rng.f64() * 1.6, 0.09 + rng.f64() * 0.06);
    for i in 0..count {
        let x = x + (f64::from(i) - f64::from(count) / 2.0) * (wide + 0.15);
        for side in [0.0, wide - stroke] {
            if rng.f32() < 0.75 {
                shapes.push((Paint::Other, bar(x + side, z, stroke, high)));
            }
        }
        for level in [0.0, 0.5, 1.0] {
            if rng.f32() < 0.65 {
                shapes.push((Paint::Other, bar(x, z + level * (high - 0.25), wide, 0.25)));
            }
        }
    }
}

/// How the paint looks: colour, wear and how much brighter than the road.
struct Coat {
    gain: [f32; 3],
    wear: f32,
    grain: Vec<f32>,
}

/// Side of a cell of the pattern of wear, in rows and columns.
const PATCH: usize = 8;

impl Coat {
    fn random(rng: &mut Rng) -> Self {
        let bright = 1.25 + 1.3 * rng.f32();
        let tint = if rng.f32() < 0.12 { [1.05, 0.95, 0.45] } else { [1.0; 3] };
        let grain = (0..(ROWS / PATCH + 2) * (COLUMNS / PATCH + 2)).map(|_| rng.f32()).collect();
        Self { gain: tint.map(|t| (bright * t).max(0.8)), wear: 0.8 * rng.f32().powi(2), grain }
    }

    /// 0 to 1, smooth.
    fn grain(&self, row: usize, column: usize) -> f32 {
        let (r, c) = (row / PATCH, column / PATCH);
        let (fr, fc) = ((row % PATCH) as f32 / PATCH as f32, (column % PATCH) as f32 / PATCH as f32);
        let at = |r: usize, c: usize| self.grain[r * (COLUMNS / PATCH + 2) + c];
        (at(r, c) * (1.0 - fc) + at(r, c + 1) * fc) * (1.0 - fr)
            + (at(r + 1, c) * (1.0 - fc) + at(r + 1, c + 1) * fc) * fr
    }

    fn apply(
        &self,
        outline: &[Point],
        kind: Paint,
        pixels: &mut [[f32; 3]],
        paint: &mut [Option<Paint>],
        seen: &dyn Fn(usize) -> bool,
    ) {
        const FINE: usize = 4;
        // On the grid: columns, and rows from the far end.
        let points: Vec<Point> =
            outline.iter().map(|[x, z]| [x / COLUMN + COLUMNS as f64 / 2.0, ROWS as f64 - (z - NEAR) / ROW]).collect();
        let range = |k: usize, limit: usize, margin: f64| {
            let low = points.iter().map(|p| p[k]).fold(f64::MAX, f64::min) - margin;
            let high = points.iter().map(|p| p[k]).fold(f64::MIN, f64::max) + margin;
            (low.clamp(0.0, limit as f64) as usize, high.clamp(0.0, limit as f64).ceil() as usize)
        };
        let ((left, right), (top, bottom)) = (range(0, COLUMNS, 1.0), range(1, ROWS, 4.0));
        if left >= right || top >= bottom {
            return;
        }
        // Share of each cell that is covered, from thin slices.
        let width = right - left;
        let mut cover = vec![0.0f32; width * (bottom - top)];
        for slice in 0..(bottom - top) * FINE {
            let y = top as f64 + (slice as f64 + 0.5) / FINE as f64;
            let mut cuts: Vec<f64> = (0..points.len())
                .filter_map(|i| {
                    let (a, b) = (points[i], points[(i + 1) % points.len()]);
                    ((a[1] <= y) != (b[1] <= y)).then(|| a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
                })
                .collect();
            cuts.sort_by(f64::total_cmp);
            for pair in cuts.as_chunks::<2>().0 {
                for column in (pair[0].max(left as f64) as usize)..(pair[1].ceil().max(0.0) as usize).min(right) {
                    let share = (pair[1].min(column as f64 + 1.0) - pair[0].max(column as f64)).max(0.0);
                    cover[slice / FINE * width + column - left] += share as f32 / FINE as f32;
                }
            }
        }
        for row in top..bottom {
            // A pixel far away covers more of the road, so paint is blurred along it.
            let forward = NEAR + (ROWS - row) as f64 * ROW;
            let blur = ((forward * forward / 2116.0 / ROW / 2.0) as usize).min(3);
            for column in left..right {
                let at = row * COLUMNS + column;
                if !seen(at) {
                    continue;
                }
                let rows = row.saturating_sub(blur).max(top)..(row + blur + 1).min(bottom);
                let count = 2 * blur + 1;
                let share = rows.map(|r| cover[(r - top) * width + column - left]).sum::<f32>() / count as f32;
                if share < 0.02 {
                    continue;
                }
                let worn = 1.0 - self.wear * self.grain(row, column) * 1.4;
                let alpha = share.min(1.0) * worn.clamp(0.0, 1.0);
                for (value, gain) in pixels[at].iter_mut().zip(self.gain) {
                    // Paint reflects a share of the light, so it is darker in shadow as well.
                    *value += (((*value + 0.02) * gain).min(0.98) - *value) * alpha;
                }
                if share > 0.45 {
                    paint[at] = Some(kind);
                } else if share > 0.15 && paint[at] == Some(Paint::Nothing) {
                    // The edge of a marking may count either way.
                    paint[at] = None;
                }
            }
        }
    }
}

fn develop(pixels: &mut [[f32; 3]], rng: &mut Rng) {
    let gain = [0; 3].map(|_| 0.92 + 0.16 * rng.f32());
    let (exposure, gamma, noise) = (0.7 + 0.6 * rng.f32(), 0.8 + 0.4 * rng.f32(), 0.03 * rng.f32());
    for p in pixels {
        let grain = (rng.f32() + rng.f32() - 1.0) * noise;
        *p = [0, 1, 2].map(|i| ((p[i] * exposure * gain[i]).max(0.0).powf(gamma) + grain).clamp(0.0, 1.0));
    }
}
