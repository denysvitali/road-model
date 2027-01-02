//! Training pictures for road markings: paint on real roads, seen from above.

use anyhow::{Result, ensure};
use fastrand::Rng;
use image::RgbImage;

use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, View, place, upright};
use burn::tensor::Device;

use crate::paint::{COARSE, Paint, Reader};
use crate::paint_labels::{Labelled, Shape, within};

/// Metres to the right and ahead.
type Point = [f64; 2];

/// Rows and columns of a training picture. It is a piece of a view: the network does the same
/// everywhere, and small pictures train faster.
pub const HIGH: usize = 224;
pub const WIDE: usize = 256;

pub struct Scene {
    /// RGB, 0..=1. Rows by columns.
    pub pixels: Vec<[f32; 3]>,
    /// What is painted there. `None` where nobody knows.
    pub paint: Vec<Option<Paint>>,
}

impl Scene {
    /// The picture and next to it the truth, to look at.
    pub fn to_image(&self) -> RgbImage {
        RgbImage::from_fn(2 * WIDE as u32, HIGH as u32, |x, y| {
            let at = y as usize * WIDE + x as usize % WIDE;
            image::Rgb(if (x as usize) < WIDE {
                self.pixels[at].map(|v| (v * 255.0) as u8)
            } else {
                self.paint[at].map_or([90, 0, 90], Paint::colour)
            })
        })
    }
}

/// Share of scenes on roads that a person reviewed, though they are few.
const REVIEWED: f32 = 0.4;
/// Share of the pictures that are washed out.
const GLARE: f32 = 0.3;

/// Paints roads.
pub struct Crew {
    /// With the paint that is there already, as far as we know it.
    roads: Vec<(View, Vec<Option<Paint>>)>,
    /// How many of them a person reviewed. They come first.
    reviewed: usize,
    rng: Rng,
}

impl Crew {
    /// With a teacher, real paint counts as well where nobody reviewed: what it sees and is brighter
    /// than the road.
    pub fn new(mut views: Vec<(View, Option<&Labelled>)>, teacher: Option<&Reader>, seed: u64) -> Result<Self> {
        ensure!(!views.is_empty(), "no roads to paint");
        views.sort_by_key(|(_, labels)| labels.is_none());
        let reviewed = views.iter().filter(|(_, labels)| labels.is_some()).count();
        let threads = std::thread::available_parallelism()?.get();
        let share = views.len().div_ceil(threads);
        let mut views = views.into_iter();
        let shares: Vec<Vec<_>> = (0..threads).map(|_| views.by_ref().take(share).collect()).collect();
        let roads = std::thread::scope(|scope| {
            let running: Vec<_> = shares
                .into_iter()
                .map(|views| {
                    scope.spawn(move || {
                        let device = Device::flex();
                        let known = |(view, labels): (View, Option<&Labelled>)| {
                            let paint = match labels {
                                Some(labels) => reviewed_paint(&view, labels),
                                None => known(&view, teacher, &device),
                            };
                            (view, paint)
                        };
                        views.into_iter().map(known).collect::<Vec<_>>()
                    })
                })
                .collect();
            running.into_iter().flat_map(|thread| thread.join().expect("looking at roads")).collect()
        });
        Ok(Self { roads, reviewed, rng: Rng::with_seed(seed) })
    }

    pub fn scene(&mut self) -> Scene {
        let rng = &mut self.rng;
        let from = if rng.f32() < REVIEWED && self.reviewed > 0 { self.reviewed } else { self.roads.len() };
        let (view, there) = &self.roads[rng.usize(..from)];
        // Half of the time nothing covers the real paint.
        let untouched = rng.bool() && there.iter().any(|p| p.is_some_and(|p| p != Paint::Nothing));
        let mirror = rng.bool();
        // Rather near the middle, where the road is.
        let corner = [rng.usize(..=ROWS - HIGH), (rng.usize(..=COLUMNS - WIDE) + rng.usize(..=COLUMNS - WIDE)) / 2];
        let source = |at: usize| {
            let column = if mirror { WIDE - 1 - at % WIDE } else { at % WIDE };
            (at / WIDE + corner[0]) * COLUMNS + column + corner[1]
        };
        let mut pixels: Vec<[f32; 3]> =
            (0..HIGH * WIDE).map(|at| view.pixels[source(at)].map(|v| f32::from(v) / 255.0)).collect();
        let mut paint: Vec<_> = (0..HIGH * WIDE).map(|at| there[source(at)]).collect();

        if rng.f32() < 0.5 {
            sunshine(&mut pixels, rng);
        }
        let road = Road::random(rng, corner);
        let shapes = if untouched { Vec::new() } else { road.markings(rng) };
        let coat = Coat::random(rng);
        for (kind, outline) in shapes {
            coat.apply(&road.bend(&outline), kind, corner, &mut pixels, &mut paint, &|at| view.seen[source(at)]);
        }
        if rng.f32() < GLARE {
            glare(&mut pixels, rng, |at| view.seen[source(at)]);
        }
        develop(&mut pixels, rng);
        Scene { pixels, paint }
    }
}

/// The bright places of a view that don't stand upright.
fn maybe_paint(view: &View) -> Vec<bool> {
    let bright = view.bright();
    // What stands upright surely isn't paint, so the network can learn that.
    bright.iter().zip(upright(&bright)).map(|(b, up)| *b && !up).collect()
}

/// What a person says is painted where. `None` where that is open.
fn reviewed_paint(view: &View, labels: &Labelled) -> Vec<Option<Paint>> {
    let (maybe, faint) = (maybe_paint(view), view.faint());
    // A bright dash makes the gap next to it seem faint.
    let at_an_end = |at: usize| {
        let (row, column) = (at / COLUMNS, at % COLUMNS);
        (row.saturating_sub(6)..(row + 7).min(ROWS)).any(|r| maybe[r * COLUMNS + column])
    };
    let paint = |at: usize| {
        let p = place((at / COLUMNS) as f64 + 0.5, (at % COLUMNS) as f64 + 0.5);
        if !view.seen[at] || labels.unsure.iter().any(|area| within(p, *area)) {
            return None;
        }
        let kinds = || labels.shapes.iter().filter(|s| s.distance(p) <= 0.0).map(Shape::kind);
        match kinds().find(|k| *k != Paint::Nothing).or_else(|| kinds().next()) {
            Some(Paint::Nothing) => Some(Paint::Nothing),
            // Outlines are coarser than the paint.
            Some(kind) => (maybe[at] || kind == Paint::Line && faint[at] && !at_an_end(at)).then_some(kind),
            // Bright and not mentioned: nobody looked.
            None => (!near(&maybe, at) && !faint[at]).then_some(Paint::Nothing),
        }
    };
    (0..ROWS * COLUMNS).map(paint).collect()
}

/// What is painted where in a real view, as far as can be told without a person.
fn known(view: &View, teacher: Option<&Reader>, device: &Device) -> Vec<Option<Paint>> {
    let (maybe, faint) = (maybe_paint(view), view.faint());
    let seen = teacher.map(|teacher| teacher.read(view, device));
    let paint = |at: usize| {
        if !view.seen[at] {
            return None;
        }
        let kind = seen
            .as_ref()
            .map_or(Paint::Nothing, |s| s[at / COLUMNS / COARSE * (COLUMNS / COARSE) + at % COLUMNS / COARSE]);
        match (maybe[at], kind) {
            (true, Paint::Line | Paint::Zebra | Paint::Hatch) => Some(kind),
            // Bright, but not known, or known, but not bright: anything goes.
            (false, Paint::Nothing) if !near(&maybe, at) && !faint[at] => Some(Paint::Nothing),
            _ => None,
        }
    };
    let mut paint: Vec<_> = (0..ROWS * COLUMNS).map(paint).collect();
    forget_specks(&mut paint, &maybe);
    paint
}

/// Real paint comes in pieces of some size on a plain road. Grass and railings are bright in many
/// small places, and what the earlier model takes for paint there is open.
fn forget_specks(paint: &mut [Option<Paint>], bright: &[bool]) {
    /// Cells of a piece of paint, and half the side of the square around that has to be plain.
    const PIECE: usize = 40;
    const AROUND: usize = 20;
    /// Largest bright share of the square.
    const BUSY: f64 = 0.35;
    // Sums over all cells above and to the left, to count in squares.
    let mut sums = vec![0u32; (ROWS + 1) * (COLUMNS + 1)];
    for row in 0..ROWS {
        for column in 0..COLUMNS {
            let at = (row + 1) * (COLUMNS + 1) + column + 1;
            sums[at] = sums[at - 1] + sums[at - COLUMNS - 1] - sums[at - COLUMNS - 2]
                + u32::from(bright[row * COLUMNS + column]);
        }
    }
    let share = |at: usize| {
        let (row, column) = (at / COLUMNS, at % COLUMNS);
        let (top, bottom) = (row.saturating_sub(AROUND), (row + AROUND + 1).min(ROWS));
        let (left, right) = (column.saturating_sub(AROUND), (column + AROUND + 1).min(COLUMNS));
        let sum = |r: usize, c: usize| f64::from(sums[r * (COLUMNS + 1) + c]);
        (sum(bottom, right) - sum(top, right) - sum(bottom, left) + sum(top, left))
            / ((bottom - top) * (right - left)) as f64
    };
    let is_paint = |p: Option<Paint>| p.is_some_and(|p| p != Paint::Nothing);
    let mut done = vec![false; paint.len()];
    for start in 0..paint.len() {
        if done[start] || !is_paint(paint[start]) {
            continue;
        }
        done[start] = true;
        let mut piece = vec![start];
        let mut next = 0;
        while next < piece.len() {
            let (row, column) = (piece[next] / COLUMNS, piece[next] % COLUMNS);
            for r in row.saturating_sub(1)..(row + 2).min(ROWS) {
                for c in column.saturating_sub(1)..(column + 2).min(COLUMNS) {
                    let near = r * COLUMNS + c;
                    if !done[near] && is_paint(paint[near]) {
                        done[near] = true;
                        piece.push(near);
                    }
                }
            }
            next += 1;
        }
        let busy = piece.iter().map(|&at| share(at)).sum::<f64>() / piece.len() as f64;
        if piece.len() < PIECE || busy > BUSY {
            for at in piece {
                paint[at] = None;
            }
        }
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
    /// Metres to the right and ahead of the camera. It turns around this place.
    middle: Point,
    angle: f64,
    curve: f64,
}

impl Road {
    /// Through the piece of the view at `corner`.
    fn random(rng: &mut Rng, corner: [usize; 2]) -> Self {
        let mut around = |by: f64| (rng.f64() * 2.0 - 1.0) * by;
        let [right, forward] = place((corner[0] + HIGH / 2) as f64, (corner[1] + WIDE / 2) as f64);
        let turn = around(1.0);
        // Mostly straight, sometimes a bend or a junction seen from the side.
        let (angle, curve) = match around(1.0).abs() {
            x if x < 0.6 => (around(0.04), turn * 0.002),
            x if x < 0.9 => (around(0.2), turn * 0.02),
            _ => (around(1.4), 0.0),
        };
        Self { middle: [right + around(3.0), forward], angle, curve }
    }

    fn bend(&self, outline: &[Point]) -> Vec<Point> {
        let mut bent = Vec::new();
        for (i, a) in outline.iter().enumerate() {
            let b = outline[(i + 1) % outline.len()];
            let steps = ((a[1] - b[1]).abs() / 1.0).ceil().max(1.0) as usize;
            for step in 0..steps {
                let part = step as f64 / steps as f64;
                let [x, z] = [0, 1].map(|k| a[k] + (b[k] - a[k]) * part);
                // Shapes have it 16 m ahead.
                let along = z - 16.0;
                let (sin, cos) = self.angle.sin_cos();
                let x = x + self.curve * along * along / 2.0;
                bent.push([self.middle[0] + x * cos + along * sin, self.middle[1] + along * cos - x * sin]);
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
            if rng.f32() < 0.12 {
                blocks(&mut shapes, x, (start, end), rng);
                continue;
            }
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
        // Over the lanes of one direction.
        let first = rng.i32(0..lanes);
        let wide = lane * f64::from(rng.i32(first..lanes) - first + 1);
        let deep = 0.3 + rng.f64() * 0.7;
        let stop = |near: f64| (Paint::Stop, bar(left + lane * f64::from(first) + 0.1, near - deep, wide - 0.2, deep));
        if kind < 0.22 {
            // Zebra crossing: stripes along the road.
            let (length, stripe) = (2.4 + rng.f64() * 2.0, 0.45 + rng.f64() * 0.12);
            let from = left - rng.f64();
            let gap = stripe * (0.9 + 0.25 * rng.f64());
            for i in 0..((right - from) / (stripe + gap)) as i32 + 1 {
                shapes.push((Paint::Zebra, bar(from + f64::from(i) * (stripe + gap), at, stripe, length)));
            }
            if rng.f32() < 0.6 {
                shapes.push(stop(at - 0.8 - rng.f64() * 1.5));
            }
        } else if kind < 0.38 {
            shapes.push(stop(at));
        } else if kind < 0.52 {
            // Teeth of a yield line, pointing at who has to wait.
            let (base, height) = (0.4 + rng.f64() * 0.25, 0.5 + rng.f64() * 0.3);
            let x = left + lane * f64::from(rng.i32(0..lanes));
            for i in 0..(lane / (base * 1.45)) as i32 {
                let x = x + 0.1 + f64::from(i) * base * 1.45;
                shapes.push((Paint::Yield, vec![[x, at + height], [x + base, at + height], [x + base / 2.0, at]]));
            }
        } else if kind < 0.62 {
            // Speed-bump teeth across the road: much shorter than zebra stripes, not a crossing.
            let (base, length) = (0.35 + rng.f64() * 0.2, 0.5 + rng.f64() * 0.55);
            let gap = base * (0.85 + 0.35 * rng.f64());
            let from = left + 0.1;
            let triangles = rng.bool();
            for i in 0..((right - from) / (base + gap)) as i32 + 1 {
                let x = from + f64::from(i) * (base + gap);
                let shape = if triangles {
                    vec![[x, at], [x + base, at], [x + base / 2.0, at + length]]
                } else {
                    bar(x, at, base, length)
                };
                shapes.push((Paint::Other, shape));
            }
        } else if kind < 0.70 {
            // Double or triple transverse bars that slow drivers down, not a stop line.
            let count = rng.i32(2..=4);
            let thick = 0.18 + rng.f64() * 0.18;
            let step = thick + 0.35 + rng.f64() * 0.75;
            let x = left + lane * f64::from(first) + 0.1;
            for i in 0..count {
                shapes.push((Paint::Other, bar(x, at + f64::from(i) * step, wide - 0.2, thick)));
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
        let (middle, half) = (rng.f32() * HIGH as f32, 1.0 + 25.0 * rng.f32().powi(3));
        let slope = (rng.f32() - 0.5) * 0.8;
        let (wave, phase) = (0.02 + 0.08 * rng.f32(), 6.3 * rng.f32());
        let swing = 5.0 * rng.f32().powi(2);
        let (from, to) = (rng.i32(-100..WIDE as i32 / 2), rng.i32(WIDE as i32 / 2..WIDE as i32 + 100));
        let soft = 0.6 + 2.0 * rng.f32();
        for (at, pixel) in pixels.iter_mut().enumerate() {
            let (row, column) = ((at / WIDE) as f32, (at % WIDE) as f32);
            if !(from..to).contains(&(column as i32)) {
                continue;
            }
            let centre = middle + (column - WIDE as f32 / 2.0) * slope * 0.5 + swing * (column * wave + phase).sin();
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

/// The broad blocks between a road and its exits.
fn blocks(shapes: &mut Vec<(Paint, Vec<Point>)>, x: f64, (start, end): (f64, f64), rng: &mut Rng) {
    let width = 0.3 + rng.f64() * 0.35;
    let (block, gap) = [(3.0, 3.0), (3.0, 2.5), (1.5, 1.5)][rng.usize(..3)];
    let mut z = start - rng.f64() * (block + gap);
    while z < end {
        shapes.push((Paint::Line, bar(x - width / 2.0, z, width, block)));
        z += block + gap;
    }
}

/// Straight on, turning or either, stretched as they are on roads.
fn arrow(x: f64, z: f64, length: f64, rng: &mut Rng) -> Vec<Point> {
    let (shaft, head) = (0.08 + rng.f64() * 0.06, 0.25 + rng.f64() * 0.15);
    let way = rng.f32();
    let outline: Vec<Point> = if way < 0.45 {
        vec![[-shaft, 0.0], [shaft, 0.0], [shaft, 0.6], [head, 0.6], [0.0, 1.0], [-head, 0.6], [-shaft, 0.6]]
    } else if way < 0.65 {
        vec![
            [-shaft, 0.0],
            [shaft, 0.0],
            [shaft, 0.22],
            [0.45, 0.3],
            [0.45, 0.2],
            [0.75, 0.38],
            [0.45, 0.56],
            [0.45, 0.44],
            [shaft, 0.36],
            [shaft, 0.7],
            [head, 0.7],
            [0.0, 1.0],
            [-head, 0.7],
            [-shaft, 0.7],
        ]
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
        // From worn paint that hardly stands out to new paint.
        let bright = 1.12 + 1.4 * rng.f32().powf(1.3);
        let tint = if rng.f32() < 0.12 { [1.05, 0.95, 0.45] } else { [0; 3].map(|_| 0.94 + 0.12 * rng.f32()) };
        let grain = (0..(HIGH / PATCH + 2) * (WIDE / PATCH + 2)).map(|_| rng.f32()).collect();
        Self { gain: tint.map(|t| (bright * t).max(0.8)), wear: 0.8 * rng.f32().powi(2), grain }
    }

    /// 0 to 1, smooth.
    fn grain(&self, row: usize, column: usize) -> f32 {
        let (r, c) = (row / PATCH, column / PATCH);
        let (fr, fc) = ((row % PATCH) as f32 / PATCH as f32, (column % PATCH) as f32 / PATCH as f32);
        let at = |r: usize, c: usize| self.grain[r * (WIDE / PATCH + 2) + c];
        (at(r, c) * (1.0 - fc) + at(r, c + 1) * fc) * (1.0 - fr)
            + (at(r + 1, c) * (1.0 - fc) + at(r + 1, c + 1) * fc) * fr
    }

    fn apply(
        &self,
        outline: &[Point],
        kind: Paint,
        corner: [usize; 2],
        pixels: &mut [[f32; 3]],
        paint: &mut [Option<Paint>],
        seen: &dyn Fn(usize) -> bool,
    ) {
        const FINE: usize = 4;
        // In the picture: columns, and rows from the far end.
        let [first_row, first_column] = corner.map(|c| c as f64);
        let column = |x: f64| x / COLUMN + COLUMNS as f64 / 2.0 - first_column;
        let row = |z: f64| ROWS as f64 - (z - NEAR) / ROW - first_row;
        let points: Vec<Point> = outline.iter().map(|[x, z]| [column(*x), row(*z)]).collect();
        let range = |k: usize, limit: usize, margin: f64| {
            let low = points.iter().map(|p| p[k]).fold(f64::MAX, f64::min) - margin;
            let high = points.iter().map(|p| p[k]).fold(f64::MIN, f64::max) + margin;
            (low.clamp(0.0, limit as f64) as usize, high.clamp(0.0, limit as f64).ceil() as usize)
        };
        let ((left, right), (top, bottom)) = (range(0, WIDE, 1.0), range(1, HIGH, 4.0));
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
            let forward = NEAR + (ROWS - row - corner[0]) as f64 * ROW;
            let blur = ((forward * forward / 2116.0 / ROW / 2.0) as usize).min(3);
            for column in left..right {
                let at = row * WIDE + column;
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

/// A low sun on the windscreen: a veil of light over everything. Cracks fade as much as paint does.
fn glare(pixels: &mut [[f32; 3]], rng: &mut Rng, seen: impl Fn(usize) -> bool) {
    let veil = 0.4 + 0.3 * rng.f32();
    let veil = [1.0, 0.94, 1.0].map(|tint| veil * (tint + 0.06 * rng.f32()));
    // Thicker to one side.
    let (least, slope) = (0.4 + 0.3 * rng.f32(), 0.2 * rng.f32());
    let mirror = rng.bool();
    for (at, pixel) in pixels.iter_mut().enumerate().filter(|(at, _)| seen(*at)) {
        let across = (at % WIDE) as f32 / WIDE as f32;
        let share = least + slope * if mirror { 1.0 - across } else { across };
        for (value, veil) in pixel.iter_mut().zip(veil) {
            *value += (veil - *value) * share;
        }
    }
}

fn develop(pixels: &mut [[f32; 3]], rng: &mut Rng) {
    // Evening sun and shade under trees colour the whole picture.
    let warm = 0.85 + 0.3 * rng.f32();
    let gain = [warm, 1.0, 1.0 / warm].map(|v| v * (0.94 + 0.12 * rng.f32()));
    let (exposure, gamma, noise) = (0.7 + 0.6 * rng.f32(), 0.8 + 0.4 * rng.f32(), 0.03 * rng.f32());
    for p in pixels {
        let grain = (rng.f32() + rng.f32() - 1.0) * noise;
        *p = [0, 1, 2].map(|i| ((p[i] * exposure * gain[i]).max(0.0).powf(gamma) + grain).clamp(0.0, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_lines_and_forgets_grass() {
        let line = |at: usize| (30..33).contains(&(at % COLUMNS));
        // Bright blades, one every other column.
        let grass = |at: usize| at % COLUMNS > 150 && at % 2 == 0;
        let bright: Vec<_> = (0..ROWS * COLUMNS).map(|at| line(at) || grass(at)).collect();
        let mut paint: Vec<_> = bright.iter().map(|b| Some(if *b { Paint::Line } else { Paint::Nothing })).collect();
        // A speck on the plain road.
        paint[100 * COLUMNS + 90] = Some(Paint::Zebra);
        forget_specks(&mut paint, &bright);
        // At the edge of the grass one can't be sure.
        for (at, paint) in paint.iter().enumerate().filter(|(at, _)| !(145..175).contains(&(at % COLUMNS))) {
            let expected = match () {
                () if line(at) => Some(Paint::Line),
                () if grass(at) || at == 100 * COLUMNS + 90 => None,
                () => Some(Paint::Nothing),
            };
            assert_eq!(*paint, expected, "{at}");
        }
    }

    #[test]
    fn believes_the_reviewer() {
        // Two bright lines, one of them the top of a wall, and a third nobody mentioned.
        let line = |at: usize, column: usize| (column..column + 3).contains(&(at % COLUMNS));
        let bright = |at: &usize| [100, 140, 180].iter().any(|c| line(*at, *c));
        let pixels = (0..ROWS * COLUMNS).map(|at| [if bright(&at) { 200 } else { 90 }; 3]).collect();
        let view = View { pixels, seen: vec![true; ROWS * COLUMNS] };
        let along = |column: usize, kind| {
            let ([left, near], [right, far]) = (place(ROWS as f64, column as f64), place(0.0, column as f64 + 3.0));
            Shape::Area { kind, outline: vec![[left, near], [right, near], [right, far], [left, far]] }
        };
        let shapes = vec![along(100, Paint::Line), along(140, Paint::Nothing)];
        let labels = Labelled { ms: 0, shapes, zones: Vec::new(), unsure: Vec::new() };
        let paint = reviewed_paint(&view, &labels);
        let row = 100 * COLUMNS;
        assert_eq!(paint[row + 101], Some(Paint::Line));
        assert_eq!(paint[row + 141], Some(Paint::Nothing));
        assert_eq!(paint[row + 181], None);
        assert_eq!(paint[row + 120], Some(Paint::Nothing));
    }

    #[test]
    fn faint_lines_are_not_taught_as_nothing() {
        // Two faint lines, one reviewed, and a bright dash that ends at row 200.
        let line = |at: usize, column: usize| (column..column + 3).contains(&(at % COLUMNS));
        let light = |at: usize| match () {
            () if line(at, 220) && at / COLUMNS >= 200 => 200,
            () if line(at, 100) || line(at, 180) => 126,
            () => 120,
        };
        let pixels = (0..ROWS * COLUMNS).map(|at| [light(at); 3]).collect();
        let view = View { pixels, seen: vec![true; ROWS * COLUMNS] };
        assert!(!view.bright()[100 * COLUMNS + 101]);
        let along = |column: usize| {
            let ([left, near], [right, far]) = (place(ROWS as f64, column as f64), place(0.0, column as f64 + 3.0));
            Shape::Area { kind: Paint::Line, outline: vec![[left, near], [right, near], [right, far], [left, far]] }
        };
        let labels = Labelled { ms: 0, shapes: vec![along(100), along(220)], zones: Vec::new(), unsure: Vec::new() };
        let paint = reviewed_paint(&view, &labels);
        let at = |row: usize, column: usize| row * COLUMNS + column;
        assert_eq!(paint[at(100, 101)], Some(Paint::Line));
        assert_eq!(paint[at(100, 181)], None);
        assert_eq!(paint[at(100, 140)], Some(Paint::Nothing));
        assert_eq!((paint[at(203, 221)], paint[at(197, 221)]), (Some(Paint::Line), None));
        let guess = known(&view, None, &Device::flex());
        assert_eq!((guess[at(100, 101)], guess[at(100, 140)]), (None, Some(Paint::Nothing)));
        // Where other paint is clear, a faint line is a crack.
        let light = |at: usize| if (230..300).contains(&(at % COLUMNS)) && at % 10 < 3 { 200 } else { light(at) };
        let pixels = (0..ROWS * COLUMNS).map(|at| [light(at); 3]).collect();
        let clear = View { pixels, seen: vec![true; ROWS * COLUMNS] };
        assert_eq!(known(&clear, None, &Device::flex())[at(100, 101)], Some(Paint::Nothing));
    }
}
