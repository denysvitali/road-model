//! Puts the paint of all views on one map and turns it into shapes.

use std::path::Path;

use anyhow::{Result, ensure};
use burn::tensor::Device;
use image::RgbImage;

use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, Tilt, View};
use crate::lanes::{Lane, Lanes, Pattern};
use crate::paint::{COARSE, Paint, Reader};
use crate::track::{LocalFrame, Pose};
use crate::video;

/// Side of a cell of the map, metres.
const CELL: f64 = 0.1;
/// The drive is worked off in sections of this length, metres. What lies in two is cut there.
const SECTION: f64 = 150.0;
/// How far a view reaches: ahead and to the sides, metres.
const REACH: f64 = NEAR + ROWS as f64 * ROW + 1.0;
/// Share of the views of a place that have to see paint there.
const AGREE: f32 = 0.5;
/// Smaller patches are dirt, square metres.
const SMALLEST: f64 = 0.06;

/// What a marking of several stripes looks like, in metres.
struct Group {
    /// Stripes this close belong together.
    gap: f64,
    /// Fewer are none.
    stripes: usize,
    /// Length and width of a stripe, smallest and largest.
    stripe: [(f64, f64); 2],
    /// Longer and shorter side of them all together.
    all: [(f64, f64); 2],
}

/// Stripes of a marking are parallel within this angle, radians.
const PARALLEL: f64 = 0.2;

/// `None` for what isn't found well enough yet to be of use on a map, and for lines, which have
/// their own way.
fn group(kind: Paint) -> Option<Group> {
    match kind {
        Paint::Zebra => {
            Some(Group { gap: 1.1, stripes: 4, stripe: [(1.2, 8.0), (0.25, 3.0)], all: [(2.5, 40.0), (1.5, 8.0)] })
        }
        Paint::Hatch => {
            Some(Group { gap: 2.6, stripes: 3, stripe: [(0.8, 12.0), (0.15, 1.3)], all: [(2.5, 200.0), (0.6, 12.0)] })
        }
        _ => None,
    }
}

/// Blue in paint against blue in the road around, below which it is yellow.
pub const YELLOW: f32 = 0.82;

/// Share of blue in a colour, against red and green.
pub fn blue(p: [u8; 3]) -> f32 {
    f32::from(p[2]) / (f32::from(p[0]) + f32::from(p[1])).max(1.0)
}

/// The same for the road without its paint: the light has a colour as well.
pub fn road_blue(view: &View, paint: &[Paint]) -> f32 {
    let columns = COLUMNS / COARSE;
    let fine = |cell: usize| cell / columns * COARSE * COLUMNS + cell % columns * COARSE;
    let empty = (0..paint.len()).filter(|&cell| paint[cell] == Paint::Nothing && view.seen[fine(cell)]);
    let (sum, count) = empty.fold((0.0, 0.0f32), |s, cell| (s.0 + blue(view.pixels[fine(cell)]), s.1 + 1.0));
    (sum / count.max(1.0)).max(0.01)
}

type Point = [f64; 2];

/// What a shape on the map stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// One piece of paint as it is on the road, whatever it means.
    Paint,
    /// A whole line, crossing or hatched area, made out from pieces of paint.
    Marking,
}

/// Paint or a road marking on the map.
pub struct Marking {
    pub layer: Layer,
    pub kind: Paint,
    /// Latitude and longitude: the middle of a line, or the outline of anything else.
    pub points: Vec<(f64, f64)>,
    /// Metres. Of a line or of all else together.
    pub width: f64,
    pub length: f64,
    /// Of a line.
    pub pattern: Option<Pattern>,
    pub double: bool,
    pub yellow: bool,
    /// Share of the views that agree.
    pub score: f32,
    /// Stripes, teeth or letters.
    pub patches: usize,
    /// When the car was there, seconds of video.
    pub time: f64,
}

/// What the views say about each cell of a square of the map.
struct Sheet {
    /// East and north of its first cell, metres.
    corner: Point,
    size: [usize; 2],
    seen: Vec<f32>,
    paint: Vec<[f32; Paint::ALL.len()]>,
    /// Sum of blue against the road, weighted like the paint.
    blue: Vec<f32>,
    time: Vec<f32>,
}

impl Sheet {
    fn new(places: &[Point]) -> Self {
        let edge = |k: usize, f: fn(f64, f64) -> f64, from: f64| places.iter().map(|p| p[k]).fold(from, f);
        let corner = [0, 1].map(|k| edge(k, f64::min, f64::MAX) - REACH);
        let size = [0, 1].map(|k| ((edge(k, f64::max, f64::MIN) + REACH - corner[k]) / CELL).ceil() as usize);
        let cells = size[0] * size[1];
        Self {
            corner,
            size,
            seen: vec![0.0; cells],
            paint: vec![[0.0; Paint::ALL.len()]; cells],
            blue: vec![0.0; cells],
            time: vec![0.0; cells],
        }
    }

    fn centre(&self, cell: usize) -> Point {
        let at = [cell % self.size[0], cell / self.size[0]];
        [0, 1].map(|k| self.corner[k] + (at[k] as f64 + 0.5) * CELL)
    }

    fn add(&mut self, view: &View, paint: &[Paint], tilt: Tilt, (camera, heading): (Point, f64), time: f64) {
        let columns = COLUMNS / COARSE;
        let road = road_blue(view, paint);

        let (sin, cos) = heading.sin_cos();
        let range = |k: usize| {
            let at = |v: f64| ((v - self.corner[k]) / CELL).max(0.0) as usize;
            at(camera[k] - REACH)..at(camera[k] + REACH).min(self.size[k])
        };
        for y in range(1) {
            for x in range(0) {
                let cell = y * self.size[0] + x;
                let [east, north] = self.centre(cell);
                let (dx, dy) = (east - camera[0], north - camera[1]);
                let [right, forward] = tilt.shown([dx * cos - dy * sin, dx * sin + dy * cos]);
                let row = ROWS as f64 - (forward - NEAR) / ROW;
                let column = right / COLUMN + COLUMNS as f64 / 2.0;
                if row < 0.0 || column < 0.0 || row >= ROWS as f64 || column >= COLUMNS as f64 {
                    continue;
                }
                let (row, column) = (row as usize, column as usize);
                if !view.seen[row * COLUMNS + column] {
                    continue;
                }
                // Up close it is sharper, and the road's slope matters less.
                let weight = (10.0 / forward).powi(2) as f32;
                self.seen[cell] += weight;
                self.time[cell] = time as f32;
                let kind = paint[row / COARSE * columns + column / COARSE];
                if kind != Paint::Nothing {
                    self.paint[cell][kind as usize] += weight;
                    self.blue[cell] += weight * blue(view.pixels[row * COLUMNS + column]) / road;
                }
            }
        }
    }

    /// Kind of each cell, where the views agree that there is paint.
    fn settle(&self) -> Vec<Paint> {
        let settle = |cell: usize| {
            let votes = &self.paint[cell];
            let total: f32 = votes.iter().sum();
            if total <= 0.0 || total < AGREE * self.seen[cell] {
                return Paint::Nothing;
            }
            Paint::ALL
                .into_iter()
                .max_by(|a, b| votes[*a as usize].total_cmp(&votes[*b as usize]))
                .unwrap_or(Paint::Nothing)
        };
        (0..self.seen.len()).map(settle).collect()
    }

    /// Cells of one kind that touch.
    fn patches(&self, kinds: &[Paint]) -> Vec<(Paint, Vec<usize>)> {
        let mut done = vec![false; kinds.len()];
        let mut patches = Vec::new();
        for start in 0..kinds.len() {
            if done[start] || kinds[start] == Paint::Nothing {
                continue;
            }
            done[start] = true;
            let mut patch = vec![start];
            let mut next = 0;
            while next < patch.len() {
                for near in self.around(patch[next]) {
                    if !done[near] && kinds[near] == kinds[start] {
                        done[near] = true;
                        patch.push(near);
                    }
                }
                next += 1;
            }
            patches.push((kinds[start], patch));
        }
        patches
    }

    fn around(&self, cell: usize) -> impl Iterator<Item = usize> + use<> {
        let [width, height] = self.size;
        let (x, y) = (cell % width, cell / width);
        let rows = y.saturating_sub(1)..(y + 2).min(height);
        rows.flat_map(move |y| (x.saturating_sub(1)..(x + 2).min(width)).map(move |x| y * width + x))
    }

    /// The border of a patch, along the edges of its cells.
    fn outline(&self, cells: &[usize]) -> Vec<Point> {
        let inside: std::collections::HashSet<usize> = cells.iter().copied().collect();
        let width = self.size[0];
        // Corners are numbered like cells, with one more per row. The patch is to the left.
        let corner = |x: usize, y: usize| y * (width + 1) + x;
        let mut edges: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for &cell in cells {
            let (x, y) = (cell % width, cell / width);
            let is_in = |dx: isize, dy: isize| {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                nx >= 0 && ny >= 0 && (nx as usize) < width && inside.contains(&(ny as usize * width + nx as usize))
            };
            let mut edge = |from: usize, to: usize| edges.entry(from).or_default().push(to);
            if !is_in(0, -1) {
                edge(corner(x, y), corner(x + 1, y));
            }
            if !is_in(1, 0) {
                edge(corner(x + 1, y), corner(x + 1, y + 1));
            }
            if !is_in(0, 1) {
                edge(corner(x + 1, y + 1), corner(x, y + 1));
            }
            if !is_in(-1, 0) {
                edge(corner(x, y + 1), corner(x, y));
            }
        }
        // The first corner is on the outside. Where cells only touch at a corner there are two
        // ways on: the one that turns most to the right stays around the whole patch.
        let Some(&start) = edges.keys().next() else { return Vec::new() };
        let place = |c: usize| [(c % (width + 1)) as f64, (c / (width + 1)) as f64];
        let mut ring = vec![start];
        let mut heading = [1.0, 0.0];
        let mut at = start;
        while let Some(ways) = edges.get_mut(&at).filter(|ways| !ways.is_empty()) {
            let turn = |to: usize| {
                let (a, b) = (place(at), place(to));
                heading[0] * (b[1] - a[1]) - heading[1] * (b[0] - a[0])
            };
            let next = (0..ways.len()).min_by(|&i, &k| turn(ways[i]).total_cmp(&turn(ways[k]))).expect("not empty");
            let to = ways.swap_remove(next);
            heading = [place(to)[0] - place(at)[0], place(to)[1] - place(at)[1]];
            at = to;
            if at == start {
                break;
            }
            ring.push(at);
        }
        ring.into_iter().map(|c| [0, 1].map(|k| self.corner[k] + place(c)[k] * CELL)).collect()
    }

    /// Patches in groups, with less than `gap` metres from one to the next.
    fn neighbours(&self, mut patches: Vec<Vec<usize>>, gap: f64) -> Vec<Vec<Vec<usize>>> {
        let mut groups = Vec::new();
        while let Some(patch) = patches.pop() {
            let mut group = vec![patch];
            let mut next = 0;
            while next < group.len() {
                let outline = hull(group[next].iter().map(|&c| self.centre(c)).collect());
                let close = |other: &Vec<usize>| {
                    other.iter().step_by(3).any(|&c| {
                        let p = self.centre(c);
                        let corner = |i: usize| outline[i % outline.len()];
                        (0..outline.len()).any(|i| segment(p, corner(i), corner(i + 1)) < gap)
                    })
                };
                let (near, far): (Vec<_>, Vec<_>) = patches.into_iter().partition(close);
                patches = far;
                group.extend(near);
                next += 1;
            }
            groups.push(group);
        }
        groups
    }
}

/// Metres from a point to a straight line between two others.
pub fn segment(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let part = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
    (p[0] - a[0] - part * dx).hypot(p[1] - a[1] - part * dy)
}

/// Leaves out points that hardly bend a line (Douglas-Peucker).
pub fn simplify(points: &[Point], tolerance: f64) -> Vec<Point> {
    let (Some(a), Some(b)) = (points.first(), points.last()) else { return Vec::new() };
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let norm = dx.hypot(dy).max(1e-9);
    let off = |p: &Point| ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / norm;
    let farthest = (1..points.len().saturating_sub(1)).max_by(|i, k| off(&points[*i]).total_cmp(&off(&points[*k])));
    match farthest.filter(|i| off(&points[*i]) > tolerance) {
        Some(middle) => {
            let mut left = simplify(&points[..=middle], tolerance);
            left.pop();
            left.extend(simplify(&points[middle..], tolerance));
            left
        }
        None if points.len() > 1 => vec![*a, *b],
        None => vec![*a],
    }
}

/// The same for a closed outline.
fn simplify_ring(ring: &[Point], tolerance: f64) -> Vec<Point> {
    let far = |p: &Point| (p[0] - ring[0][0]).hypot(p[1] - ring[0][1]);
    let Some(split) = (0..ring.len()).max_by(|&a, &b| far(&ring[a]).total_cmp(&far(&ring[b]))) else {
        return Vec::new();
    };
    let mut there = simplify(&ring[..=split], tolerance);
    let back: Vec<_> = ring[split..].iter().chain([&ring[0]]).copied().collect();
    there.pop();
    there.extend(simplify(&back, tolerance));
    there.pop();
    there
}

/// Outline of the smallest convex area around points, counterclockwise.
fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut outline: Vec<Point> = Vec::new();
    for pass in 0..2 {
        let start = outline.len();
        for p in &points {
            while outline.len() >= start + 2 {
                let (a, b) = (outline[outline.len() - 2], outline[outline.len() - 1]);
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0 {
                    break;
                }
                outline.pop();
            }
            outline.push(*p);
        }
        outline.pop();
        if pass == 0 {
            points.reverse();
        }
    }
    outline
}

/// The smallest box around points.
struct Around {
    corners: [Point; 4],
    long: f64,
    short: f64,
    /// Of its longer side, 0 to π.
    direction: f64,
}

fn around(points: &[Point]) -> Around {
    let outline = hull(points.to_vec());
    let boxes = (0..outline.len()).map(|i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        let norm = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        let (ux, uy) = ((b[0] - a[0]) / norm, (b[1] - a[1]) / norm);
        // From half a cell before the first to half a cell behind the last.
        let span = |x: f64, y: f64| {
            let along = outline.iter().map(|p| p[0] * x + p[1] * y);
            (along.clone().fold(f64::MAX, f64::min) - CELL / 2.0, along.fold(f64::MIN, f64::max) + CELL / 2.0)
        };
        let ((u0, u1), (v0, v1)) = (span(ux, uy), span(-uy, ux));
        let corner = |u: f64, v: f64| [u * ux - v * uy, u * uy + v * ux];
        let (length, width) = (u1 - u0, v1 - v0);
        let direction = if length >= width { uy.atan2(ux) } else { ux.atan2(-uy) };
        Around {
            corners: [corner(u0, v0), corner(u1, v0), corner(u1, v1), corner(u0, v1)],
            long: length.max(width),
            short: length.min(width),
            direction: direction.rem_euclid(std::f64::consts::PI),
        }
    });
    let smallest = boxes.min_by(|a, b| (a.long * a.short).total_cmp(&(b.long * b.short)));
    smallest.unwrap_or(Around { corners: [[0.0; 2]; 4], long: 0.0, short: 0.0, direction: 0.0 })
}

/// Whether directions without front and back are about the same.
fn are_parallel(directions: &[f64]) -> bool {
    // Doubled angles turn opposite ends into one.
    let (sin, cos) = directions.iter().fold((0.0, 0.0), |s, d| (s.0 + (2.0 * d).sin(), s.1 + (2.0 * d).cos()));
    let mean = sin.atan2(cos);
    let mut off: Vec<_> =
        directions.iter().map(|d| (((2.0 * d - mean).sin()).atan2((2.0 * d - mean).cos()) / 2.0).abs()).collect();
    off.sort_by(f64::total_cmp);
    // One of them may be ragged.
    off.get(off.len() * 3 / 4).is_some_and(|off| *off <= PARALLEL)
}

/// All markings and lanes along a drive. `wanted` tells by the time in seconds which frames to use.
pub fn markings(
    path: &Path,
    reader: &Reader,
    poses: &[Pose],
    wanted: impl Fn(f64) -> bool,
) -> Result<(Vec<Marking>, Vec<Lane>)> {
    let first = poses.iter().find(|p| wanted(p.time));
    ensure!(first.is_some(), "no frames there");
    let ground = first.map(|p| LocalFrame::new(p.latitude, p.longitude)).expect("just checked");
    let place = |pose: &Pose| ground.to_local(pose.latitude, pose.longitude);
    // Sections of frames that follow each other.
    let mut sections: Vec<Vec<&Pose>> = Vec::new();
    let mut driven = 0.0;
    for pose in poses.iter().filter(|p| wanted(p.time)) {
        let last = sections.last().and_then(|s| s.last());
        let step = last.map_or(f64::MAX, |l| {
            let (a, b) = (place(l), place(pose));
            (a[0] - b[0]).hypot(a[1] - b[1])
        });
        driven += step;
        if step > 100.0 || driven > SECTION {
            sections.push(Vec::new());
            driven = 0.0;
        }
        sections.last_mut().expect("just pushed").push(pose);
    }

    let device = Device::flex();
    let used: Vec<_> = poses.iter().filter(|p| wanted(p.time)).copied().collect();
    let mut lanes = Lanes::new(ground, &used);
    let mut found = Vec::new();
    let mut sheets = sections.into_iter();
    let mut section = sheets.next().unwrap_or_default();
    let mut sheet = Sheet::new(&section.iter().map(|p| place(p)).collect::<Vec<_>>());
    let by_time = |poses: &[&Pose], ms: u64| poses.iter().find(|p| video::millis(p.time) == ms).copied().copied();
    let mut add = |time: f64, view: View, paint: Vec<Paint>| {
        let ms = video::millis(time);
        while section.last().is_some_and(|last| video::millis(last.time) < ms) {
            found.extend(shapes(&sheet, ground));
            section = sheets.next().unwrap_or_default();
            if !section.is_empty() {
                sheet = Sheet::new(&section.iter().map(|p| place(p)).collect::<Vec<_>>());
            }
        }
        if let Some(pose) = by_time(&section, ms) {
            let heading = pose.heading_deg.to_radians();
            let tilt = lanes.add(&view, &paint, place(&pose), heading, ms);
            sheet.add(&view, &paint, tilt, (place(&pose), heading), time);
        }
    };
    // The network runs on one thread, so read as many frames at once as there are.
    let threads = std::thread::available_parallelism()?.get();
    let mut read = |images: Vec<(f64, RgbImage)>| {
        let look = |(time, image): (f64, RgbImage)| {
            let view = View::new(&image);
            let paint = reader.read(&view, &device);
            (time, view, paint)
        };
        let done: Vec<_> = std::thread::scope(|scope| {
            let running: Vec<_> = images.into_iter().map(|image| scope.spawn(|| look(image))).collect();
            running.into_iter().map(|thread| thread.join().expect("reading the road")).collect()
        });
        done.into_iter().for_each(|(time, view, paint)| add(time, view, paint));
    };
    let mut waiting = Vec::new();
    video::read_frames(path, &wanted, |time, image| {
        waiting.push((time, image));
        if waiting.len() == threads {
            read(std::mem::take(&mut waiting));
        }
        Ok(())
    })?;
    read(waiting);
    found.extend(shapes(&sheet, ground));
    let (lines, lanes) = lanes.find();
    found.extend(lines.into_iter().map(|line| Marking {
        layer: Layer::Marking,
        kind: Paint::Line,
        points: line.points,
        width: line.width,
        length: line.length,
        pattern: Some(line.pattern),
        double: line.double,
        yellow: line.yellow,
        score: line.score as f32,
        patches: 1,
        time: line.time,
    }));
    Ok((found, lanes))
}

fn shapes(sheet: &Sheet, ground: LocalFrame) -> Vec<Marking> {
    let kinds = sheet.settle();
    let mut found = Vec::new();
    let areas = sheet.patches(&kinds);
    // All paint first, whether anybody knows what it is or not.
    for (kind, cells) in areas.iter().filter(|(_, cells)| cells.len() as f64 * CELL * CELL >= SMALLEST) {
        let size = around(&cells.iter().map(|&c| sheet.centre(c)).collect::<Vec<_>>());
        let votes = cells.iter().map(|&c| sheet.paint[c].iter().sum::<f32>()).sum::<f32>();
        found.push(Marking {
            layer: Layer::Paint,
            kind: *kind,
            points: simplify_ring(&sheet.outline(cells), 0.1).into_iter().map(|p| ground.to_global(p)).collect(),
            width: size.short,
            length: size.long,
            pattern: None,
            double: false,
            yellow: cells.iter().map(|&c| sheet.blue[c]).sum::<f32>() / votes < YELLOW,
            score: votes / cells.iter().map(|&c| sheet.seen[c]).sum::<f32>(),
            patches: 1,
            time: f64::from(sheet.time[cells[cells.len() / 2]]),
        });
    }
    for kind in Paint::ALL {
        let Some(group) = group(kind) else { continue };
        let fits = |[long, short]: [f64; 2], limits: [(f64, f64); 2]| {
            (limits[0].0..=limits[0].1).contains(&long) && (limits[1].0..=limits[1].1).contains(&short)
        };
        let box_of = |cells: &[usize]| around(&cells.iter().map(|&c| sheet.centre(c)).collect::<Vec<_>>());
        let is_stripe = |(k, patch): &&(Paint, Vec<usize>)| {
            let stripe = box_of(patch);
            *k == kind
                && patch.len() as f64 * CELL * CELL >= SMALLEST
                && fits([stripe.long, stripe.short], group.stripe)
        };
        let stripes = areas.iter().filter(is_stripe).map(|(_, p)| p.clone()).collect();
        for stripes in sheet.neighbours(stripes, group.gap) {
            let directions: Vec<_> = stripes.iter().map(|s| box_of(s).direction).collect();
            let cells = stripes.concat();
            let all = box_of(&cells);
            // Stripes that touch are one patch. A stripe and a gap are about a metre.
            let count: usize = match kind {
                Paint::Zebra => stripes.iter().map(|s| ((box_of(s).short + 0.4).round() as usize).max(1)).sum(),
                _ => stripes.len(),
            };
            if count < group.stripes || !are_parallel(&directions) || !fits([all.long, all.short], group.all) {
                continue;
            }
            // Crossings are rectangles. Hatched areas have any shape.
            let outline = match kind {
                Paint::Zebra => all.corners.to_vec(),
                _ => simplify(&hull(cells.iter().map(|&c| sheet.centre(c)).collect()), 0.1),
            };
            let votes = cells.iter().map(|&c| sheet.paint[c].iter().sum::<f32>()).sum::<f32>();
            found.push(Marking {
                layer: Layer::Marking,
                kind,
                points: outline.into_iter().map(|p| ground.to_global(p)).collect(),
                width: all.short,
                length: all.long,
                pattern: None,
                double: false,
                yellow: cells.iter().map(|&c| sheet.blue[c]).sum::<f32>() / votes < YELLOW,
                score: votes / cells.iter().map(|&c| sheet.seen[c]).sum::<f32>(),
                patches: count,
                time: f64::from(sheet.time[cells[cells.len() / 2]]),
            });
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view that has seen everything, with paint where `painted` says, in metres.
    fn look(painted: impl Fn(f64, f64) -> Paint) -> (View, Vec<Paint>) {
        let view = View { pixels: vec![[90; 3]; ROWS * COLUMNS], seen: vec![true; ROWS * COLUMNS] };
        let columns = COLUMNS / COARSE;
        let paint = (0..ROWS / COARSE * columns).map(|cell| {
            let (row, column) = (cell / columns * COARSE + 1, cell % columns * COARSE + 1);
            let [right, forward] = crate::ground::place(row as f64, column as f64);
            painted(right, forward)
        });
        (view, paint.collect())
    }

    #[test]
    fn stripes_make_a_crossing_and_shadows_do_not() {
        let ground = LocalFrame::new(46.0, 9.0);
        let heading: f64 = 0.6;
        // The car goes 16 m between two views.
        let places = [[0.0, 0.0], [16.0 * heading.sin(), 16.0 * heading.cos()]];
        let map = |painted: &dyn Fn(f64, f64) -> Paint| {
            let mut sheet = Sheet::new(&places);
            for (i, camera) in places.into_iter().enumerate() {
                let (view, paint) = look(|right, forward| painted(right, forward + i as f64 * 16.0));
                sheet.add(&view, &paint, Tilt::default(), (camera, heading), 1.0);
            }
            shapes(&sheet, ground)
        };
        let found = map(&|right, along| {
            let stripe = (30.0..34.0).contains(&along) && right.abs() < 2.5 && right.rem_euclid(1.0) < 0.5;
            if stripe { Paint::Zebra } else { Paint::Nothing }
        });
        // Each stripe as it is, and the crossing that they make.
        let (paint, found): (Vec<_>, Vec<_>) = found.into_iter().partition(|m| m.layer == Layer::Paint);
        assert_eq!(paint.len(), 5);
        for piece in &paint {
            let (long, wide, points) = (piece.length, piece.width, piece.points.len());
            // The grid is askew to the road, so it adds up to a cell to either side.
            let fits = (3.8..4.6).contains(&long) && (0.45..0.95).contains(&wide) && points < 24;
            assert!(fits, "{long:.2} by {wide:.2} m, {points} points");
        }
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].patches, found[0].points.len()), (5, 4));
        assert!((found[0].width - 4.0).abs() < 0.4 && (found[0].length - 4.7).abs() < 0.5);
        // As many blots, but each lies another way.
        let blots = map(&|right, along| {
            let near = |k: i32| {
                let (x, z) = (right - f64::from(k) * 1.2, along - 32.0);
                let turn = f64::from(k) * 0.7;
                (x * turn.cos() - z * turn.sin()).abs() < 0.2 && (x * turn.sin() + z * turn.cos()).abs() < 0.8
            };
            if (-2..=2).any(near) { Paint::Zebra } else { Paint::Nothing }
        });
        // They are paint, but no crossing.
        assert!(blots.len() == 5 && blots.iter().all(|m| m.layer == Layer::Paint), "{}", blots.len());
    }

    #[test]
    fn outlines_keep_the_shape() {
        let sheet = Sheet::new(&[[0.0, 0.0]]);
        // An L of 10 by 10 cells, 3 wide, and a cell that touches it at a corner only.
        let at = |x: usize, y: usize| (100 + y) * sheet.size[0] + 100 + x;
        let mut cells: Vec<_> =
            (0..10).flat_map(|y| (0..if y < 3 { 10 } else { 3 }).map(move |x| (x, y))).map(|(x, y)| at(x, y)).collect();
        cells.push(at(3, 10));
        let ring = simplify_ring(&sheet.outline(&cells), 0.01);
        let area = (0..ring.len()).map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            (a[0] * b[1] - a[1] * b[0]) / 2.0
        });
        assert!((area.sum::<f64>() - 0.52).abs() < 1e-6, "{ring:?}");
    }

    #[test]
    fn simplifies_and_wraps() {
        let straight: Vec<_> = (0..50).map(|i| [f64::from(i), 0.01 * f64::from(i % 2)]).collect();
        assert_eq!(simplify(&straight, 0.05).len(), 2);
        let square = hull(vec![[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0]]);
        assert_eq!(square.len(), 4);
    }
}
