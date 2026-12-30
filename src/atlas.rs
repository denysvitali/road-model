//! Puts the paint of all views on one map and turns it into shapes.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Result, ensure};
use burn::tensor::Device;

use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, View};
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
/// Shorter lines and smaller patches are dirt, metres and square metres.
const SHORTEST: f64 = 0.8;
const SMALLEST: f64 = 0.06;

/// What a marking of several patches looks like: stripes, teeth or letters.
struct Group {
    /// Patches this close belong together, metres.
    gap: f64,
    /// Fewer are none.
    patches: usize,
    /// Smallest and largest long side, and short side, of them all together, metres.
    long: (f64, f64),
    short: (f64, f64),
}

/// `None` for what isn't a marking of its own.
fn group(kind: Paint) -> Option<Group> {
    let group = |gap, patches, long, short| Some(Group { gap, patches, long, short });
    match kind {
        Paint::Nothing | Paint::Line => None,
        Paint::Zebra => group(1.1, 3, (2.0, 40.0), (1.5, 8.0)),
        Paint::Stop => group(0.6, 1, (1.8, 15.0), (0.2, 1.0)),
        Paint::Yield => group(0.8, 3, (1.5, 15.0), (0.3, 1.5)),
        Paint::Arrow => group(0.4, 1, (2.2, 8.0), (0.4, 2.5)),
        Paint::Hatch => group(2.5, 3, (2.0, 200.0), (0.4, 12.0)),
        Paint::Other => group(0.7, 2, (0.8, 12.0), (0.5, 5.0)),
    }
}

/// Lines go on over a gap of this length, metres, if nobody has seen what is there, and if they
/// point at each other within this distance.
const UNSEEN: f64 = 9.0;
const ASIDE: f64 = 0.35;
/// Two lines side by side are at least this wide together, metres.
const DOUBLE: f64 = 0.33;
/// Blue in paint against blue in the road around, below which it is yellow.
const YELLOW: f32 = 0.82;

type Point = [f64; 2];

/// A road marking on the map.
pub struct Marking {
    pub kind: Paint,
    /// Latitude and longitude: the middle of a line, or the outline of anything else.
    pub points: Vec<(f64, f64)>,
    /// Metres. Of a line or of all else together.
    pub width: f64,
    pub length: f64,
    pub yellow: bool,
    /// Share of the views that agree.
    pub score: f32,
    /// Stripes, teeth or letters.
    pub patches: usize,
    /// When the car was there, seconds of video.
    pub time: f64,
}

impl Marking {
    pub fn is_double(&self) -> bool {
        self.kind == Paint::Line && self.width >= DOUBLE
    }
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

    fn add(&mut self, view: &View, paint: &[Paint], camera: Point, heading: f64, time: f64) {
        let blue = |p: [u8; 3]| f32::from(p[2]) / (f32::from(p[0]) + f32::from(p[1])).max(1.0);
        let columns = COLUMNS / COARSE;
        let fine = |cell: usize| cell / columns * COARSE * COLUMNS + cell % columns * COARSE;
        let (mut sum, mut count) = (0.0, 0.0f32);
        for (cell, _) in paint.iter().enumerate().filter(|(c, p)| **p == Paint::Nothing && view.seen[fine(*c)]) {
            sum += blue(view.pixels[fine(cell)]);
            count += 1.0;
        }
        let road = (sum / count.max(1.0)).max(0.01);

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
                let (right, forward) = (dx * cos - dy * sin, dx * sin + dy * cos);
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

    /// Lines with their middles, in one piece where only the view between them is missing.
    fn joined(&self, patches: Vec<Vec<usize>>) -> Vec<(Vec<usize>, Vec<Point>)> {
        let mut lines: Vec<_> =
            patches.into_iter().map(|patch| (self.spine(&patch), patch)).map(|(s, p)| (p, s)).collect();
        // Dirt has no direction.
        let long = |line: &(Vec<usize>, Vec<Point>)| length(&line.1) >= 2.0;
        loop {
            let mut best: Option<(f64, usize, usize, bool, bool)> = None;
            for a in (0..lines.len()).filter(|&i| long(&lines[i])) {
                for b in (a + 1..lines.len()).filter(|&i| long(&lines[i])) {
                    for (flip_a, flip_b) in [(false, false), (false, true), (true, false), (true, true)] {
                        // Does the end of one lead to the start of the other?
                        let (end, before) = tip(&lines[a].1, !flip_a);
                        let (start, after) = tip(&lines[b].1, flip_b);
                        let gap = (start[0] - end[0]).hypot(start[1] - end[1]);
                        let nearest = best.map_or(UNSEEN, |b| b.0);
                        if gap < nearest
                            && ahead(before, end, start) < ASIDE
                            && ahead(after, start, end) < ASIDE
                            && self.is_unseen(end, start)
                        {
                            best = Some((gap, a, b, flip_a, flip_b));
                        }
                    }
                }
            }
            let Some((_, a, b, flip_a, flip_b)) = best else { return lines };
            let (cells, mut points) = lines.swap_remove(b);
            let (all, line) = &mut lines[a];
            if flip_a {
                line.reverse();
            }
            if flip_b {
                points.reverse();
            }
            line.extend(points);
            all.extend(cells);
        }
    }

    /// Whether hardly anything between two places was in view.
    fn is_unseen(&self, a: Point, b: Point) -> bool {
        let steps = ((b[0] - a[0]).hypot(b[1] - a[1]) / CELL) as usize + 1;
        let seen = (0..=steps).filter(|&i| {
            let at = [0, 1].map(|k| a[k] + (b[k] - a[k]) * i as f64 / steps as f64);
            let [x, y] = [0, 1].map(|k| ((at[k] - self.corner[k]) / CELL) as usize);
            x < self.size[0] && y < self.size[1] && self.seen[y * self.size[0] + x] > 0.0
        });
        // Ends are ragged by some cells.
        seen.count() <= 10 + steps / 10
    }

    /// The middle of a long thin patch, from end to end.
    fn spine(&self, patch: &[usize]) -> Vec<Point> {
        let inside: std::collections::HashSet<usize> = patch.iter().copied().collect();
        // Steps from a cell to all others. The farthest from anywhere is an end.
        let steps = |from: usize| {
            let mut steps = std::collections::HashMap::from([(from, 0usize)]);
            let mut queue = VecDeque::from([from]);
            let mut last = from;
            while let Some(cell) = queue.pop_front() {
                last = cell;
                let count = steps[&cell] + 1;
                for near in self.around(cell).filter(|near| inside.contains(near)) {
                    steps.entry(near).or_insert_with(|| {
                        queue.push_back(near);
                        count
                    });
                }
            }
            (last, steps)
        };
        let (end, _) = steps(patch[0]);
        let (_, steps) = steps(end);
        // The middle of all cells equally far from the end, half a metre at a time.
        const BIN: usize = 5;
        let bins = steps.values().max().map_or(0, |most| most / BIN) + 1;
        let mut sums = vec![([0.0; 2], 0.0); bins];
        for (cell, step) in &steps {
            let ([east, north], sum) = (self.centre(*cell), &mut sums[step / BIN]);
            sum.0 = [sum.0[0] + east, sum.0[1] + north];
            sum.1 += 1.0;
        }
        sums.iter().filter(|(_, count)| *count > 0.0).map(|(sum, count)| sum.map(|v| v / count)).collect()
    }
}

/// The last (or first) point of a line and one two metres before it, to tell where it points.
fn tip(points: &[Point], last: bool) -> (Point, Point) {
    let at = |i: usize| if last { points[points.len() - 1 - i] } else { points[i] };
    let back = (0..points.len()).find(|&i| (at(i)[0] - at(0)[0]).hypot(at(i)[1] - at(0)[1]) >= 2.0);
    (at(0), at(back.unwrap_or(points.len() - 1)))
}

/// How far beside a target a line passes that comes from `before` over `end`, metres.
fn ahead(before: Point, end: Point, target: Point) -> f64 {
    let (dx, dy) = (end[0] - before[0], end[1] - before[1]);
    let (tx, ty) = (target[0] - end[0], target[1] - end[1]);
    let norm = dx.hypot(dy).max(1e-9);
    if dx * tx + dy * ty <= 0.0 { f64::MAX } else { (dx * ty - dy * tx).abs() / norm }
}

/// Metres from a point to a straight line between two others.
pub fn segment(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let part = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
    (p[0] - a[0] - part * dx).hypot(p[1] - a[1] - part * dy)
}

fn length(points: &[Point]) -> f64 {
    points.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
}

/// Leaves out points that hardly bend a line (Douglas-Peucker).
fn simplify(points: &[Point], tolerance: f64) -> Vec<Point> {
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

/// Longer and shorter side of the box along the main direction of points.
fn sides(points: &[Point]) -> [f64; 2] {
    let outline = hull(points.to_vec());
    let spans = (0..outline.len()).map(|i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        let norm = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        let (ux, uy) = ((b[0] - a[0]) / norm, (b[1] - a[1]) / norm);
        let span = |x: f64, y: f64| {
            let along = outline.iter().map(|p| p[0] * x + p[1] * y);
            along.clone().fold(f64::MIN, f64::max) - along.fold(f64::MAX, f64::min)
        };
        [span(ux, uy), span(-uy, ux)]
    });
    let best = spans.min_by(|a, b| (a[0] * a[1]).total_cmp(&(b[0] * b[1]))).unwrap_or([0.0; 2]);
    [best[0].max(best[1]) + CELL, best[0].min(best[1]) + CELL]
}

/// All markings along a drive. `wanted` tells by the time in seconds which frames to use.
pub fn markings(path: &Path, reader: &Reader, poses: &[Pose], wanted: impl Fn(f64) -> bool) -> Result<Vec<Marking>> {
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
    let mut found = Vec::new();
    let mut sheets = sections.into_iter();
    let mut section = sheets.next().unwrap_or_default();
    let mut sheet = Sheet::new(&section.iter().map(|p| place(p)).collect::<Vec<_>>());
    let by_time = |poses: &[&Pose], ms: u64| poses.iter().find(|p| video::millis(p.time) == ms).copied().copied();
    video::read_frames(path, &wanted, |time, image| {
        let ms = video::millis(time);
        while section.last().is_some_and(|last| video::millis(last.time) < ms) {
            found.extend(shapes(&sheet, ground));
            section = sheets.next().unwrap_or_default();
            if !section.is_empty() {
                sheet = Sheet::new(&section.iter().map(|p| place(p)).collect::<Vec<_>>());
            }
        }
        if let Some(pose) = by_time(&section, ms) {
            let view = View::new(&image);
            let paint = reader.read(&view, &device);
            sheet.add(&view, &paint, place(&pose), pose.heading_deg.to_radians(), time);
        }
        Ok(())
    })?;
    found.extend(shapes(&sheet, ground));
    Ok(found)
}

fn shapes(sheet: &Sheet, ground: LocalFrame) -> Vec<Marking> {
    let kinds = sheet.settle();
    let mut found = Vec::new();
    let marking = |kind: Paint, cells: &[usize], points: Vec<Point>, [length, width]: [f64; 2], patches: usize| {
        let votes = cells.iter().map(|&c| sheet.paint[c].iter().sum::<f32>()).sum::<f32>();
        Marking {
            kind,
            points: points.into_iter().map(|p| ground.to_global(p)).collect(),
            width,
            length,
            yellow: cells.iter().map(|&c| sheet.blue[c]).sum::<f32>() / votes < YELLOW,
            score: votes / cells.iter().map(|&c| sheet.seen[c]).sum::<f32>(),
            patches,
            time: f64::from(sheet.time[cells[cells.len() / 2]]),
        }
    };
    let (lines, areas): (Vec<_>, Vec<_>) =
        sheet.patches(&kinds).into_iter().partition(|(kind, _)| *kind == Paint::Line);
    for (patch, spine) in sheet.joined(lines.into_iter().map(|(_, patch)| patch).collect()) {
        let kind = Paint::Line;
        let long = length(&spine) + 5.0 * CELL;
        if long >= SHORTEST && spine.len() > 1 {
            // Without the gaps, which have no cells.
            let covered = patch.len() as f64 * CELL * CELL;
            let painted = spine.windows(2).map(length).filter(|step| *step < 1.5).sum::<f64>() + 5.0 * CELL;
            let width = covered / painted;
            found.push(marking(kind, &patch, simplify(&spine, 0.05), [long, width], 1));
        }
    }
    for kind in Paint::ALL {
        let Some(group) = group(kind) else { continue };
        let large = |(k, patch): &&(Paint, Vec<usize>)| *k == kind && patch.len() as f64 * CELL * CELL >= SMALLEST;
        for patches in sheet.neighbours(areas.iter().filter(large).map(|(_, p)| p.clone()).collect(), group.gap) {
            let cells = patches.concat();
            let points: Vec<_> = cells.iter().map(|&c| sheet.centre(c)).collect();
            let [long, short] = sides(&points);
            let fits = |v: f64, (least, most): (f64, f64)| (least..=most).contains(&v);
            if patches.len() >= group.patches && fits(long, group.long) && fits(short, group.short) {
                found.push(marking(kind, &cells, simplify(&hull(points), 0.1), [long, short], patches.len()));
            }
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
    fn joins_a_line_over_views_and_counts_stripes() {
        let ground = LocalFrame::new(46.0, 9.0);
        let heading: f64 = 0.6;
        let (sin, cos) = heading.sin_cos();
        // The car goes 16 m between two views.
        let places = [[0.0, 0.0], [16.0 * sin, 16.0 * cos]];
        let mut sheet = Sheet::new(&places);
        for (i, camera) in places.into_iter().enumerate() {
            let ahead = i as f64 * 16.0;
            let (view, paint) = look(|right, forward| {
                let along = forward + ahead;
                let stripe = (30.0..34.0).contains(&along) && right.abs() < 2.5 && right.rem_euclid(1.0) < 0.5;
                let dirt = (right + 4.0).abs() < 0.3 && (along - 12.0).abs() < 0.3;
                if dirt {
                    Paint::Stop
                } else if (right - 3.0).abs() < 0.1 {
                    Paint::Line
                } else if stripe {
                    Paint::Zebra
                } else {
                    Paint::Nothing
                }
            });
            sheet.add(&view, &paint, camera, heading, 1.0);
        }
        let found = shapes(&sheet, ground);
        let lines: Vec<_> = found.iter().filter(|m| m.kind == Paint::Line).collect();
        assert_eq!(lines.len(), 1);
        assert!((lines[0].length - 35.2).abs() < 1.0, "{}", lines[0].length);
        assert!(!lines[0].is_double() && lines[0].points.len() <= 4);
        for &(latitude, longitude) in &lines[0].points {
            let [east, north] = ground.to_local(latitude, longitude);
            assert!((east * cos - north * sin - 3.0).abs() < 0.1, "off the line");
        }
        let crossings: Vec<_> = found.iter().filter(|m| m.kind == Paint::Zebra).collect();
        assert_eq!(crossings.len(), 1);
        assert_eq!(crossings[0].patches, 5);
        // Dirt of the size of a hand is not a stop line.
        assert_eq!(found.len(), 2);
        assert!((crossings[0].width - 4.0).abs() < 0.4 && (crossings[0].length - 4.7).abs() < 0.5);
    }

    #[test]
    fn joins_lines_only_where_nobody_looked() {
        let ground = LocalFrame::new(46.0, 9.0);
        // Views reach 19 m, so 24 m from one to the next leaves a gap of 5 m.
        let places = [[0.0, 0.0], [0.0, 24.0]];
        let map = |painted: &dyn Fn(f64) -> bool| {
            let mut sheet = Sheet::new(&places);
            for camera in places {
                let on = |right: f64, along: f64| (right - 1.0).abs() < 0.1 && painted(along);
                let (view, paint) =
                    look(|right, forward| if on(right, forward + camera[1]) { Paint::Line } else { Paint::Nothing });
                sheet.add(&view, &paint, camera, 0.0, 1.0);
            }
            shapes(&sheet, ground)
        };
        let solid = map(&|_| true);
        assert_eq!(solid.len(), 1);
        assert!((solid[0].length - 43.2).abs() < 1.0 && solid[0].width < 0.3, "{} m", solid[0].length);
        // Dashes of 3 m have gaps that everybody can see.
        assert!(map(&|along| along.rem_euclid(7.5) < 3.0).len() >= 5);
    }

    #[test]
    fn simplifies_and_wraps() {
        let straight: Vec<_> = (0..50).map(|i| [f64::from(i), 0.01 * f64::from(i % 2)]).collect();
        assert_eq!(simplify(&straight, 0.05).len(), 2);
        let square = hull(vec![[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0]]);
        assert_eq!(square.len(), 4);
    }
}
