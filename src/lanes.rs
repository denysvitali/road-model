//! Lines along the road. The road is unrolled along the way the car took, so that lines are
//! almost straight, and each is followed as far as it goes. Traffic keeps to the right.

use crate::atlas::{YELLOW, blue, road_blue};
use crate::geometry::simplify;
use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, Tilt, View};
use crate::paint::{COARSE, Paint};
use crate::track::{LocalFrame, Pose};

/// Cells of the unrolled road, along and across, metres.
const STEP: f64 = 0.25;
const ACROSS: f64 = 0.05;
/// To either side of the car's way, metres.
const HALF: f64 = 13.0;
const WIDE: usize = (2.0 * HALF / ACROSS) as usize;
/// Frames farther apart than this, in metres or seconds, are different stretches.
const APART: (f64, f64) = (60.0, 4.0);
/// Share of the views of a place that have to see paint there.
const AGREE: f32 = 0.5;
/// Widest line, or two side by side, metres.
const WIDEST: f64 = 0.6;
/// Two are at least this wide together.
const DOUBLE: f64 = 0.33;
/// How far a line may be from where it was headed, metres: positions of frames jitter.
const STRAY: f64 = 0.3;
/// The same for each metre since its last paint, and the most it may be.
const STRAY_ON: f64 = 0.015;
const STRAY_MOST: f64 = 0.7;
/// What it takes to be a line.
struct Rules {
    /// It ends if there is no paint for this long where one could see it, metres.
    gap: f64,
    /// Shorter lines, or such with less paint, are dirt, metres.
    shortest: f64,
    least_paint: f64,
    /// Least share of paint where one could see it.
    least_share: f64,
    /// How many times more paint than the road beside it has.
    contrast: f64,
    /// Nearest clear line, metres.
    apart: f64,
    /// Where there are this many clear lines, one sees well, and the rest is dirt.
    enough: usize,
    /// Over this length it is smoothed, metres.
    smooth: f64,
}
/// Gaps of dashes are up to 7.5 m. Dashes of 3 m with gaps of 4.5 m have a share of 0.4.
const CLEAR: Rules = Rules {
    gap: 12.0,
    shortest: 12.0,
    least_paint: 5.0,
    least_share: 0.25,
    contrast: 0.0,
    apart: SAME,
    enough: usize::MAX,
    smooth: 5.0,
};
/// Against the sun just bits of a line are seen, but over a long way they are still in a row.
const FAINT: Rules = Rules {
    gap: 40.0,
    shortest: 60.0,
    least_paint: 4.0,
    least_share: 0.05,
    contrast: 4.0,
    apart: 2.2,
    enough: 3,
    smooth: 20.0,
};
/// The road beside a line, from its middle, metres.
const BESIDE: (f64, f64) = (0.6, 1.4);
/// Nobody sees the road at the sides between two frames of a fast car. No line goes on after more
/// than this, metres.
const UNSEEN: f64 = 45.0;
/// A line keeps its drift to the side for this long, metres. After that the car's way tells better.
const AHEAD: f64 = 8.0;
/// A line drifts to the side by less than this per metre, except in short pieces of dirt.
const DRIFT: f64 = 0.12;
/// From this share of paint on a line is solid. Some of it is always worn or hidden.
const SOLID: f64 = 0.8;
/// Paint without a gap over this length is a solid line, and not a dash, metres.
const NO_DASH: f64 = 9.0;
/// Closer than this, two lines are one that was seen twice, metres. Real double lines are found as
/// one wide line.
const SAME: f64 = 0.55;
/// Holes up to this length are wear, metres.
const WORN: f64 = 0.75;
/// Narrowest and widest lane, between the middles of its lines, metres.
const LANE: (f64, f64) = (2.3, 4.8);
/// Between cycle lanes, with no painted centre, metres.
const TWO_LANES: std::ops::RangeInclusive<f64> = 5.0..=7.0;
/// Usual lane, to guess where one without a second line ends, and how far off that may be, metres.
const USUAL: f64 = 3.25;
const GUESS: f64 = 1.0;
/// One lane, and what is too narrow to be one if there is a line in it, metres.
const ONE_LANE: std::ops::RangeInclusive<f64> = 3.0..=4.3;
const HALF_LANE: f64 = 2.6;
/// Middle of the car to a line of its lane, metres.
const BESIDE_CAR: (f64, f64) = (0.8, 2.7);
/// Longest dash that is no piece of a solid line, metres.
const LONGEST_DASH: f64 = 8.0;
/// Gaps of dashes that one may cross to the left, and of those between lanes of the same direction.
/// Shorter ones are at the edge of the road, metres.
const CROSSED: std::ops::RangeInclusive<f64> = 1.5..=14.0;
const LANE_GAP: std::ops::RangeInclusive<f64> = 5.0..=14.0;
/// From one line to the next one, where it is too faint to be told otherwise, metres.
const NEXT: std::ops::Range<f64> = 2.8..4.2;
/// A solid line this long is the edge of the road. Those before a junction are shorter, metres.
const EDGE: f64 = 100.0;
/// Shorter lanes are gaps between other things, metres.
const SHORTEST_LANE: f64 = 20.0;
/// A lane that comes back within this was hidden, by a lorry say, and has not ended, metres.
const HIDDEN: f64 = 100.0;
/// A solid line to the left of the car is the middle of the road if there are others to the right over
/// less than this share of it. At the edge of a motorway there are always dashes or an edge.
const ALONE: f64 = 0.1;
type Point = [f64; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pattern {
    Solid,
    /// Usual length of dashes and of the gaps between, metres, if any was seen whole.
    Dashed(Option<(f64, f64)>),
}

pub struct Line {
    /// Latitude and longitude.
    pub points: Vec<(f64, f64)>,
    pub length: f64,
    pub width: f64,
    pub double: bool,
    pub pattern: Pattern,
    pub yellow: bool,
    /// Share of paint where one could see it.
    pub score: f64,
    /// When the car was there, seconds of video.
    pub time: f64,
    /// Row of the strip it starts in, and metres to the right of the car's way from there on.
    first: usize,
    course: Vec<f64>,
    /// Short dashes at the edge, before closing holes from wear.
    short_dashes: bool,
}

impl Line {
    /// Whether it is at the edge of the road. Yellow ones go between the lanes of road works.
    fn is_edge(&self) -> bool {
        self.pattern == Pattern::Solid && !self.yellow && self.length >= EDGE
    }

    /// Gap between its dashes, if it isn't a broken solid line.
    fn gap(&self) -> Option<f64> {
        match self.pattern {
            Pattern::Dashed(Some((dash, gap))) if dash <= LONGEST_DASH => Some(gap),
            _ => None,
        }
    }

    /// Whether it goes between lanes of the same direction.
    fn is_between_lanes(&self) -> bool {
        self.gap().is_some_and(|gap| LANE_GAP.contains(&gap))
    }

    fn can_cross(&self) -> bool {
        self.gap().is_some_and(|gap| CROSSED.contains(&gap))
    }
}

/// The road between two lines beside each other, or beside one if there is no other.
pub struct Lane {
    /// Its middle, latitude and longitude.
    pub points: Vec<(f64, f64)>,
    pub length: f64,
    /// Metres of it where a line was hidden, or worn away.
    pub hidden: f64,
    /// Between the middles of its lines, metres.
    pub width: f64,
    /// What its lines are like. None where it has no line that one could see, but a kerb, say.
    pub left: Option<Pattern>,
    pub right: Option<Pattern>,
    /// Beyond the line at the edge of the road.
    pub shoulder: bool,
    /// Lanes from the car's own: 0 is that, -1 the next to the left.
    pub place: i32,
    /// When the car was there, seconds of video.
    pub time: f64,
}

/// A stretch without breaks, unrolled.
struct Strip {
    /// Place and heading every [`STEP`] metres, and the time there.
    path: Vec<Step>,
    /// How far along each frame is, by its milliseconds.
    frames: Vec<(u64, f64)>,
    /// Weights of the views, and of those that see a line. Rows along the path.
    seen: Vec<u8>,
    paint: Vec<u8>,
    /// Blue in the paint against the road, in hundredths.
    blue: Vec<u8>,
}

pub struct Lanes {
    ground: LocalFrame,
    strips: Vec<Strip>,
}

impl Lanes {
    pub fn new(ground: LocalFrame, poses: &[Pose]) -> Self {
        let place = |p: &Pose| ground.to_local(p.latitude, p.longitude);
        let near = |a: &Pose, b: &Pose| {
            let (p, q) = (place(a), place(b));
            (p[0] - q[0]).hypot(p[1] - q[1]) < APART.0 && b.time - a.time < APART.1
        };
        let strips = poses.chunk_by(near).map(|run| {
            let (path, frames) = unroll(run, place);
            let cells = path.len() * WIDE;
            Strip { path, frames, seen: vec![0; cells], paint: vec![0; cells], blue: vec![0; cells] }
        });
        Self { ground, strips: strips.collect() }
    }

    /// Returns how the car leaned, as far as the lines tell.
    pub fn add(&mut self, view: &View, paint: &[Paint], camera: Point, heading: f64, ms: u64) -> Tilt {
        let found = self.strips.iter_mut().find_map(|strip| {
            let frame = strip.frames.binary_search_by_key(&ms, |f| f.0).ok()?;
            Some((strip.frames[frame].1, strip))
        });
        let Some((along, strip)) = found else { return Tilt::default() };
        let road = road_blue(view, paint);
        let (sin, cos) = heading.sin_cos();
        let from = ((along + NEAR) / STEP) as usize;
        let to = ((along + NEAR + ROWS as f64 * ROW + 2.0) / STEP) as usize;
        let known = strip.frames[strip.frames.len() - 1].1;
        let tilt = tilt(paint, |[right, forward]| {
            let (east, north) = (right * cos + forward * sin, forward * cos - right * sin);
            let mut at = along + forward;
            let mut aside = (0.0, 0.0);
            for _ in 0..3 {
                let (centre, direction, _) = strip.path[((at / STEP) as usize).min(strip.path.len() - 1)];
                let (dx, dy) = (camera[0] + east - centre[0], camera[1] + north - centre[1]);
                let (s, c) = direction.sin_cos();
                at = (at / STEP).floor() * STEP + dx * s + dy * c;
                aside = (dx * c - dy * s, direction - heading);
            }
            // Where the car goes after the last frame is a guess.
            (at <= known).then_some(aside)
        });
        for row in from..to.min(strip.path.len()) {
            let (centre, direction, _) = strip.path[row];
            let (dx, dy) = (direction.cos(), -direction.sin());
            for column in 0..WIDE {
                let aside = (column as f64 + 0.5) * ACROSS - HALF;
                let (east, north) = (centre[0] + aside * dx - camera[0], centre[1] + aside * dy - camera[1]);
                let place = [east * cos - north * sin, east * sin + north * cos];
                let [right, forward] = tilt.shown(place);
                let (r, c) = (ROWS as f64 - (forward - NEAR) / ROW, right / COLUMN + COLUMNS as f64 / 2.0);
                if r < 0.0 || c < 0.0 || r >= ROWS as f64 || c >= COLUMNS as f64 {
                    continue;
                }
                let (r, c) = (r as usize, c as usize);
                if view.seen[r * COLUMNS + c] {
                    let cell = row * WIDE + column;
                    let weight = (2000.0 / (forward * forward)).clamp(2.0, 40.0) as u8;
                    strip.seen[cell] = strip.seen[cell].saturating_add(weight);
                    if paint[r / COARSE * (COLUMNS / COARSE) + c / COARSE] == Paint::Line {
                        strip.paint[cell] = strip.paint[cell].saturating_add(weight);
                        strip.blue[cell] = (100.0 * blue(view.pixels[r * COLUMNS + c]) / road).min(255.0) as u8;
                    }
                }
            }
        }
        tilt
    }

    pub fn find(&self) -> (Vec<Line>, Vec<Lane>) {
        let (mut lines, mut lanes) = (Vec::new(), Vec::new());
        for strip in &self.strips {
            let here = strip.lines(self.ground);
            lanes.extend(strip.lanes(&here, self.ground));
            lines.extend(here);
        }
        (lines, lanes)
    }
}

/// The lean that makes lines run along the road. `aside` tells how far to the right of the car's
/// way a place is, and how much that has turned there, if anybody knows.
fn tilt(paint: &[Paint], aside: impl Fn(Point) -> Option<(f64, f64)>) -> Tilt {
    /// Largest lean, usual lean, and how fine to look.
    const TURN: (f64, f64, f64) = (0.03, 0.012, 0.0025);
    const PITCH: (f64, f64, f64) = (0.006, 0.0025, 0.0005);
    /// What an unusual lean costs, as a share of how well lines fit.
    const COST: f64 = 0.03;
    /// Fewer places with paint say nothing. More than this are no better.
    const PLACES: (usize, usize) = (150, 800);
    const BIN: f64 = 0.1;
    let columns = COLUMNS / COARSE;
    let cells: Vec<_> = (0..paint.len()).filter(|&cell| paint[cell] == Paint::Line).collect();
    let middle = |cell: usize| {
        let fine = |at: usize| (at * COARSE) as f64 + COARSE as f64 / 2.0;
        crate::ground::place(fine(cell / columns), fine(cell % columns))
    };
    let places: Vec<_> =
        cells.iter().step_by(cells.len().div_ceil(PLACES.1).max(1)).map(|&cell| middle(cell)).collect();
    let known = |place: Point| {
        let (aside, turned) = aside(place)?;
        Some((place, aside, turned.sin_cos()))
    };
    let places: Vec<_> = places.into_iter().filter_map(known).collect();
    if places.len() < PLACES.0 {
        return Tilt::default();
    }
    // Lines along the road fill few bins to the side of the car's way, and fill them well.
    let mut bins = vec![0.0f64; (2.0 * HALF / BIN) as usize + 2];
    let mut fit = |tilt: Tilt| {
        bins.fill(0.0);
        for (place, aside, (sin, cos)) in &places {
            let real = tilt.real(*place);
            let aside = aside + (real[0] - place[0]) * cos - (real[1] - place[1]) * sin;
            let at = (aside + HALF) / BIN;
            if !(0.0..2.0 * HALF / BIN).contains(&at) {
                continue;
            }
            bins[at as usize] += 1.0 - at.fract();
            bins[at as usize + 1] += at.fract();
        }
        let unusual = (tilt.turn / TURN.1).powi(2) + (tilt.pitch / PITCH.1).powi(2);
        bins.iter().map(|b| b * b).sum::<f64>() * (1.0 - COST * unusual)
    };
    let steps = |(most, _, step): (f64, f64, f64)| {
        let count = (most / step).round() as i32;
        (-count..=count).map(move |i| f64::from(i) * step)
    };
    let all = steps(TURN).flat_map(|turn| steps(PITCH).map(move |pitch| Tilt { turn, pitch }));
    let fits = all.map(|tilt| (fit(tilt), tilt));
    fits.max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, tilt)| tilt).unwrap_or_default()
}

/// Side of a lane: metres to the right of the car's way, and its line if there is one.
#[derive(Clone, Copy)]
struct Edge {
    aside: f64,
    line: Option<usize>,
}

impl Edge {
    /// Whether it goes on as another one. Those without a line are a guess.
    fn near(self, other: Edge, most: f64) -> bool {
        let most = if self.line.is_some() && other.line.is_some() { most } else { GUESS };
        (self.aside - other.aside).abs() < most
    }
}

/// A place on the car's way, its direction in radians and when the car was there.
type Step = (Point, f64, f64);

/// The car's way as a smooth curve through its poses, and a bit on in the last direction.
fn unroll(run: &[Pose], place: impl Fn(&Pose) -> Point) -> (Vec<Step>, Vec<(u64, f64)>) {
    let mut fine: Vec<(Point, f64)> = Vec::new();
    let mut frames = Vec::new();
    let direction = |p: &Pose| {
        let (sin, cos) = p.heading_deg.to_radians().sin_cos();
        [sin, cos]
    };
    let mut along = 0.0;
    for pair in run.windows(2) {
        let (a, b) = (place(&pair[0]), place(&pair[1]));
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        let (u, v) = (direction(&pair[0]), direction(&pair[1]));
        frames.push((crate::video::millis(pair[0].time), along));
        // Cubic Hermite curve, finely stepped.
        let steps = (length / 0.1).ceil().max(1.0) as usize;
        for step in 0..steps {
            let t = step as f64 / steps as f64;
            let (t2, t3) = (t * t, t * t * t);
            let point = [0, 1].map(|k| {
                (2.0 * t3 - 3.0 * t2 + 1.0) * a[k]
                    + (t3 - 2.0 * t2 + t) * length * u[k]
                    + (3.0 * t2 - 2.0 * t3) * b[k]
                    + (t3 - t2) * length * v[k]
            });
            if let Some((last, _)) = fine.last() {
                along += (point[0] - last[0]).hypot(point[1] - last[1]);
            }
            fine.push((point, pair[0].time + t * (pair[1].time - pair[0].time)));
        }
    }
    let last = &run[run.len() - 1];
    let (end, toward) = (place(last), direction(last));
    if let Some((p, _)) = fine.last() {
        along += (end[0] - p[0]).hypot(end[1] - p[1]);
    }
    frames.push((crate::video::millis(last.time), along));
    for step in 0..280 {
        let ahead = f64::from(step) * 0.1;
        fine.push(([end[0] + ahead * toward[0], end[1] + ahead * toward[1]], last.time));
    }

    // Every STEP metres.
    let mut path: Vec<Step> = Vec::new();
    let (mut driven, mut next) = (0.0, 0.0);
    for pair in fine.windows(2) {
        let ((a, time), (b, _)) = (pair[0], pair[1]);
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        while next < driven + length {
            let t = (next - driven) / length;
            path.push(([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], (b[0] - a[0]).atan2(b[1] - a[1]), time));
            next += STEP;
        }
        driven += length;
    }
    (path, frames)
}

/// A line while it is followed: row, metres to the right of the path, and width.
struct Trail {
    paint: Vec<(usize, f64, f64)>,
    /// Rows since its last paint in which one could have seen some.
    blank: usize,
}

impl Trail {
    /// Where it should be in a row.
    fn expected(&self, row: usize) -> f64 {
        let last = self.paint[self.paint.len() - 1];
        // Straight on from its last ten metres, if there is enough of them to tell.
        let recent = self.paint.iter().rev().take_while(|p| last.0 - p.0 <= (10.0 / STEP) as usize);
        let points: Vec<_> = recent.map(|p| (p.0 as f64 * STEP, p.1)).collect();
        if points.len() < (3.0 / STEP) as usize {
            return last.1;
        }
        let (value, slope) = straight(&points, last.0 as f64 * STEP, |_| 1.0);
        value + slope.clamp(-DRIFT, DRIFT) * ((row - last.0) as f64 * STEP).min(AHEAD)
    }
}

/// Value and slope at `at` of the straight line that fits points best.
fn straight(points: &[(f64, f64)], at: f64, weight: impl Fn(f64) -> f64) -> (f64, f64) {
    let (mut w, mut x, mut y, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (px, py) in points {
        let (dx, k) = (px - at, weight(px - at));
        (w, x, y, xx, xy) = (w + k, x + k * dx, y + k * py, xx + k * dx * dx, xy + k * dx * py);
    }
    let det = w * xx - x * x;
    if det.abs() < 1e-9 { (y / w.max(1e-9), 0.0) } else { ((xx * y - x * xy) / det, (w * xy - x * y) / det) }
}

impl Strip {
    /// Middle and width of each bit of paint across a row.
    fn bits(&self, row: usize) -> Vec<(f64, f64)> {
        let painted = |column: usize| {
            let cell = row * WIDE + column;
            self.paint[cell] > 0 && f32::from(self.paint[cell]) >= AGREE * f32::from(self.seen[cell])
        };
        let mut bits = Vec::new();
        let mut start = None;
        for column in 0..=WIDE {
            match (start, column < WIDE && painted(column)) {
                (None, true) => start = Some(column),
                (Some(first), false) => {
                    let width = (column - first) as f64 * ACROSS;
                    if width <= WIDEST {
                        bits.push(((first + column) as f64 / 2.0 * ACROSS - HALF, width));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        bits
    }

    fn lines(&self, ground: LocalFrame) -> Vec<Line> {
        // Where there is a clear line, by row.
        let mut taken = vec![Vec::new(); self.path.len()];
        let mut lines = Vec::new();
        for rules in [&CLEAR, &FAINT] {
            let trails = self.without_twins(self.trails(rules, &taken), rules);
            let found: Vec<_> = trails.iter().flat_map(|trail| self.line(trail, rules, ground)).collect();
            for line in &found {
                line.course
                    .iter()
                    .enumerate()
                    .for_each(|(i, aside)| taken[line.first + i].push((*aside, line.pattern == Pattern::Solid)));
            }
            lines.extend(found);
        }
        lines
    }

    /// Paint in a row, away from what is `taken`: by row where lines are, and if they are solid.
    fn trails(&self, rules: &Rules, taken: &[Vec<(f64, bool)>]) -> Vec<Trail> {
        let mut open: Vec<Trail> = Vec::new();
        let mut done = Vec::new();
        for row in 0..self.path.len() {
            let (going, ended): (Vec<_>, Vec<_>) = open.into_iter().partition(|t: &Trail| {
                let since = row - t.paint[t.paint.len() - 1].0;
                t.blank as f64 * STEP <= rules.gap && since as f64 * STEP <= UNSEEN
            });
            done.extend(ended);
            open = going;
            let mut bits = self.bits(row);
            bits.retain(|bit| {
                let off = |line: &&(f64, bool)| (line.0 - bit.0).abs();
                let Some(near) = taken[row].iter().min_by(|a, b| off(a).total_cmp(&off(b))) else { return true };
                let outside = taken[row].iter().all(|l| l.0 < bit.0) || taken[row].iter().all(|l| l.0 > bit.0);
                // As far from it as the next line would be, and not off the road.
                let next = NEXT.contains(&off(&near)) && !(near.1 && outside);
                off(&near) >= rules.apart && (taken[row].len() < rules.enough || next)
            });
            let mut pairs = Vec::new();
            for (i, trail) in open.iter().enumerate() {
                let expected = trail.expected(row);
                let since = (row - trail.paint[trail.paint.len() - 1].0) as f64 * STEP;
                let stray = (STRAY + STRAY_ON * since).min(STRAY_MOST);
                for (k, bit) in bits.iter().enumerate() {
                    let off = (bit.0 - expected).abs();
                    if off <= stray {
                        // Of two that fit, the longer line goes on.
                        pairs.push((off - 0.001 * trail.paint.len().min(100) as f64, i, k));
                    }
                }
            }
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (mut trails, mut used) = (vec![false; open.len()], vec![false; bits.len()]);
            for (_, i, k) in pairs {
                if !trails[i] && !used[k] {
                    (trails[i], used[k]) = (true, true);
                    open[i].paint.push((row, bits[k].0, bits[k].1));
                    open[i].blank = 0;
                }
            }
            for (trail, _) in open.iter_mut().zip(&trails).filter(|(_, painted)| !**painted) {
                let column = ((trail.expected(row) + HALF) / ACROSS).clamp(0.0, WIDE as f64 - 1.0) as usize;
                trail.blank += usize::from(self.seen[row * WIDE + column] > 0);
            }
            open.extend(
                (0..bits.len())
                    .filter(|&k| !used[k])
                    .map(|k| Trail { paint: vec![(row, bits[k].0, bits[k].1)], blank: 0 }),
            );
        }
        done.extend(open);
        done
    }

    /// How many times more paint a course has than the road beside it.
    fn contrast(&self, first: usize, course: &[(f64, f64)]) -> f64 {
        let share = |from: f64, to: f64| {
            let (mut paint, mut seen) = (0.0, 0.0);
            for (i, (aside, _)) in course.iter().enumerate() {
                let at = |d: f64| ((aside + d + HALF) / ACROSS).clamp(0.0, WIDE as f64) as usize;
                for cell in (first + i) * WIDE + at(from)..(first + i) * WIDE + at(to) {
                    seen += f64::from(u8::from(self.seen[cell] > 0));
                    paint += f64::from(u8::from(self.paint[cell] > 0));
                }
            }
            paint / f64::max(seen, 1.0)
        };
        let beside = (share(-BESIDE.1, -BESIDE.0) + share(BESIDE.0, BESIDE.1)) / 2.0;
        share(-STRAY, STRAY) / beside.max(1e-6)
    }

    /// Leaves out lines that run beside a better one all the way.
    fn without_twins(&self, mut trails: Vec<Trail>, rules: &Rules) -> Vec<Trail> {
        trails.retain(|t| t.paint.len() as f64 * STEP >= rules.least_paint);
        trails.sort_by_key(|t| std::cmp::Reverse(t.paint.len()));
        // Rows by their number, to look up where a line is.
        let mut taken: Vec<Vec<f64>> = vec![Vec::new(); self.path.len()];
        let mut kept = Vec::new();
        for trail in trails {
            let beside =
                |&&(row, aside, _): &&(usize, f64, f64)| taken[row].iter().any(|t| (t - aside).abs() < rules.apart);
            if trail.paint.iter().filter(beside).count() * 2 > trail.paint.len() {
                continue;
            }
            // Also in its gaps, where it is on the straight way between its paint.
            for pair in trail.paint.windows(2) {
                let ((a, from, _), (b, to, _)) = (pair[0], pair[1]);
                for (i, row) in taken[a..b].iter_mut().enumerate() {
                    row.push(from + (to - from) * i as f64 / (b - a) as f64);
                }
            }
            kept.push(trail);
        }
        kept
    }

    /// The parts of a trail that are lines, each solid or dashed.
    fn line(&self, Trail { paint: trail, .. }: &Trail, rules: &Rules, ground: LocalFrame) -> Vec<Line> {
        let (first, last) = (trail[0].0, trail[trail.len() - 1].0);
        if (last - first + 1) as f64 * STEP < rules.shortest {
            return Vec::new();
        }
        let points: Vec<_> = trail.iter().map(|p| (p.0 as f64 * STEP, p.1)).collect();
        // Only what is near counts, so look at no more.
        let smooth = |row: usize| {
            let along = row as f64 * STEP;
            // Also the paint before and after a long gap.
            let next = points.partition_point(|p| p.0 < along);
            let from = points.partition_point(|p| p.0 < along - 4.0 * rules.smooth).min(next.saturating_sub(1));
            let to = points.partition_point(|p| p.0 <= along + 4.0 * rules.smooth).max((next + 1).min(points.len()));
            straight(&points[from..to], along, |d| (-(d / rules.smooth).powi(2)).exp() + 1e-6)
        };
        let course: Vec<_> = (first..=last).map(smooth).collect();

        if rules.contrast > 0.0 && self.contrast(first, &course) < rules.contrast {
            return Vec::new();
        }

        // Along it: is there paint, none, or has nobody looked?
        let mut painted = trail.iter().map(|p| p.0).peekable();
        let mut state: Vec<_> = (first..=last)
            .map(|row| {
                let column = ((course[row - first].0 + HALF) / ACROSS).clamp(0.0, WIDE as f64 - 1.0) as usize;
                if painted.next_if_eq(&row).is_some() {
                    Some(true)
                } else {
                    (self.seen[row * WIDE + column] > 0).then_some(false)
                }
            })
            .collect();
        // Cycle lane dashes can have gaps of just 0.5 m. The wear filter closes them.
        let raw = state.clone();
        fill(&mut state);

        let mut lines = Vec::new();
        // Too little is seen of a faint one to tell parts of it apart.
        let parts = if rules.contrast > 0.0 { vec![(0, state.len())] } else { parts(&state) };
        for (from, to) in parts {
            let part = &state[from..to];
            let count = |what: Option<bool>| part.iter().filter(|s| **s == what).count() as f64;
            let (paint, none) = (count(Some(true)), count(Some(false)));
            let score = paint / (paint + none).max(1.0);
            let length = (to - from) as f64 * STEP;
            let drift = course[from..to].iter().map(|c| c.1.abs()).sum::<f64>() / (to - from) as f64;
            if length < rules.shortest || paint * STEP < rules.least_paint || score < rules.least_share || drift > DRIFT
            {
                continue;
            }
            let here = || trail.iter().filter(|p| (first + from..first + to).contains(&p.0));
            let mut widths: Vec<_> = here().map(|p| p.2).collect();
            widths.sort_by(f64::total_cmp);
            let width = widths.get(widths.len() / 2).copied().unwrap_or_default();
            let blue = |p: &(usize, f64, f64)| self.blue[p.0 * WIDE + ((p.1 + HALF) / ACROSS) as usize];
            let mut blues: Vec<_> = here().map(blue).filter(|blue| *blue > 0).collect();
            blues.sort_unstable();
            let course: Vec<_> = course[from..to].iter().map(|c| c.0).collect();
            lines.push(Line {
                points: self.places(first + from, &course, ground),
                length,
                width,
                double: width >= DOUBLE,
                pattern: if score >= SOLID { Pattern::Solid } else { Pattern::Dashed(rhythm(part, 1)) },
                yellow: blues.get(blues.len() / 2).is_some_and(|blue| f32::from(*blue) < 100.0 * YELLOW),
                score,
                time: self.path[first + (from + to) / 2].2,
                first: first + from,
                course,
                short_dashes: rhythm(&raw[from..to], 4)
                    .is_some_and(|(dash, gap)| (0.5..=2.0).contains(&dash) && (0.5..*CROSSED.start()).contains(&gap)),
            });
        }
        lines
    }

    /// On the map: what goes `course` metres to the right of the car's way, from row `first` on.
    fn places(&self, first: usize, course: &[f64], ground: LocalFrame) -> Vec<(f64, f64)> {
        const EVERY: usize = 8;
        let last = course.len() - 1;
        let place = |i: usize| {
            let (centre, direction, _) = self.path[first + i];
            [centre[0] + course[i] * direction.cos(), centre[1] - course[i] * direction.sin()]
        };
        let places: Vec<Point> = (0..last).step_by(EVERY).chain([last]).map(place).collect();
        simplify(&places, 0.05).into_iter().map(|p| ground.to_global(p)).collect()
    }

    /// Pairs of lines beside each other, as long as they stay so.
    fn lanes(&self, lines: &[Line], ground: LocalFrame) -> Vec<Lane> {
        // In each row the lines from left to right.
        let mut rows: Vec<Vec<(f64, usize)>> = vec![Vec::new(); self.path.len()];
        for (i, line) in lines.iter().enumerate() {
            for (row, aside) in line.course.iter().enumerate() {
                rows[line.first + row].push((*aside, i));
            }
        }
        for row in &mut rows {
            row.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let centres = centres(&rows, lines);
        let middles = unpainted_middles(&rows, lines);
        // Lanes that go on: first row, and left and right edge in each row.
        type Open = (usize, Vec<[Edge; 2]>);
        let (mut open, mut done): (Vec<Open>, Vec<Open>) = (Vec::new(), Vec::new());
        // Rows where the car is in the leftmost lane of several.
        let mut leftmost = Vec::new();
        for (row, found) in rows.iter().enumerate() {
            let mut edges: Vec<_> = found.iter().map(|&(aside, line)| Edge { aside, line: Some(line) }).collect();
            without_middles(&mut edges);
            if let Some(aside) = middles[row] {
                edges.insert(edges.partition_point(|e| e.aside < aside), Edge { aside, line: None });
                leftmost.push(false);
            } else {
                leftmost.push(add_unpainted(&mut edges, lines, &centres));
            }
            let mut here = Vec::new();
            for pair in edges.windows(2) {
                let [left, right] = [pair[0], pair[1]];
                if !(LANE.0..=LANE.1).contains(&(right.aside - left.aside)) {
                    continue;
                }
                // Its lines may change, say from solid to dashed, while the lane goes on.
                let same = |lane: &Open| {
                    let [l, r] = lane.1[lane.1.len() - 1];
                    l.near(left, STRAY) && r.near(right, STRAY)
                };
                let before = open.iter().position(same).map(|i| open.swap_remove(i));
                let mut lane = before.unwrap_or((row, Vec::new()));
                lane.1.push([left, right]);
                here.push(lane);
            }
            done.append(&mut open);
            open = here;
        }
        done.append(&mut open);
        done.sort_by_key(|lane| lane.0);
        // With the rows that were hidden.
        let mut joined: Vec<(Open, usize)> = Vec::new();
        for (first, edges) in done {
            let follows = |((start, before), _): &(Open, usize)| {
                let (end, [l, r]) = (start + before.len(), before[before.len() - 1]);
                first >= end
                    && (first - end) as f64 * STEP <= HIDDEN
                    && l.near(edges[0][0], STRAY_MOST)
                    && r.near(edges[0][1], STRAY_MOST)
            };
            // The one that ended last.
            let before = joined.iter_mut().filter(|lane| follows(lane)).max_by_key(|lane| lane.0.0 + lane.0.1.len());
            if let Some(((start, before), hidden)) = before {
                let (gap, from, to) = (first - *start - before.len(), before[before.len() - 1], edges[0]);
                let between = |i: usize, side: usize| {
                    let part = (i + 1) as f64 / (gap + 1) as f64;
                    Edge { aside: from[side].aside + (to[side].aside - from[side].aside) * part, line: None }
                };
                before.extend((0..gap).map(|i| [between(i, 0), between(i, 1)]));
                before.extend(edges);
                *hidden += gap;
            } else {
                joined.push(((first, edges), 0));
            }
        }
        joined.retain(|((_, edges), hidden)| (edges.len() - hidden) as f64 * STEP >= SHORTEST_LANE);

        let lane = |((first, edges), _): (Open, usize)| {
            let middle: Vec<_> = edges.iter().map(|[l, r]| (l.aside + r.aside) / 2.0).collect();
            let mut widths: Vec<_> = edges.iter().map(|[l, r]| r.aside - l.aside).collect();
            widths.sort_by(f64::total_cmp);
            let width = widths[widths.len() / 2];
            let half = middle.len() / 2;
            let mut asides = middle.clone();
            asides.sort_by(f64::total_cmp);
            // By the lines that were seen.
            let seen = |side: usize| edges.iter().filter_map(|edge| edge[side].line).collect::<Vec<_>>();
            let pattern = |side: usize| {
                let mut along = seen(side);
                along.sort_unstable();
                let longest = along.chunk_by(|a, b| a == b).max_by_key(|run| run.len());
                longest.filter(|_| along.len() as f64 * STEP >= SHORTEST_LANE).map(|run| lines[run[0]].pattern)
            };
            let edge = |side: usize| {
                let along = seen(side);
                along.iter().filter(|line| lines[**line].is_edge()).count() * 2 > along.len()
            };
            let most = |rows: usize| rows * 2 > edges.len();
            let car_leftmost = || most(leftmost[first..first + edges.len()].iter().filter(|row| **row).count());
            let place = (asides[half] / width).round() as i32;
            let (left, right) = (pattern(0), pattern(1));
            let missing =
                |[l, r]: &&[Edge; 2]| left.is_some() && l.line.is_none() || right.is_some() && r.line.is_none();
            Lane {
                shoulder: place > 0 && edge(0) || place < 0 && edge(1) && car_leftmost(),
                points: self.places(first, &middle, ground),
                length: middle.len() as f64 * STEP,
                hidden: edges.iter().filter(missing).count() as f64 * STEP,
                width,
                left,
                right,
                place,
                time: self.path[first + half].2,
            }
        };
        joined.into_iter().map(lane).collect()
    }
}

/// A wide ramp or a missed motorway dash can leave just as much room. Require
/// repeated short dashes on at least one side and a sustained gap across the car.
fn unpainted_middles(rows: &[Vec<(f64, usize)>], lines: &[Line]) -> Vec<Option<f64>> {
    let middle = |row: &Vec<(f64, usize)>| {
        let i = row.partition_point(|e| e.0 < 0.0);
        let (left, l) = *row.get(i.checked_sub(1)?)?;
        let (right, r) = *row.get(i)?;
        // Glare can break ordinary lane dashes into short pieces. Check both
        // lines for the longer gaps that remain after filling in wear.
        if !TWO_LANES.contains(&(right - left)) || lines[l].can_cross() || lines[r].can_cross() {
            return None;
        }
        (lines[l].short_dashes || lines[r].short_dashes).then_some((left + right) / 2.0)
    };
    let mut middles: Vec<_> = rows.iter().map(middle).collect();
    for stretch in middles.chunk_by_mut(|a, b| a.is_some() == b.is_some()) {
        if (stretch.len() as f64) * STEP < SHORTEST_LANE {
            stretch.fill(None);
        }
    }
    middles
}

/// A line in the middle of a lane is an old one, or was painted for road works.
fn without_middles(edges: &mut Vec<Edge>) {
    let mut i = 1;
    while i + 1 < edges.len() {
        let (left, right) = (edges[i].aside - edges[i - 1].aside, edges[i + 1].aside - edges[i].aside);
        if left < HALF_LANE && right < HALF_LANE && ONE_LANE.contains(&(left + right)) {
            edges.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Which solid lines are in the middle of a road without lines at its edges, as small ones are. Takes
/// metres to the right and line, in each row.
fn centres(rows: &[Vec<(f64, usize)>], lines: &[Line]) -> Vec<bool> {
    // Rows with the line beside the car, and those with a clear one to the right as well.
    let mut counts = vec![(0, 0); lines.len()];
    for row in rows {
        let right = row.iter().any(|&(aside, i)| aside > 0.0 && (lines[i].is_edge() || lines[i].is_between_lanes()));
        for &(_, i) in row.iter().filter(|(aside, _)| (BESIDE_CAR.0..=BESIDE_CAR.1).contains(&-aside)) {
            counts[i].0 += 1;
            counts[i].1 += usize::from(right);
        }
    }
    let alone = |(rows, right): (usize, usize)| rows as f64 * STEP >= EDGE && (right as f64) < ALONE * rows as f64;
    lines.iter().zip(counts).map(|(line, count)| line.is_edge() && alone(count)).collect()
}

/// Lanes may have a line on one side only: the one the car is in, and one beyond the outermost
/// dashes, as those are there to be crossed, or beyond the middle of the road. Returns if the car is in the leftmost lane of several.
fn add_unpainted(edges: &mut Vec<Edge>, lines: &[Line], centres: &[bool]) -> bool {
    let car = |side: f64| {
        let beside = edges.iter().filter(|e| (BESIDE_CAR.0..=BESIDE_CAR.1).contains(&(e.aside * side)));
        beside.min_by(|a, b| a.aside.abs().total_cmp(&b.aside.abs())).copied()
    };
    let (left, right) = (car(-1.0), car(1.0));
    let crossed = |edge: Edge| edge.line.is_some_and(|line| lines[line].can_cross());
    let between_lanes = |edge: Edge| edge.line.is_some_and(|line| lines[line].is_between_lanes());
    let centre = |edge: Edge| edge.line.is_some_and(|line| centres[line]);
    let at_edge = left.and_then(|e| e.line).is_some_and(|line| lines[line].is_edge());
    let width = left.zip(right).map(|(l, r)| r.aside - l.aside).filter(|w| (LANE.0..=LANE.1).contains(w));
    let width = width.unwrap_or(USUAL);

    let mut more = Vec::new();
    let free = |from: f64, to: f64| !edges.iter().any(|e| e.aside > from && e.aside < to);
    match (left.map(|e| e.aside), right.map(|e| e.aside)) {
        (Some(left), None) if free(left, left + LANE.1) => more.push(left + USUAL),
        (None, Some(right)) if free(right - LANE.1, right) => more.push(right - USUAL),
        _ => {}
    }
    if let (Some(first), Some(left)) = (edges.first(), left)
        && first.aside == left.aside
        && (crossed(left) || centre(left))
    {
        more.push(first.aside - width);
    }
    if let (Some(&last), Some(right)) = (edges.last(), right)
        && at_edge
        && last.aside >= right.aside
        && between_lanes(last)
    {
        more.push(last.aside + width);
    }
    edges.extend(more.into_iter().filter(|aside| aside.abs() < HALF).map(|aside| Edge { aside, line: None }));
    edges.sort_by(|a, b| a.aside.total_cmp(&b.aside));
    at_edge && right.is_some_and(between_lanes)
}

/// Where a line is solid, and where it has gaps: from and to. What nobody saw goes with what was
/// before it.
fn parts(state: &[Option<bool>]) -> Vec<(usize, usize)> {
    let mut parts: Vec<(usize, usize, bool)> = Vec::new();
    let mut start = 0;
    while start < state.len() {
        // As far as nobody saw a gap.
        let run = state[start..].iter().take_while(|s| **s != Some(false)).count();
        let paint = state[start..start + run].iter().filter(|s| **s == Some(true)).count();
        let solid = paint as f64 * STEP >= NO_DASH;
        let gap = state[start + run..].iter().take_while(|s| **s == Some(false)).count();
        // A gap belongs to the dashes. A short one in a solid line is a junction or wear.
        let end = start + run + if solid { 0 } else { gap };
        match parts.last_mut().filter(|last| last.2 == solid) {
            Some(last) => last.1 = end,
            None => parts.push((start, end, solid)),
        }
        start = end.max(start + 1);
    }
    // Short pieces between two of the other kind are no change of pattern.
    let mut joined: Vec<(usize, usize, bool)> = Vec::new();
    for part in parts {
        let short = ((part.1 - part.0) as f64) * STEP < CLEAR.shortest;
        match joined.last_mut() {
            Some(last) if short || last.2 == part.2 => last.1 = part.1,
            _ => joined.push(part),
        }
    }
    joined.into_iter().map(|(from, to, _)| (from, to)).collect()
}

/// Closes holes from wear, and takes away specks as short as that.
fn fill(state: &mut [Option<bool>]) {
    let short = (WORN / STEP) as usize;
    for what in [Some(false), Some(true)] {
        let mut start = 0;
        while start < state.len() {
            let end = start + state[start..].iter().take_while(|s| **s == state[start]).count();
            let inside = start > 0 && end < state.len();
            if state[start] == what
                && end - start <= short
                && inside
                && state[start - 1] == state[end]
                && state[end].is_some()
            {
                let other = state[end];
                state[start..end].fill(other);
            }
            start = end;
        }
    }
}

/// Median length of dashes and gaps that can be seen from end to end.
fn rhythm(state: &[Option<bool>], least: usize) -> Option<(f64, f64)> {
    let runs: Vec<_> = state.chunk_by(|a, b| a == b).map(|run| (run[0], run.len() as f64 * STEP)).collect();
    let median = |what: bool| {
        let whole = runs.windows(3).filter(|w| w[1].0 == Some(what) && w[0].0 == Some(!what) && w[2].0 == Some(!what));
        let mut lengths: Vec<_> = whole.map(|w| w[1].1).collect();
        if lengths.len() < least {
            return None;
        }
        lengths.sort_by(f64::total_cmp);
        lengths.get(lengths.len() / 2).copied()
    };
    Some((median(true)?, median(false)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;

    /// Lines and lanes found on a bend of 200 m radius. `painted` tells by metres along and to the right.
    fn drive(painted: impl Fn(f64, f64) -> bool) -> (Vec<Line>, Vec<Lane>) {
        const RADIUS: f64 = 200.0;
        let ground = LocalFrame::new(46.0, 9.0);
        let poses: Vec<_> = (0..12)
            .map(|i| {
                let angle = f64::from(i) * 20.0 / RADIUS;
                let place = [RADIUS * (1.0 - angle.cos()), RADIUS * angle.sin()];
                let (latitude, longitude) = ground.to_global(place);
                let heading_deg = angle.to_degrees();
                Pose {
                    time: f64::from(i),
                    unix: None,
                    latitude,
                    longitude,
                    heading_deg,
                    telemetry: Telemetry::default(),
                }
            })
            .collect();
        let mut lanes = Lanes::new(ground, &poses);
        for pose in &poses {
            let view = View { pixels: vec![[90; 3]; ROWS * COLUMNS], seen: vec![true; ROWS * COLUMNS] };
            let camera = ground.to_local(pose.latitude, pose.longitude);
            let heading = pose.heading_deg.to_radians();
            let columns = COLUMNS / COARSE;
            let paint: Vec<_> = (0..ROWS / COARSE * columns)
                .map(|cell| {
                    let (row, column) = (cell / columns * COARSE + 1, cell % columns * COARSE + 1);
                    let [right, forward] = crate::ground::place(row as f64, column as f64);
                    let east = camera[0] + right * heading.cos() + forward * heading.sin();
                    let north = camera[1] - right * heading.sin() + forward * heading.cos();
                    let (dx, angle) = (RADIUS - east, north.atan2(RADIUS - east));
                    let aside = RADIUS - dx.hypot(north);
                    if painted(angle * RADIUS, aside) { Paint::Line } else { Paint::Nothing }
                })
                .collect();
            lanes.add(&view, &paint, camera, heading, crate::video::millis(pose.time));
        }
        lanes.find()
    }

    #[test]
    fn follows_lines_around_a_bend() {
        let (mut lines, mut lanes) = drive(|along, aside| {
            let dash = along.rem_euclid(7.5) < 3.0;
            let dirt = (along - 60.0).abs() < 1.0 && (aside + 1.0).abs() < 0.1;
            (aside - 2.0).abs() < 0.08 || (aside + 2.0).abs() < 0.08 && dash || dirt
        });
        lines.sort_by(|a, b| b.score.total_cmp(&a.score));
        assert_eq!(lines.len(), 2, "{:?}", lines.iter().map(|l| (l.length, l.score)).collect::<Vec<_>>());
        assert!(lines[0].pattern == Pattern::Solid && lines[0].length > 200.0 && !lines[0].double);
        let Pattern::Dashed(Some((dash, gap))) = lines[1].pattern else { panic!("{:?}", lines[1].pattern) };
        assert!((dash - 3.0).abs() <= 0.5 && (gap - 4.5).abs() <= 0.5, "{dash} {gap}");
        // The car drives between them, and beyond the dashes there is another lane.
        lanes.sort_by_key(|lane| -lane.place);
        assert_eq!(lanes.len(), 2);
        assert!(lanes[1].place == -1 && lanes[1].left.is_none());
        assert!((lanes[0].width - 4.0).abs() < 0.1 && lanes[0].place == 0 && lanes[0].length > 190.0);
        assert!(lanes[0].right == Some(Pattern::Solid) && lanes[0].left != Some(Pattern::Solid));
        // On the circle it was painted on, and not made of hundreds of points.
        let ground = LocalFrame::new(46.0, 9.0);
        for &(latitude, longitude) in &lines[0].points {
            let [east, north] = ground.to_local(latitude, longitude);
            assert!(((200.0 - east).hypot(north) - 198.0).abs() < 0.12);
        }
        assert!(lines[0].points.len() < 40);
    }

    #[test]
    fn finds_a_faint_line_in_a_row_of_specks() {
        // A bit of paint every 15 m, and none in between.
        let (lines, _) = drive(|along, right| (right - 1.8).abs() < 0.1 && along.rem_euclid(15.0) < 1.5);
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!(line.length > 60.0 && line.course.iter().all(|aside| (aside - 1.8).abs() < 0.2));
    }

    #[test]
    fn splits_where_the_pattern_changes() {
        // Solid up to 100 m, then dashes. Seen a second time half a metre beside it.
        let on = |along: f64| along < 100.0 || along.rem_euclid(7.5) < 3.0;
        let (mut lines, _) = drive(|along, aside| {
            let twin = (aside - 2.45).abs() < 0.06 && (40.0..60.0).contains(&along);
            (aside - 2.0).abs() < 0.08 && on(along) || twin
        });
        lines.sort_by(|a, b| a.time.total_cmp(&b.time));
        let patterns: Vec<_> = lines.iter().map(|l| (l.pattern == Pattern::Solid, l.length.round())).collect();
        assert_eq!(lines.len(), 2, "{patterns:?}");
        assert!(patterns[0].0 && !patterns[1].0, "{patterns:?}");
        assert!((patterns[0].1 - 93.0).abs() < 6.0, "{patterns:?}");
    }

    #[test]
    fn straightens_a_view() {
        let lean = Tilt { turn: -0.01, pitch: 0.003 };
        let columns = COLUMNS / COARSE;
        let paint: Vec<_> = (0..ROWS / COARSE * columns)
            .map(|cell| {
                let (row, column) = (cell / columns * COARSE + 1, cell % columns * COARSE + 1);
                let [right, _] = lean.real(crate::ground::place(row as f64, column as f64));
                let line = [-9.4, -5.6, -1.9, 1.9].iter().any(|line| (right - line).abs() < 0.08);
                if line { Paint::Line } else { Paint::Nothing }
            })
            .collect();
        let found = tilt(&paint, |[right, _]| Some((right, 0.0)));
        assert!((found.turn - lean.turn).abs() < 0.003 && (found.pitch - lean.pitch).abs() < 0.0008, "{found:?}");
        // Paint outside ±HALF in a tight bend must not pile up in the edge bin and pull pitch away.
        let bend = tilt(&paint, |[right, forward]| {
            let turned = (forward / 35.0).min(0.8);
            let shifted = right - forward * forward / 70.0;
            Some((shifted, turned))
        });
        assert!(bend.pitch > 0.0, "expected positive pitch in bend, got {bend:?}");
    }

    #[test]
    fn cycle_lanes_leave_the_middle_unpainted() {
        // At 5.2 m the usual 3.25 m guess leaves too little room for a second lane.
        for (width, gap) in [(6.0, 1.0), (5.2, 0.75)] {
            let (_, mut lanes) = drive(|along, aside| {
                let edge = (aside + width - 1.5).abs() < 0.08 || (aside - 1.5).abs() < 0.08;
                edge && along.rem_euclid(1.0 + gap) < 1.0
            });
            lanes.sort_by_key(|lane| lane.place);
            assert_eq!(lanes.len(), 2);
            let [left, right] = [&lanes[0], &lanes[1]];
            assert_eq!((left.place, right.place), (-1, 0));
            assert!(left.right.is_none() && right.left.is_none());
            assert!(left.left.is_some() && right.right.is_some());
            assert!(lanes.iter().all(|l| !l.shoulder && (l.width - width / 2.0).abs() < 0.1 && l.length > 190.0));
        }
    }

    #[test]
    fn a_wide_ramp_or_a_missing_motorway_line_is_not_a_cycle_lane() {
        for width in [4.0, 5.2] {
            let (_, lanes) = drive(|_, aside| (aside - 1.8).abs() < 0.08 || (aside + width - 1.8).abs() < 0.08);
            assert_eq!(lanes.len(), 1);
        }
        let (_, lanes) = drive(|along, aside| {
            (aside - 1.9).abs() < 0.08 || (aside + 5.6).abs() < 0.08 && along.rem_euclid(12.0) < 4.5
        });
        assert_eq!(lanes.len(), 2);
        let own = lanes.iter().find(|l| l.place == 0).unwrap();
        assert!((own.width - USUAL).abs() < 0.1);
    }

    #[test]
    fn short_pieces_opposite_lane_dashes_do_not_split_a_ramp() {
        let (_, lanes) = drive(|along, aside| {
            (aside + 3.4).abs() < 0.08 && along.rem_euclid(2.0) < 1.0
                || (aside - 1.8).abs() < 0.08 && along.rem_euclid(7.5) < 3.0
        });
        assert_eq!(lanes.len(), 1);
        assert_eq!(lanes[0].place, 0);
    }

    #[test]
    fn counts_lanes_from_the_car() {
        // On the right of three lanes, with a hard shoulder. A solid line turns into dashes.
        let (_, mut lanes) = drive(|along, aside| {
            let on = |k: i32| (aside - 1.9 - 3.75 * f64::from(k)).abs() < 0.08;
            let dash = along.rem_euclid(12.0) < 4.5;
            on(0) && (along < 100.0 || dash) || on(-3) || (on(-1) || on(-2)) && dash
        });
        lanes.sort_by_key(|lane| lane.place);
        let places: Vec<_> = lanes.iter().map(|lane| lane.place).collect();
        assert_eq!(places, [-2, -1, 0]);
        assert!(lanes.iter().all(|lane| (lane.width - 3.75).abs() < 0.1 && lane.length > 150.0));
    }

    #[test]
    fn lanes_may_end_at_a_kerb() {
        // Only the middle of the road is painted.
        let (_, mut lanes) = drive(|along, aside| (aside + 1.6).abs() < 0.08 && along.rem_euclid(9.0) < 4.0);
        lanes.sort_by_key(|lane| lane.place);
        let sides: Vec<_> = lanes.iter().map(|lane| (lane.place, lane.left.is_some(), lane.right.is_some())).collect();
        assert_eq!(sides, [(-1, false, true), (0, true, false)]);
    }

    #[test]
    fn a_lone_solid_line_is_the_middle_of_the_road() {
        let places = |right: &dyn Fn(f64, f64) -> bool| {
            let (_, lanes) = drive(|along, aside| (aside + 1.6).abs() < 0.08 || right(along, aside));
            let mut places: Vec<_> = lanes.iter().filter(|lane| !lane.shoulder).map(|lane| lane.place).collect();
            places.sort_unstable();
            places
        };
        assert_eq!(places(&|_, _| false), [-1, 0]);
        // A bit of a kerb to the right makes no difference.
        assert_eq!(places(&|along, aside| (aside - 1.9).abs() < 0.08 && (60.0..75.0).contains(&along)), [-1, 0]);
        // Lanes of a motorway, or a ramp.
        assert_eq!(places(&|along, aside| (aside - 1.9).abs() < 0.08 && along.rem_euclid(12.0) < 4.0), [0, 1]);
        assert_eq!(places(&|_, aside| (aside - 1.9).abs() < 0.08), [0]);
    }

    #[test]
    fn a_guard_rail_is_no_lane() {
        // In the left of two lanes, with something like a line beyond both edges of the road.
        let (_, mut lanes) = drive(|along, aside| {
            let on = |at: f64| (aside - at).abs() < 0.08;
            on(-1.8) || on(5.4) || on(1.8) && along.rem_euclid(12.0) < 4.0 || on(-5.0) || on(8.6)
        });
        lanes.sort_by_key(|lane| lane.place);
        let found: Vec<_> = lanes.iter().map(|lane| (lane.place, lane.shoulder)).collect();
        assert_eq!(found, [(-1, true), (0, false), (1, false), (2, true)]);
    }

    #[test]
    fn an_old_line_does_not_split_a_lane() {
        let (_, lanes) = drive(|along, aside| {
            (aside.abs() - 1.9).abs() < 0.08 || (aside - 0.3).abs() < 0.08 && along.rem_euclid(9.0) < 4.0
        });
        assert_eq!(lanes.len(), 1);
        assert!((lanes[0].width - 3.8).abs() < 0.1);
    }

    #[test]
    fn a_hidden_lane_goes_on() {
        // A lorry covers its left line for 60 m.
        let (_, lanes) = drive(|along, aside| {
            (aside - 1.8).abs() < 0.08 || (aside + 1.8).abs() < 0.08 && !(80.0..140.0).contains(&along)
        });
        assert_eq!(lanes.len(), 1);
        assert!(lanes[0].length > 190.0 && (lanes[0].hidden - 60.0).abs() < 10.0, "{}", lanes[0].hidden);
    }

    #[test]
    fn paint_without_direction_is_no_line() {
        // Blotches at random.
        let mut rng = fastrand::Rng::with_seed(1);
        let blots: Vec<_> = (0..60).map(|_| (rng.f64() * 220.0, rng.f64() * 12.0 - 6.0)).collect();
        let (lines, _) =
            drive(|along, aside| blots.iter().any(|b| (b.0 - along).abs() < 0.4 && (b.1 - aside).abs() < 0.1));
        assert!(lines.is_empty(), "{}", lines.len());
    }
}
