//! The road in front of the car seen from above, on a grid in metres. Takes the road to be flat.

use image::RgbImage;

use crate::camera;

/// Rows along the road, the first is the farthest, and columns from left to right.
/// Wide enough for the far lanes of a motorway, and long enough to join up from frame to frame.
pub const ROWS: usize = 352;
pub const COLUMNS: usize = 512;
/// Metres per row and column.
pub const ROW: f64 = 0.10;
pub const COLUMN: f64 = 0.05;
/// Nearest edge of the grid. The bonnet hides what is closer.
pub const NEAR: f64 = 5.2;

pub struct View {
    /// RGB, 0..=255. Rows by columns.
    pub pixels: Vec<[u8; 3]>,
    /// Whether the camera sees this place at all.
    pub seen: Vec<bool>,
}

/// Metres to the right and ahead of the camera, of a place on the grid.
pub fn place(row: f64, column: f64) -> [f64; 2] {
    [(column - COLUMNS as f64 / 2.0) * COLUMN, NEAR + (ROWS as f64 - row) * ROW]
}

/// How the car leaned when a view was taken. The view takes the road to be level with it, and a
/// tenth of a degree moves lines at the side by a tenth of a metre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tilt {
    /// To the side, metres per metre ahead.
    pub turn: f64,
    /// Things look farther away by this share per metre ahead.
    pub pitch: f64,
}

impl Tilt {
    /// Where the view shows a place of the road, both right and ahead of the camera.
    pub fn shown(self, [right, forward]: [f64; 2]) -> [f64; 2] {
        let far = 1.0 + self.pitch * forward;
        [right * far + self.turn * forward, forward * far]
    }

    /// The reverse.
    pub fn real(self, [right, forward]: [f64; 2]) -> [f64; 2] {
        let z = 2.0 * forward / (1.0 + (1.0 + 4.0 * self.pitch * forward).max(0.0).sqrt());
        [(right - self.turn * z) / (1.0 + self.pitch * z), z]
    }
}

impl View {
    pub fn new(image: &RgbImage) -> Self {
        // Near the car a cell covers many pixels, so average some.
        const ACROSS: usize = 4;
        const ALONG: usize = 2;
        let (width, height) = (f64::from(image.width()), f64::from(image.height()));
        let mut view = Self { pixels: Vec::with_capacity(ROWS * COLUMNS), seen: Vec::with_capacity(ROWS * COLUMNS) };
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let mut sum = [0.0; 3];
                let mut seen = true;
                for i in 0..ACROSS * ALONG {
                    let across = (i % ACROSS) as f64 + 0.5;
                    let along = (i / ACROSS) as f64 + 0.5;
                    let [right, forward] =
                        place(row as f64 + along / ALONG as f64, column as f64 + across / ACROSS as f64);
                    let [x, y] = camera::on_road(right, forward).map(|v| v - 0.5);
                    if x < 0.0 || y < 0.0 || x >= width - 1.0 || y >= height - 1.0 {
                        seen = false;
                        break;
                    }
                    let (fx, fy) = (x.fract(), y.fract());
                    for (dx, dy, weight) in [
                        (0, 0, (1.0 - fx) * (1.0 - fy)),
                        (1, 0, fx * (1.0 - fy)),
                        (0, 1, (1.0 - fx) * fy),
                        (1, 1, fx * fy),
                    ] {
                        let pixel = image.get_pixel(x as u32 + dx, y as u32 + dy).0;
                        for (s, v) in sum.iter_mut().zip(pixel) {
                            *s += weight * f64::from(v);
                        }
                    }
                }
                view.seen.push(seen);
                let mean = |s: f64| (s / (ACROSS * ALONG) as f64).round() as u8;
                view.pixels.push(if seen { sum.map(mean) } else { [0; 3] });
            }
        }
        view
    }

    /// Places that are brighter than the road to both sides, as paint is. Also catches kerbs and
    /// the like, so it only tells where there may be paint.
    pub fn bright(&self) -> Vec<bool> {
        let light = |at: usize| self.pixels[at].iter().map(|&v| f32::from(v)).sum::<f32>() / 3.0;
        let mut bright = vec![false; ROWS * COLUMNS];
        // Half a metre to either side for lines and stripes, two metres along for bars across.
        for (step, limit, reach) in [(1, COLUMNS, [5, 13]), (COLUMNS, ROWS, [6, 20])] {
            for at in 0..ROWS * COLUMNS {
                let position = at / step % limit;
                for reach in reach {
                    if position < reach || position + reach >= limit {
                        continue;
                    }
                    let (a, b) = (at - reach * step, at + reach * step);
                    if self.seen[at] && self.seen[a] && self.seen[b] {
                        let beside = light(a).max(light(b));
                        bright[at] |= light(at) > beside * 1.08 + 5.0;
                    }
                }
            }
        }
        bright
    }

    /// Against a low sun paint is just 3 to 10 % brighter than the road, mostly not `bright`. Returns
    /// places like that, if the whole view is washed out: elsewhere paint is clear, and what is
    /// faint are cracks and seams. Averages a metre along the road, as its grain stands out as much.
    pub fn faint(&self) -> Vec<bool> {
        if !self.is_washed_out() {
            return vec![false; ROWS * COLUMNS];
        }
        const ALONG: usize = 5;
        const BESIDE: usize = 7;
        const LEAST: f32 = 1.03;
        let light = |at: usize| self.pixels[at].iter().map(|&v| f32::from(v)).sum::<f32>() / 3.0;
        // Sums down each column, of the light and of the places seen.
        let mut sums = vec![(0.0f32, 0usize); (ROWS + 1) * COLUMNS];
        for at in 0..ROWS * COLUMNS {
            let (light, seen) = if self.seen[at] { (light(at), 1) } else { (0.0, 0) };
            sums[at + COLUMNS] = (sums[at].0 + light, sums[at].1 + seen);
        }
        let mean = |row: usize, column: usize| {
            let (top, bottom) = (row.saturating_sub(ALONG), (row + ALONG + 1).min(ROWS));
            let (a, b) = (sums[top * COLUMNS + column], sums[bottom * COLUMNS + column]);
            (b.1 - a.1 == bottom - top).then(|| (b.0 - a.0) / (bottom - top) as f32)
        };
        let stands_out = |at: usize| {
            let (row, column) = (at / COLUMNS, at % COLUMNS);
            if column < BESIDE || column + BESIDE >= COLUMNS {
                return false;
            }
            let [here, left, right] = [column, column - BESIDE, column + BESIDE].map(|c| mean(row, c));
            here.zip(left).zip(right).is_some_and(|((here, left), right)| here > left.max(right) * LEAST)
        };
        (0..ROWS * COLUMNS).map(stands_out).collect()
    }

    /// Whether even the clearest hundredth of the road nearby hardly stands out from what is beside it.
    fn is_washed_out(&self) -> bool {
        const BESIDE: usize = 7;
        /// Half the width of the road to look at, in columns, and its far end.
        const HALF: usize = 150;
        const FIRST: usize = 120;
        const CLEAR: f32 = 0.2;
        let light = |at: usize| self.pixels[at].iter().map(|&v| f32::from(v)).sum::<f32>() / 3.0;
        let mut contrast = Vec::new();
        for row in FIRST..ROWS {
            for at in (COLUMNS / 2 - HALF..COLUMNS / 2 + HALF).map(|column| row * COLUMNS + column) {
                let (left, right) = (at - BESIDE, at + BESIDE);
                if self.seen[left] && self.seen[at] && self.seen[right] {
                    let beside = light(left).max(light(right)).max(1.0);
                    contrast.push(light(at) / beside - 1.0);
                }
            }
        }
        let clearest = contrast.len() * 99 / 100;
        clearest < contrast.len() && *contrast.select_nth_unstable_by(clearest, f32::total_cmp).1 < CLEAR
    }
}

/// The `bright` places that belong to things standing on or beside the road. Seen from above
/// they are smeared away from the camera, whatever way the road goes.
pub fn upright(bright: &[bool]) -> Vec<bool> {
    /// At least this long, metres, and this many times longer than wide.
    const LONG: f64 = 1.2;
    const THIN: f64 = 4.0;
    /// Points away from the camera within this angle, and isn't along the road, radians.
    const AWAY: f64 = 0.09;
    const ALONG: f64 = 0.17;
    let mut upright = vec![false; bright.len()];
    let mut done = vec![false; bright.len()];
    for start in 0..bright.len() {
        if done[start] || !bright[start] {
            continue;
        }
        done[start] = true;
        let mut patch = vec![start];
        let mut next = 0;
        while next < patch.len() {
            let (row, column) = (patch[next] / COLUMNS, patch[next] % COLUMNS);
            for r in row.saturating_sub(1)..(row + 2).min(ROWS) {
                for c in column.saturating_sub(1)..(column + 2).min(COLUMNS) {
                    let near = r * COLUMNS + c;
                    if bright[near] && !done[near] {
                        done[near] = true;
                        patch.push(near);
                    }
                }
            }
            next += 1;
        }
        // Main direction of the patch, from the spread of its places.
        let places: Vec<_> =
            patch.iter().map(|at| place((at / COLUMNS) as f64 + 0.5, (at % COLUMNS) as f64 + 0.5)).collect();
        let count = places.len() as f64;
        let [x, z] = [0, 1].map(|k| places.iter().map(|p| p[k]).sum::<f64>() / count);
        let (mut xx, mut xz, mut zz) = (0.0, 0.0, 0.0);
        for p in &places {
            let (dx, dz) = (p[0] - x, p[1] - z);
            (xx, xz, zz) = (xx + dx * dx / count, xz + dx * dz / count, zz + dz * dz / count);
        }
        let (mean, spread) = ((xx + zz) / 2.0, ((xx - zz) / 2.0).hypot(xz));
        // A bar of length l has a variance of l²/12.
        let (long, wide) = ((12.0 * (mean + spread)).sqrt(), (12.0 * (mean - spread).max(0.0)).sqrt());
        // From straight ahead to the right.
        let direction = 0.5 * (2.0 * xz).atan2(zz - xx);
        let away = (direction - (x / z).atan()).abs();
        if long >= LONG && long >= THIN * wide && away < AWAY && direction.abs() > ALONG {
            for at in patch {
                upright[at] = true;
            }
        }
    }
    upright
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilt_goes_both_ways() {
        let tilt = Tilt { turn: 0.02, pitch: 0.004 };
        for place in [[0.0, 6.0], [-9.0, 38.0], [5.0, 20.0]] {
            let [right, forward] = tilt.real(tilt.shown(place));
            assert!((right - place[0]).hypot(forward - place[1]) < 1e-9, "{right} {forward}");
        }
    }

    #[test]
    fn tells_poles_from_lines() {
        let set = |shape: &dyn Fn(f64, f64) -> bool| -> Vec<bool> {
            let at = |i: usize| place((i / COLUMNS) as f64 + 0.5, (i % COLUMNS) as f64 + 0.5);
            (0..ROWS * COLUMNS).map(|i| shape(at(i)[0], at(i)[1])).collect()
        };
        // A pole stands 4 m to the right, 12 m ahead, and hides what is behind it.
        let pole = set(&|x, z| (x - z / 3.0).abs() < 0.1 && (12.0..18.0).contains(&z));
        assert_eq!(upright(&pole), pole);
        let line = set(&|x, _| (x - 2.0).abs() < 0.1);
        assert!(!upright(&line).contains(&true));
    }

    #[test]
    fn a_line_on_the_road_is_straight_from_above() {
        // White where a pixel looks at a strip 1.0 to 1.2 m right of the camera.
        let mut image = RgbImage::from_pixel(camera::SIZE.0, camera::SIZE.1, image::Rgb([80; 3]));
        for step in 0..40_000 {
            let forward = 5.0 + f64::from(step) * 0.001;
            for across in 0..60 {
                let [x, y] = camera::on_road(1.0 + f64::from(across) * 0.2 / 60.0, forward);
                if x < f64::from(image.width()) && y < f64::from(image.height()) {
                    image.put_pixel(x as u32, y as u32, image::Rgb([220; 3]));
                }
            }
        }
        let view = View::new(&image);
        let bright = view.bright();
        for row in [10, 90, 180] {
            let columns: Vec<_> = (0..COLUMNS).filter(|c| view.pixels[row * COLUMNS + c][0] > 150).collect();
            let middle = columns.iter().sum::<usize>() as f64 / columns.len() as f64 + 0.5;
            let [right, _] = place(row as f64, middle);
            assert!((right - 1.1).abs() < 0.04, "{right} m in row {row}");
            assert!(bright[row * COLUMNS + middle as usize]);
        }
        assert!(!view.seen[ROWS * COLUMNS - 1], "too far to the side");
    }
}
