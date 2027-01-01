//! Look for two motorway dashes a period apart in the original image.
//! Far to the side, paint can be just a pixel thick but tens of pixels long.

use std::path::Path;

use anyhow::Result;
use image::RgbImage;

use super::{FAST, Stripe, room_beyond};
use crate::camera::{self, CENTRE, FOCAL, HEIGHT};
use crate::track::Pose;
use crate::video;

/// Sample every half metre from 7 to 55 m ahead.
const NEAR: f64 = 7.0;
const STEP: f64 = 0.5;
const BINS: usize = 96;
/// Compare 3 m of each dash with 5 m of the gap. Look for a 12 m period.
const DASH: usize = 6;
const PERIOD: usize = 24;
/// Least difference in brightness, out of 255, after subtracting the gap.
const CONTRAST: f32 = 3.0;
/// Allow for tilt and bends when comparing distances across the road, metres.
const TOLERANCE: f64 = 0.55;

#[derive(Default, Clone, Copy)]
struct Side {
    /// Metres from the car to the nearest divider and the next one, if seen.
    near: Option<f64>,
    far: Option<f64>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Sight([Side; 2]);

pub(super) fn read(video: &Path, poses: &[Pose]) -> Result<Vec<Sight>> {
    let mut sights = vec![Sight::default(); poses.len()];
    if !poses.iter().any(|p| p.telemetry.speed_mps >= FAST) {
        return Ok(sights);
    }
    let index = |time: f64| poses.binary_search_by(|p| p.time.total_cmp(&time));
    video::read_frames(
        video,
        |time| index(time).is_ok_and(|i| poses[i].telemetry.speed_mps >= FAST),
        |time, image| {
            camera::check_size(image.dimensions())?;
            let i = index(time).expect("only requested frames with a pose");
            sights[i] = find(&image);
            Ok(())
        },
    )?;
    Ok(sights)
}

fn find(image: &RgbImage) -> Sight {
    let side = |direction: f64| {
        // The next two dividers if the car is near the middle of a 3.75 m lane.
        // Search in 5 cm steps. Farther away the road itself often matches as well.
        let search = |start: f64| {
            let mut best = CONTRAST;
            let mut solid = 0.0f32;
            let mut found = None;
            for step in 0..32 {
                let x = direction * (start + f64::from(step) * 0.05);
                let (dashed, continuous) = scores(image, x);
                solid = solid.max(continuous);
                if dashed > best {
                    best = dashed;
                    found = Some(x);
                }
            }
            found.filter(|_| best > solid)
        };
        let near = search(1.10);
        let far = near.and_then(|x| search(4.85).filter(|y| ((x - y).abs() - 3.75).abs() <= TOLERANCE));
        Side { near, far }
    };
    Sight([side(-1.0), side(1.0)])
}

/// On a straight road a stripe at x projects to a ray from the vanishing point.
/// Sum along image columns so each pixel contributes at most once per ray.
fn scores(image: &RgbImage, x: f64) -> (f32, f32) {
    let mut above = [0.0; BINS];
    let mut below = [0.0; BINS];
    let mut samples = [0u16; BINS];
    let slope = HEIGHT / x.abs();
    let far = NEAR + BINS as f64 * STEP;
    let start = (FOCAL * x.abs() / far).floor() as usize;
    let end = ((FOCAL * x.abs() / NEAR).ceil() as usize).min(CENTRE[0].min(image.width() as f64 - CENTRE[0]) as usize);
    for column in start..end {
        let dx = column as f64 + 0.5;
        let z = FOCAL * x.abs() / dx;
        if !(NEAR..far).contains(&z) {
            continue;
        }
        let bin = ((z - NEAR) / STEP) as usize;
        let u = (CENTRE[0] + dx.copysign(x)) as u32;
        let v = (CENTRE[1] + slope * dx - 0.5) as f32;
        // Project the road 22 cm either side into the same column.
        let flank = (slope * dx * 0.22 / x.abs()).clamp(2.0, 24.0) as f32;
        let light = |row: f32| {
            let grey = |y| {
                let [r, g, b] = image.get_pixel(u, y).0;
                f32::from((u16::from(r) + 2 * u16::from(g) + u16::from(b)) / 4)
            };
            grey(row as u32) * (1.0 - row.fract()) + grey(row as u32 + 1) * row.fract()
        };
        let centre = light(v);
        // A few bright pixels on a vehicle shouldn't outweigh metres of road.
        above[bin] += (centre - light(v - flank)).clamp(-15.0, 15.0);
        below[bin] += (centre - light(v + flank)).clamp(-15.0, 15.0);
        samples[bin] += 1;
    }
    // Only test complete patterns. An unsampled stretch isn't a dark gap.
    let mut sums = [0.0; BINS + 1];
    let mut start = 0;
    let mut solid = 0.0f32;
    let mut dashed = 0.0f32;
    for i in 0..BINS {
        if samples[i] == 0 {
            start = i + 1;
            continue;
        }
        let contrast = above[i].min(below[i]).max(0.0) / f32::from(samples[i]);
        sums[i + 1] = sums[i] + contrast;
        let length = i + 1 - start;
        let dash = |back: usize| (sums[i + 1 - back] - sums[i + 1 - back - DASH]) / DASH as f32;
        if length >= 20 {
            // Three adjacent pieces over 10 m also match a long solid edge.
            solid = solid.max(dash(0).min(dash(7)).min(dash(14)));
        }
        if length >= PERIOD + DASH {
            let gap = (sums[i + 1 - 10] - sums[i + 1 - 20]) / 10.0;
            dashed = dashed.max(dash(0).min(dash(PERIOD)) - 1.5 * gap);
        }
    }
    (dashed, solid)
}

impl Sight {
    /// Require the dividers to fit in the same frame. Without confirmation
    /// from a fitted dashed line only infer a second lane.
    pub(super) fn lanes(self, stripes: &[(f64, Stripe)]) -> usize {
        let [left, right] = self.0;
        if let (Some(l), Some(r)) = (left.near, right.near)
            && (r - l - 3.75).abs() > TOLERANCE
        {
            return 0;
        }
        let mut anchored = false;
        let mut lanes = 1;
        for side in self.0 {
            for x in [side.near, side.far].into_iter().flatten() {
                if !room_beyond(x, stripes) {
                    break;
                }
                anchored |= stripes.iter().any(|&(y, kind)| kind == Stripe::Divider && (x - y).abs() <= TOLERANCE);
                lanes += 1;
            }
        }
        if anchored {
            lanes
        } else if lanes > 1 {
            2
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    // Put 15 cm of paint on the flat road. At the second divider even
    // the nearer dashes are only a few pixels thick.
    fn road(lines: &[f64], painted: impl Fn(f64) -> bool) -> RgbImage {
        let (w, h) = camera::SIZE;
        let mut image = RgbImage::from_pixel(w, h, Rgb([150; 3]));
        for row in 520..800 {
            let z = HEIGHT * FOCAL / (f64::from(row) + 0.5 - CENTRE[1]);
            if !painted(z) {
                continue;
            }
            for &x in lines {
                let [from, _] = camera::on_road(x - 0.075, z);
                let [to, _] = camera::on_road(x + 0.075, z);
                for col in from.round() as u32..(to.round() as u32).min(w) {
                    image.put_pixel(col, row, Rgb([159; 3]));
                }
            }
        }
        image
    }

    #[test]
    fn two_faint_dividers_on_either_side() {
        for direction in [-1.0, 1.0] {
            let lines = [direction * 1.85, direction * 5.6];
            let image = road(&lines, |z| z % 12.0 < 4.5);
            let sight = find(&image);
            assert_eq!(sight.lanes(&[]), 2);
            let anchor = (lines[0], Stripe::Divider);
            assert_eq!(sight.lanes(&[anchor]), 3);
            assert_eq!(sight.lanes(&[anchor, (lines[1], Stripe::Solid)]), 2);
            assert_eq!(sight.lanes(&[(lines[0], Stripe::Solid)]), 0);
        }
    }

    #[test]
    fn single_dash_or_solid_edge_is_no_divider() {
        for image in [road(&[1.85, 5.6], |_| true), road(&[1.85], |z| (18.0..22.5).contains(&z))] {
            assert_eq!(find(&image).lanes(&[]), 0);
        }
    }

    #[test]
    fn require_consistent_width_and_a_near_divider() {
        let dashes = |z: f64| z % 12.0 < 4.5;
        let divider = [(-1.85, Stripe::Divider)];
        assert_eq!(find(&road(&[-1.85, 1.9, 5.65], dashes)).lanes(&divider), 4);
        assert_eq!(find(&road(&[-1.85, 1.9, -5.60, 5.65], dashes)).lanes(&divider), 5);
        assert_eq!(find(&road(&[-1.25, 1.25], dashes)).lanes(&divider), 0);
        assert_eq!(find(&road(&[5.6], dashes)).lanes(&divider), 0);
    }
}
