//! Roadside structures from paired image edges or a predicted mask, in the local camera frame.

mod mask;
pub use mask::reconstruct;

use image::{GrayImage, RgbImage};
use serde::Serialize;

use crate::camera::{self, CENTRE, LOWEST, SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Pole,
    Bollard,
    Curb,
    Wall,
    Guardrail,
    Vehicle,
}

#[derive(Debug, Serialize)]
pub struct Structure {
    pub kind: Kind,
    pub striped: bool,
    /// Ground endpoints coincide for upright posts. Axes are right, up, ahead in metres.
    pub base: [[f64; 3]; 2],
    pub height: f64,
    pub width: f64,
    /// First-order sensitivity to 12 pixels of pitch or contact point error.
    pub depth_error: [f64; 2],
}

pub(crate) fn depth_error(z: f64) -> f64 {
    12.0 * z * z / (camera::HEIGHT * camera::FOCAL)
}

fn structure(kind: Kind, base: [[f64; 3]; 2], height: f64, width: f64) -> Structure {
    let depth_error = base.map(|[_, _, z]| depth_error(z));
    Structure { kind, striped: false, base, height, width, depth_error }
}

pub fn detect(image: &RgbImage, painted: impl Fn(i32, i32) -> bool) -> Vec<Structure> {
    let gray = image::imageops::grayscale(image);
    let mut found = posts(&gray);
    found.extend(delineators(image));
    for side in [-1, 1] {
        found.extend(boundaries(&gray, side, &painted));
    }
    found
}

fn light(gray: &GrayImage, x: i32, y: i32) -> i32 {
    i32::from(gray.get_pixel(x as u32, y as u32)[0])
}

/// Longest strong run, paying a small penalty for each gap in an otherwise straight edge.
#[derive(Default, Debug, Clone, Copy)]
struct Run {
    start: i32,
    end: i32,
    score: i32,
}

fn strongest(samples: impl Iterator<Item = (i32, i32)>) -> Run {
    let (mut best, mut current) = (Run::default(), Run::default());
    for (i, evidence) in samples {
        if current.score <= 0 {
            current = Run { start: i, end: i, score: 0 };
        }
        current.score += evidence;
        if current.score > best.score {
            current.end = i;
            best = current;
        }
    }
    best
}

fn posts(gray: &GrayImage) -> Vec<Structure> {
    let mut candidates = Vec::new();
    // Thin shafts have opposite edges at a nearly constant separation. Allow camera roll.
    for tilt in -5..=5 {
        for radius in [2, 3, 5, 8, 12, 17] {
            for x in (radius + 28..SIZE.0 as i32 - radius - 28).step_by(2) {
                let center = |y: i32| x + (y - 500) * tilt / 100;
                let samples = (80..LOWEST as i32).step_by(4).map(|y| {
                    let cx = center(y);
                    let sample = |dx| light(gray, cx + dx, y);
                    let edge = |side| {
                        let inside = sample(side * (radius - 1));
                        let outside = sample(side * (radius + 2));
                        (outside - inside).signum() * ((outside - inside).abs().min((outside - sample(0)).abs()))
                    };
                    let (l, r) = (edge(-1), edge(1));
                    let strength = if l * r < 0 { 0 } else { l.abs().min(r.abs()) };
                    (y, strength.min(36) - 14)
                });
                let run = strongest(samples);
                let length = run.end - run.start;
                if length < 72.max(radius * 8) || run.score < 270 || run.score * 4 < 7 * length {
                    continue;
                }
                let Some(base) = camera::contact([center(run.end) as f64, run.end as f64]) else { continue };
                let height = camera::height(run.start as f64, base[2]);
                let width = camera::length((2 * radius) as f64, base[2]);
                if !(0.035..0.42).contains(&width) || !(0.5..15.0).contains(&height) {
                    continue;
                }
                let kind = if height < 1.4 { Kind::Bollard } else { Kind::Pole };
                candidates.push((run.score, x, structure(kind, [base; 2], height, width)));
            }
        }
    }
    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    let mut used = Vec::new();
    candidates
        .into_iter()
        .filter_map(|(_, x, post)| {
            if used.iter().any(|&u: &i32| (x - u).abs() < 22) {
                return None;
            }
            used.push(x);
            Some(post)
        })
        .take(16)
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    slope: f64,
    y0: f64,
    run: Run,
}
impl Edge {
    fn y(self, d: i32) -> f64 {
        self.y0 + self.slope * d as f64
    }
}

/// Trace edges from the interior of the picture out to each side. Search in the camera
/// image so that the top of a wall can be above the horizon.
fn edges(gray: &GrayImage, side: i32) -> Vec<Edge> {
    let mut lines = Vec::new();
    for slope in -36..=52 {
        let rise = slope as f64 / 64.0;
        for y0 in (335..=625).step_by(2) {
            let samples = (60..630).step_by(4).map(|d| {
                let x = CENTRE[0] as i32 + side * d;
                let y = y0 + (rise * d as f64).round() as i32;
                if !(165..LOWEST as i32 - 4).contains(&y) {
                    return (d, -18);
                }
                let v = |dy| light(gray, x, y + dy);
                let contrast = (v(-2) + v(-3) - v(2) - v(3)).abs() / 2;
                (d, contrast.min(40) - 15 + (v(-1) - v(1)).abs().min(50) / 5)
            });
            let run = strongest(samples);
            if run.end - run.start >= 120 && run.score > 340 {
                lines.push(Edge { slope: rise, y0: y0 as f64, run });
            }
        }
    }
    lines.sort_by_key(|e| std::cmp::Reverse(e.run.score));
    let mut kept: Vec<Edge> = Vec::new();
    for line in lines {
        let mid = (line.run.start + line.run.end) / 2;
        if kept.iter().any(|e| (e.y(mid) - line.y(mid)).abs() < 6.0 && (e.slope - line.slope).abs() < 0.07) {
            continue;
        }
        kept.push(line);
        if kept.len() == 60 {
            break;
        }
    }
    kept
}

fn boundaries(gray: &GrayImage, side: i32, painted: &impl Fn(i32, i32) -> bool) -> Vec<Structure> {
    let lines = edges(gray, side);
    let mut proposals = Vec::new();
    for &bottom in &lines {
        if bottom.slope < 0.08 {
            continue;
        }
        for &top in &lines {
            let start = bottom.run.start.max(top.run.start).max(((520.0 - bottom.y0) / bottom.slope).ceil() as i32);
            let end = bottom.run.end.min(top.run.end);
            if end - start < 175 || end < 330 || bottom.y(start) < 520.0 || bottom.y(end) > 790.0 {
                continue;
            }
            let pixel = |d| [CENTRE[0] + (side * d) as f64, bottom.y(d)];
            let base = [start, end].map(|d| camera::contact(pixel(d)).unwrap());
            let heights = [0, 1].map(|i| camera::height(top.y([start, end][i]), base[i][2]));
            let height = (heights[0] + heights[1]) / 2.0;
            let variation = (heights[0] - heights[1]).abs();
            if !(0.08..5.5).contains(&height)
                || variation > height * 0.3
                || (top.slope - bottom.slope * (1.0 - height / camera::HEIGHT)).abs() > 0.075
                || bottom.y(start) - top.y(start) < 3.0
                || bottom.y(end) - top.y(end) < 9.0
                || base[0][2] - base[1][2] < 1.8
                || (base[0][0] - base[1][0]).abs() > 0.6 * (base[0][2] - base[1][2])
            {
                continue;
            }
            // A wall has a continuous face. Reject accidental pairs separated by
            // high-contrast texture such as the sky and the underside of a bridge.
            let mut rough = 0;
            let mut samples = 0;
            for d in (start..end).step_by(6) {
                let x = CENTRE[0] as i32 + side * d;
                let y = |t: f64| (top.y(d) * (1.0 - t) + bottom.y(d) * t) as i32;
                let intensity = |t| light(gray, x, y(t));
                rough += (intensity(0.18) - intensity(0.48)).abs();
                samples += 1;
            }
            let uneven = rough / samples;
            let (kind, width) = if height < 0.37 {
                (Kind::Curb, 0.2)
            } else if height < 1.15 {
                (Kind::Guardrail, 0.15)
            } else {
                (Kind::Wall, 0.28)
            };
            if (kind == Kind::Guardrail && (top.slope < 0.0 || base.iter().any(|p| p[0].abs() < 2.4)))
                || (kind == Kind::Wall && (top.slope > 0.055 || base.iter().any(|p| p[0].abs() < 3.0)))
                || base.iter().any(|p| p[0].abs() < 1.65)
                || bottom.y(end) < 565.0
                || bottom.y(end) - bottom.y(start) < 35.0
                || (kind == Kind::Wall && (top.y(end) > 510.0 || end - start < 205))
            {
                continue;
            }
            // A solid face cannot cover visible road paint. Allow a few noisy cells at the edges.
            let occludes = (start..end)
                .step_by(6)
                .filter(|&d| {
                    let [x, y] = pixel(d);
                    (1..=5).any(|i| painted(x as i32, (y - (y - top.y(d)) * i as f64 / 6.) as i32))
                })
                .count();
            if occludes * 6 * 9 > (end - start) as usize {
                continue;
            }
            let paint = (start..end)
                .step_by(8)
                .filter(|&d| {
                    let [x, y] = pixel(d);
                    [-5, 0, 5].iter().any(|dy| painted(x as i32, y as i32 + dy))
                })
                .count();
            if kind == Kind::Wall && uneven > 20 || (kind != Kind::Wall && paint * 8 * 5 > (end - start) as usize) {
                continue;
            }
            let score = (if kind == Kind::Wall { 1.0 - (uneven as f64) / 45.0 } else { 1.0 })
                * (bottom.run.score.min(top.run.score) as f64).sqrt()
                * (end - start) as f64
                / (1.0 + variation / height);
            proposals.push((score, start, end, structure(kind, base, height, width)));
        }
    }
    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut spans = Vec::new();
    proposals
        .into_iter()
        .filter_map(|(_, start, end, item)| {
            if spans.iter().any(|&(a, b)| end.min(b) - start.max(a) > 35) {
                return None;
            }
            spans.push((start, end));
            Some(item)
        })
        .collect()
}

/// Short red posts have reflective bands that interrupt the vertical edges. Count
/// repeated red runs in the same narrow column, then suppress adjacent columns.
fn delineators(image: &RgbImage) -> Vec<Structure> {
    let red = |x, y| {
        let [r, g, b] = image.get_pixel(x, y).0.map(i32::from);
        r > 110 && r - g > 42 && r - b > 20
    };
    let mut found = Vec::new();
    for x in (12..SIZE.0 - 12).step_by(2) {
        let mut rows = Vec::new();
        for y in 510..LOWEST {
            if red(x, y) && red(x + 1, y) && !red(x - 12, y) && !red(x + 12, y) {
                rows.push(y);
            }
        }
        if rows.len() < 12 {
            continue;
        }
        let y = rows[0];
        let last = rows[rows.len() - 1];
        if last - y < 30 || rows.windows(2).any(|a| a[1] - a[0] > 24) || !rows.windows(2).any(|a| a[1] - a[0] > 3) {
            continue;
        }
        let foot = last + (last - y) / 4;
        let Some(base) = camera::contact([x as f64, foot as f64]) else { continue };
        let height = camera::height(y as f64, base[2]);
        if !(0.40..1.35).contains(&height) {
            continue;
        }
        let mut marker = structure(Kind::Bollard, [base; 2], height, 0.12);
        marker.striped = true;
        found.push((rows.len(), x, marker));
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut used = Vec::new();
    found
        .into_iter()
        .filter_map(|(_, x, item)| {
            if used.iter().any(|u| x.abs_diff(*u) < 18) {
                return None;
            }
            used.push(x);
            Some(item)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn separates_raised_surfaces_and_posts() {
        // Two solids parallel to the camera, 5.2 m either side.
        let image = RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
            let dx = (x as f64 - CENTRE[0]).abs();
            let h = if (x as f64) < CENTRE[0] { 0.18 } else { 2.6 };
            let base = CENTRE[1] + dx * camera::HEIGHT / 5.2;
            let top = base - dx * h / 5.2;
            let face = dx > 180.0 && (top..base).contains(&(y as f64));
            let post = (710..720).contains(&x) && (220..620).contains(&y);
            Rgb([if post || face { 35 } else { 165 }; 3])
        });
        let all = detect(&image, |_, _| false);
        for (kind, h) in [(Kind::Curb, 0.18), (Kind::Wall, 2.6), (Kind::Pole, 3.94)] {
            let item = all.iter().find(|s| s.kind == kind).unwrap_or_else(|| panic!("{kind:?} missing from {all:?}"));
            assert!((item.height - h).abs() < 0.15, "{item:?}");
            assert!(item.depth_error.iter().all(|e| e.is_finite() && *e > 0.));
            if kind != Kind::Pole {
                assert!((item.base[1][0].abs() - 5.2).abs() < 0.3);
            }
        }
        let gray = image::imageops::grayscale(&image);
        assert!(boundaries(&gray, -1, &|_, _| true).is_empty());
    }

    #[test]
    fn detects_reflector_bands_but_not_solid_red() {
        let image = RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
            let striped = (300..312).contains(&x) && !(640..654).contains(&y);
            if (600..700).contains(&y) && (striped || (500..512).contains(&x)) {
                Rgb([210, 50, 50])
            } else {
                Rgb([160; 3])
            }
        });
        let found = delineators(&image);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, Kind::Bollard);
        assert!(found[0].base[0][0] < 0.0);
    }
}
