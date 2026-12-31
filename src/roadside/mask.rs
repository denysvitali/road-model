//! Lift visible components of the predicted mask into the camera's ground frame.
//! The mask contains no depth. Discard clipped or implausible contacts.
use super::{Kind, Structure, structure};
use crate::camera::{self, LOWEST, SIZE};
use crate::segment::{BOLLARD, CURB, GUARDRAIL, POLE, VEHICLE, WALL};
use anyhow::{Result, ensure};
use image::RgbImage;

const W: usize = SIZE.0 as usize;
const H: usize = SIZE.1 as usize;

pub fn reconstruct(image: &RgbImage, labels: &[u8]) -> Result<Vec<Structure>> {
    camera::check_size(image.dimensions())?;
    ensure!(labels.len() == W * H, "mask and image dimensions differ");
    let mut objects = components(labels);
    reflectors(image, labels, &mut objects);
    for (label, kind, width) in [(WALL, Kind::Wall, 0.28), (CURB, Kind::Curb, 0.2), (GUARDRAIL, Kind::Guardrail, 0.15)]
    {
        trace(labels, label, kind, width, &mut objects);
    }
    Ok(objects)
}

/// Four-connected components keep the silhouettes of adjacent posts separate.
fn components(labels: &[u8]) -> Vec<Structure> {
    let mut seen = vec![false; labels.len()];
    let mut region = Vec::new();
    let mut objects = Vec::new();
    for (seed, &class) in labels.iter().enumerate() {
        if !matches!(class, POLE | VEHICLE | BOLLARD) || seen[seed] {
            continue;
        }
        seen[seed] = true;
        region.clear();
        region.push(seed);
        let mut next = 0;
        while next < region.len() {
            let i = region[next];
            next += 1;
            let mut visit = |j: usize| {
                if !seen[j] && labels[j] == class {
                    region.push(j);
                    seen[j] = true;
                }
            };
            if i % W > 0 {
                visit(i - 1);
            }
            if i % W + 1 < W {
                visit(i + 1);
            }
            if i >= W {
                visit(i - W);
            }
            if i + W < labels.len() {
                visit(i + W);
            }
        }
        if region.len() >= 48
            && let Some(item) = lift(class, &region)
        {
            objects.push(item);
        }
    }
    objects
}

fn lift(class: u8, region: &[usize]) -> Option<Structure> {
    let top = region[0] / W;
    let bottom = region.iter().max()? / W;
    let rows = bottom + 1 - top;
    if rows < 22 || bottom >= LOWEST as usize || top == 0 {
        return None;
    }
    let mut extents = vec![(W, 0); rows];
    for &i in region {
        if i % W == 0 || i % W == W - 1 {
            return None;
        }
        let (l, r) = &mut extents[i / W - top];
        *l = (*l).min(i % W);
        *r = (*r).max(i % W);
    }
    // The tapered top and flared foot of a bollard can be very different
    // from its shaft. Measure the middle and project near the ground contact.
    let mut widths: Vec<_> = extents[rows / 4..3 * rows / 4].iter().map(|&(l, r)| r + 1 - l).collect();
    let mid = widths.len() / 2;
    let pixels = *widths.select_nth_unstable(mid).1;
    let (l, r) = extents[rows * 4 / 5];
    let x = (l + r + 1) as f64 * 0.5;
    let base = camera::contact([x, (bottom + 1) as f64])?;
    let height = camera::height(top as f64, base[2]);
    let width = camera::length(pixels as f64, base[2]);
    let item = match class {
        POLE if rows >= (pixels * 6).max(55) && (0.025..0.45).contains(&width) && (0.6..16.).contains(&height) => {
            structure(Kind::Pole, [base; 2], height, width)
        }
        BOLLARD if rows >= pixels * 2 && (0.03..0.5).contains(&width) && (0.3..1.6).contains(&height) => {
            structure(Kind::Bollard, [base; 2], height, width)
        }
        VEHICLE
            if (1.0..3.3).contains(&width)
                && (0.9..4.5).contains(&height)
                && pixels < rows * 2
                && region.len() * 2 > rows * pixels =>
        {
            // Only the visible face is measured. Approximate a footprint
            // parallel to the camera axis for the free viewpoint.
            let far = [base[0], 0., base[2] + width * 2.2];
            structure(Kind::Vehicle, [far, base], height, width)
        }
        _ => return None,
    };
    Some(item)
}

/// Neighbouring posts can touch at their bases in a mask. Use the existing
/// red-band detector to separate them, requiring predicted bollard pixels
/// along each shaft. Keep the measured contact when already present.
fn reflectors(image: &RgbImage, labels: &[u8], objects: &mut Vec<Structure>) {
    for marker in super::delineators(image) {
        let [right, _, z] = marker.base[0];
        let [x, foot] = camera::on_road(right, z);
        let height = marker.height * camera::FOCAL / z;
        let rows = (foot - height).round() as usize..(foot.round() as usize).min(H);
        let count = rows.filter(|&y| labels[y * W + x.round() as usize] == BOLLARD).count();
        if (count as f64) < 0.25 * height {
            continue;
        }
        let matched = objects.iter_mut().find(|item| {
            if item.kind != Kind::Bollard {
                return false;
            }
            let [r, _, d] = item.base[0];
            let [u, v] = camera::on_road(r, d);
            let shaft = item.height * camera::FOCAL / d;
            let overlap = v.min(foot) - (v - shaft).max(foot - height);
            (u - x).abs() < (item.width * camera::FOCAL / d).max(10.) && overlap > height.min(shaft) * 0.5
        });
        if let Some(post) = matched {
            post.striped = true;
        } else {
            objects.push(marker);
        }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    x: usize,
    bottom: usize,
    height: f64,
}

fn sample(labels: &[u8], x: usize, class: u8) -> Option<Sample> {
    let bottom = (camera::CENTRE[1] as usize..=LOWEST as usize).rev().find(|&y| labels[y * W + x] == class)?;
    if bottom == LOWEST as usize || matches!(labels[(bottom + 1) * W + x], VEHICLE | BOLLARD | POLE) {
        return None;
    }
    let y = bottom + 1;
    let depth = camera::contact([x as f64, y as f64])?[2];
    let top = (0..bottom).rev().find(|&v| labels[v * W + x] != class)? + 1;
    let height = camera::height(top as f64, depth);
    let range = match class {
        WALL => 0.18..6.0,
        GUARDRAIL => 0.15..1.65,
        _ => 0.035..0.4,
    };
    (y - top >= 3 && range.contains(&height)).then_some(Sample { x, bottom: y, height })
}

/// Trace the near visible contour in each column. Break at jumps in depth or
/// occlusions. Approximate a bend by short sections sharing ground endpoints.
fn trace(labels: &[u8], class: u8, kind: Kind, width: f64, objects: &mut Vec<Structure>) {
    let points: Vec<_> = (0..W).step_by(4).filter_map(|x| sample(labels, x, class)).collect();
    for run in points.chunk_by(|a, b| {
        let dx = b.x - a.x;
        dx <= 20 && a.bottom.abs_diff(b.bottom) <= 8 + dx
    }) {
        if run.len() < 15 {
            continue;
        }
        let n = run.len() - 1;
        let parts = n.div_ceil(20);
        let endpoint = |i: usize| {
            let mut ys: Vec<_> = run[i.saturating_sub(2)..=(i + 2).min(n)].iter().map(|p| p.bottom).collect();
            ys.sort_unstable();
            camera::contact([run[i].x as f64, ys[ys.len() / 2] as f64]).expect("validated ground contact")
        };
        for j in 0..parts {
            let (l, r) = (j * n / parts, (j + 1) * n / parts);
            let mut heights: Vec<_> = run[l..=r].iter().map(|p| p.height).collect();
            heights.sort_by(f64::total_cmp);
            let height = heights[heights.len() / 2];
            let mut base = [endpoint(l), endpoint(r)];
            if base[0][2] < base[1][2] {
                base.swap(0, 1);
            }
            objects.push(structure(kind, base, height, width));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_plausible_ground_contacts_and_rejects_clipped_or_distant_ones() {
        let mut labels = vec![0; W * H];
        let image = RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
            if (450..460).contains(&x) && (582..660).contains(&y) && !(620..632).contains(&y) {
                image::Rgb([180, 50, 70])
            } else {
                image::Rgb([140; 3])
            }
        });
        let mut rect = |x: usize, y: usize, w: usize, h: usize, c: u8| {
            for v in y..y + h {
                labels[v * W + x..v * W + x + w].fill(c);
            }
        };
        rect(0, 450, 100, 120, VEHICLE);
        rect(210, 250, 7, 260, POLE);
        rect(300, 250, 8, 370, POLE);
        rect(450, 582, 10, 98, BOLLARD);
        rect(595, 474, 100, 89, VEHICLE);
        let objects = reconstruct(&image, &labels).unwrap();
        assert_eq!(objects.len(), 3, "{objects:?}");
        for (kind, centre, bottom) in
            [(Kind::Pole, 304., 620.), (Kind::Bollard, 455., 680.), (Kind::Vehicle, 645., 563.)]
        {
            let obj = objects.iter().find(|s| s.kind == kind).unwrap();
            assert_eq!(obj.striped, kind == Kind::Bollard);
            let [x, _, z] = obj.base[1];
            let [u, v] = camera::on_road(x, z);
            assert!((u - centre).abs() < 1e-6 && (v - bottom).abs() < 1e-6);
            assert!(obj.depth_error.iter().all(|v| v.is_finite() && *v > 0.));
            if kind == Kind::Vehicle {
                assert!(obj.base[0][2] > z && obj.width > 1.5);
            }
        }
        assert!(reconstruct(&image, &labels[1..]).is_err());
    }

    #[test]
    fn bent_wall_has_shared_endpoints_never_crossing_a_gap() {
        let mut labels = vec![0; W * H];
        for x in (700usize..910).chain(960..1120) {
            let bottom = 550 + (x - 700).pow(2) / 1400;
            for y in bottom - 40..bottom {
                labels[y * W + x] = WALL;
            }
        }
        let mut objects = Vec::new();
        trace(&labels, WALL, Kind::Wall, 0.28, &mut objects);
        assert!(objects.len() >= 4);
        for segment in &objects {
            let [l, r] = segment.base.map(|[x, _, z]| camera::on_road(x, z)[0]);
            assert!(r < 910. || l >= 960.);
            assert!(segment.height > 0.18 && segment.height < 1.);
        }
        assert_eq!(objects[0].base[1], objects[1].base[0]);
    }
}
