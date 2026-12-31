//! Compare two independent estimates of a static sign in the first camera's
//! ground frame. Use human track ids, not proximity of the estimates, to match.
use super::Depth;
use crate::camera::{self, PixelBox};
use crate::judge::Judge;
use crate::labels::{Labels, View, pose_at};
use crate::model::overlap;
use crate::track::{LocalFrame, Pose};
use crate::{detect, roadside, scene, segment, train, video};
use anyhow::{Result, ensure};
use burn::tensor::Device;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

struct Motion {
    right: f64,
    ahead: f64,
    turn: f64,
}

impl Motion {
    fn between(a: &Pose, b: &Pose) -> Self {
        let [east, north] = LocalFrame::new(a.latitude, a.longitude).to_local(b.latitude, b.longitude);
        let (sin, cos) = a.heading_deg.to_radians().sin_cos();
        Self {
            right: east * cos - north * sin,
            ahead: east * sin + north * cos,
            turn: (b.heading_deg - a.heading_deg).to_radians(),
        }
    }

    fn gap(&self, [x, _, z]: [f64; 3], [u, _, v]: [f64; 3]) -> f64 {
        let (s, c) = self.turn.sin_cos();
        (x - self.right - u * c - v * s).hypot(z - self.ahead - v * c + u * s)
    }
}

struct Estimate {
    pixels: PixelBox,
    centres: [[f64; 3]; 2],
}

fn matched(items: &[Estimate], truth: &PixelBox) -> Option<[[f64; 3]; 2]> {
    let best = items.iter().max_by(|a, b| overlap(&a.pixels, truth).total_cmp(&overlap(&b.pixels, truth)))?;
    (overlap(&best.pixels, truth) >= 0.3).then_some(best.centres)
}

// Fix the two endpoints from annotations before inference. Never switch
// to an easier pair when the finder misses one of the endpoints.
fn pairs<'a>(labels: &'a Labels, poses: &[Pose]) -> Vec<(&'a View, &'a View, Motion)> {
    let mut pairs = vec![];
    for sign in &labels.signs {
        if matches!(sign.class.as_str(), "unsure" | "none" | "direction" | "city_limit") {
            continue;
        }
        let views = sign.views.iter().filter_map(|v| {
            let [x, y, w, h] = v.pixels;
            if h < 22. || w < 16. || x <= 1. || y <= 1. || x + w >= 1279. || y + h >= 959. {
                return None;
            }
            Some((v, pose_at(poses, v.ms)?))
        });
        let Some((a, p)) = views.clone().min_by_key(|(v, _)| v.ms) else { continue };
        let (b, q) = views.max_by_key(|(v, _)| v.ms).expect("at least one view");
        let motion = Motion::between(p, q);
        if (3.0..=60.).contains(&motion.right.hypot(motion.ahead)) {
            pairs.push((a, b, motion));
        }
    }
    pairs
}

fn report(label: &str, total: usize, gaps: &[[f64; 2]]) {
    print!("{label}: {} of {total} pairs", gaps.len());
    if !gaps.is_empty() {
        for (i, name) in ["prior", "learned"].into_iter().enumerate() {
            let mut values: Vec<_> = gaps.iter().map(|v| v[i]).collect();
            values.sort_by(f64::total_cmp);
            let n = values.len();
            let median = (values[n / 2] + values[(n - 1) / 2]) * 0.5;
            let mean = values.iter().sum::<f64>() / n as f64;
            let p90 = values[(9 * n).div_ceil(10) - 1];
            print!("  {name} median {median:.2}, mean {mean:.2}, p90 {p90:.2} m");
        }
        print!("  {} improved", gaps.iter().filter(|v| v[1] < v[0]).count());
    }
    println!();
}

pub fn evaluate(drives: &[PathBuf], models: &Path, model: &Path, mask: bool) -> Result<()> {
    let device = Device::flex();
    let finder = train::load(&models.join("finder.model"), &device)?;
    let judge = Judge::load(&models.join("judge.model"), &device)?;
    let depth = Depth::load(model, &device)?;
    let mut all = vec![];
    let mut total = 0;
    let mut used = BTreeSet::new();
    for drive in drives {
        ensure!(used.insert(drive.canonicalize()?), "duplicate drive");
        let labels = Labels::read(&drive.join("labels.json"))?;
        let path = drive.join("video.mp4");
        let poses = video::read_track(&path)?;
        let pairs = pairs(&labels, &poses);
        let wanted: BTreeSet<_> = pairs.iter().flat_map(|(a, b, _)| [a.ms, b.ms]).collect();
        let evaluate = |_: u64, image: &image::RgbImage| -> Result<Vec<Estimate>> {
            camera::check_size(image.dimensions())?;
            let mut before = scene::faces(image, &finder, &judge);
            let mut after = before.clone();
            depth.apply(&mut after);
            if mask {
                let labels = segment::predict_labels(&models.join("segment.model"), models, image)?;
                let structures = roadside::reconstruct(image, &labels)?;
                scene::constrain(&mut before, Some(&mut after), &structures, Some(&labels));
            }
            Ok(before
                .into_iter()
                .zip(after)
                .filter(|(s, _)| s.score >= 0.9)
                .map(|(a, b)| Estimate { pixels: a.pixels, centres: [a.centre, b.centre] })
                .collect())
        };
        // Each segmentation worker also needs full-resolution feature maps.
        let frames = detect::each_frame(&path, 4, |t| wanted.contains(&video::millis(t)), evaluate)?;
        let frames: BTreeMap<_, _> =
            frames.into_iter().map(|(t, result)| result.map(|v| (t, v))).collect::<Result<_>>()?;
        ensure!(frames.len() == wanted.len(), "missing labelled keyframes");
        let start = all.len();
        for (a, b, motion) in &pairs {
            let Some(left) = matched(&frames[&a.ms], &a.pixels) else { continue };
            let Some(right) = matched(&frames[&b.ms], &b.pixels) else { continue };
            all.push([0, 1].map(|i| motion.gap(left[i], right[i])));
        }
        total += pairs.len();
        report(&drive.display().to_string(), pairs.len(), &all[start..]);
    }
    report("All", total, &all);
    ensure!(!all.is_empty(), "no matched sign pairs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_compensates_turns_and_translation() {
        let pose = Pose {
            latitude: 46.,
            longitude: 9.,
            heading_deg: 90.,
            time: 0.,
            unix: None,
            telemetry: Default::default(),
        };
        let (latitude, longitude) = LocalFrame::new(pose.latitude, pose.longitude).to_global([10., -2.]);
        let next = Pose { latitude, longitude, heading_deg: 180., ..pose };
        let motion = Motion::between(&pose, &next);
        assert!(motion.gap([7., 1., 14.], [-4., 2., 5.]) < 1e-6);
        assert!((motion.gap([7., 1., 14.], [-4., 1., 8.]) - 3.).abs() < 1e-6);
    }

    #[test]
    fn overlap_selects_the_identity_independently_of_depth() {
        let items = [
            Estimate { pixels: [0., 0., 40., 40.], centres: [[0.; 3]; 2] },
            Estimate { pixels: [30., 0., 40., 40.], centres: [[5.; 3]; 2] },
        ];
        assert_eq!(matched(&items, &[26., 0., 40., 40.]), Some([[5.; 3]; 2]));
        assert!(matched(&items, &[70., 0., 40., 40.]).is_none());
    }
}
