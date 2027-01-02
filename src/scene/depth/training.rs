use super::*;
use crate::judge::{Crop, Judge, verdict};
use crate::labels::{Labels, pose_at};
use crate::locate::{Source, locate};
use crate::track::LocalFrame;
use crate::train::MARGIN;
use crate::video;
use anyhow::{Result, ensure};
use burn::optim::{AdamWConfig, GradientsParams};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Speed threshold separating motorway signs from urban/rural roads during training balancing, m/s.
const FAST: f64 = 22.0;

#[derive(Default)]
struct Samples {
    input: Vec<f32>,
    target: Vec<f32>,
    weights: Vec<f32>,
    fast: Vec<bool>,
    tracks: usize,
}

impl Samples {
    /// Re-run the same judge that supplies boxes at inference. A reviewed
    /// sign id tells us which views belong together, never the correct range.
    fn add(&mut self, dir: &Path, judge: &Judge) -> Result<()> {
        let path = dir.join("video.mp4");
        let forbidden = Labels::read(&dir.join("labels.json"))?.stretches;
        ensure!(!forbidden.is_empty(), "missing test stretches");
        let reviewed = Labels::read(&dir.join("reviewed.json"))?;
        let poses = video::read_track(&path)?;
        let mut wanted = BTreeMap::new();
        let mut tracks = vec![];
        for s in &reviewed.signs {
            if kinds::find(&s.class).is_none() || s.class == "direction" || s.views.len() < 2 {
                continue;
            }
            let views: Vec<_> = s
                .views
                .iter()
                .filter(|v| {
                    let [x, y, w, h] = v.pixels;
                    let t = v.ms as f64 / 1000.;
                    w >= 12.
                        && h >= 14.
                        && x >= 2.
                        && x + w <= f64::from(camera::SIZE.0) - 2.
                        && y >= 2.
                        && y + h <= f64::from(camera::SIZE.1) - 2.
                        && pose_at(&poses, v.ms).is_some()
                        && !forbidden.iter().any(|[a, b]| (a - MARGIN..=b + MARGIN).contains(&t))
                })
                .collect();
            if views.len() < 2 {
                continue;
            }
            for v in views {
                wanted.entry(v.ms).or_insert_with(Vec::new).push((tracks.len(), v.pixels));
            }
            tracks.push(vec![]);
        }
        let device = Device::flex();
        video::read_frames(
            &path,
            |t| wanted.contains_key(&video::millis(t)),
            |t, image| {
                camera::check_size(image.dimensions())?;
                let ms = video::millis(t);
                let boxes = &wanted[&ms];
                let crops = boxes.iter().map(|(_, p)| Crop::new(&image, p)).collect::<Vec<_>>();
                let pose = pose_at(&poses, ms).expect("checked frame time");
                for (&(i, _), opinion) in boxes.iter().zip(judge.look(&crops, &device)) {
                    let kind = verdict(&[&opinion]).kind;
                    if opinion.score() >= 0.8 && eligible(opinion.pixels, kind) {
                        tracks[i].push((pose, opinion.pixels, kind));
                    }
                }
                Ok(())
            },
        )?;
        for track in tracks {
            if track.len() < 2 {
                continue;
            }
            let views = track.iter().map(|&(pose, b, _)| (pose, b)).collect::<Vec<_>>();
            // Fit position from bearing and apparent growth without a size prior.
            let Some(found) = locate(&views, Source::Judge, None) else { continue };
            if found.misfit > 1.6
                || found.sway > 1.6
                || found.std > 5.0
                || views.last().unwrap().1[3] < 30.
                || !(0.3..1.65).contains(&found.size[1])
            {
                continue;
            }
            let frame = LocalFrame::new(found.latitude, found.longitude);
            let count = track.len() as f64;
            let track_obs: Vec<_> = track
                .into_iter()
                .filter_map(|(p, pixels, kind)| {
                    let [e, n] = frame.to_local(p.latitude, p.longitude);
                    let (sin, cos) = p.heading_deg.to_radians().sin_cos();
                    let z = -e * sin - n * cos;
                    let metres = camera::length(pixels[3], z);
                    (0.2..2.0).contains(&metres).then_some((p, pixels, kind, z, metres))
                })
                .collect();
            if track_obs.is_empty() {
                continue;
            }
            // Use the track's furthest range for fit reliability so near urban views are not
            // downweighted relative to distant motorway views.
            let max_z = track_obs.iter().map(|&(_, _, _, z, _)| z).fold(1.0_f64, f64::max);
            let track_weight = (2. / count / (1. + (found.std / max_z / 0.15).powi(2))) as f32;
            for (p, pixels, kind, _, metres) in track_obs {
                self.input.extend(features(pixels, kind));
                self.target.push((metres / kinds::height(kind).0).ln() as f32);
                self.weights.push(track_weight);
                self.fast.push(p.telemetry.speed_mps >= FAST);
            }
            self.tracks += 1;
        }
        Ok(())
    }

    fn fit(mut self) -> Result<Depth> {
        let device = Device::flex().autodiff();
        let n = self.target.len();
        ensure!(n > 0, "no usable multi-view tracks");
        // Balance fast (motorway) and slow (urban/rural) regimes when both are present,
        // and normalize weights to mean 1 so regularization is scale-independent.
        let fast_sum: f32 = self.weights.iter().zip(&self.fast).filter_map(|(&w, &f)| f.then_some(w)).sum();
        let slow_sum: f32 = self.weights.iter().zip(&self.fast).filter_map(|(&w, &f)| (!f).then_some(w)).sum();
        if fast_sum > 0. && slow_sum > 0. {
            let half = 0.5 * n as f32;
            for (w, &f) in self.weights.iter_mut().zip(&self.fast) {
                *w *= half / if f { fast_sum } else { slow_sum };
            }
        } else {
            let sum: f32 = self.weights.iter().sum();
            if sum > 0. {
                let scale = n as f32 / sum;
                for w in &mut self.weights {
                    *w *= scale;
                }
            }
        }
        let mut optimizer = AdamWConfig::new().init();
        let mut net = Depth::new(&device);
        let tensor = |values: Vec<f32>, width| Tensor::<2>::from_data(TensorData::new(values, [n, width]), &device);
        let x = tensor(self.input, DIM);
        let y = tensor(self.target, 1);
        let weight = tensor(self.weights, 1);
        let delta = 0.25_f32;
        let steps = 200;
        for step in 0..steps {
            // Pseudo-Huber loss on signed relative metre error (exp(pred - y) - 1):
            // penalizes overestimation more than underestimation, reducing depth outliers.
            let rel = (net.correction.forward(x.clone()) - y.clone()).clamp(-1.5, 1.5).exp() - 1.0;
            let data = (((rel.square() + delta * delta).sqrt() - delta) * delta * weight.clone()).mean();
            let reg_w = net.correction.weight.val().square().sum() * 0.01;
            let reg_b = net.correction.bias.as_ref().map(|b| b.val().square().sum() * 0.05);
            let loss = match reg_b {
                Some(b) => data + reg_w + b,
                None => data + reg_w,
            };
            let value: f32 = loss.clone().into_scalar();
            ensure!(value.is_finite(), "depth training diverged");
            let grad = GradientsParams::from_grads(loss.backward(), &net);
            net = optimizer.step(0.03 * (1. - f64::from(step) / f64::from(steps)), net, grad);
        }
        Ok(net)
    }
}

pub fn train(drives: &[PathBuf], judge_path: &Path, output: &Path) -> Result<()> {
    ensure!(!output.exists(), "train into a new file");
    let judge = Judge::load(judge_path, &Device::flex())?;
    let mut samples = Samples::default();
    let mut used = std::collections::HashSet::new();
    for drive in drives {
        ensure!(used.insert(drive.canonicalize()?), "duplicate drive");
        samples.add(drive, &judge)?;
        println!("{} tracks, {} observations so far", samples.tracks, samples.target.len());
    }
    samples.fit()?.into_record().save(output)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_scale_preserves_projection_and_skips_unreliable_signs() -> Result<()> {
        assert!(Samples::default().fit().is_err());
        let pixels = [100., 300., 42., 42.];
        let kind = kinds::find("crossing");
        let mut data = Samples::default();
        for _ in 0..8 {
            data.input.extend(features(pixels, kind));
            data.target.push(0.8f32.ln());
            data.weights.push(1.);
            data.fast.push(false);
        }
        let net = Depth::new(&Device::flex()).try_load_record(data.fit()?.into_record())?;
        let mut faces = [
            Sign::new(pixels, 1., kind),
            Sign::new([0., 300., 42., 42.], 1., kind),
            Sign::new(pixels, 0.3, kind),
            Sign::new(pixels, 1., kinds::find("direction")),
        ];
        let before = faces.clone();
        net.apply(&mut faces);
        let face = &faces[0];
        let scale = face.centre[2] / before[0].centre[2];
        assert!((0.77..0.85).contains(&scale), "scale={scale}");
        assert!((face.depth_error / before[0].depth_error - scale).abs() < 1e-6);
        assert!((camera::FOCAL * face.height / face.centre[2] - pixels[3]).abs() < 1e-6);
        for i in 1..faces.len() {
            assert_eq!(faces[i].centre, before[i].centre);
        }
        // Oblique aspect on a fixed-shape sign and low mounting (up < 1.5) must not change features.
        let straight = features([600., 500., 40., 40.], kinds::find("yield"));
        let oblique = features([605., 500., 30., 40.], kinds::find("yield"));
        assert_eq!(straight, oblique);
        Ok(())
    }
}
