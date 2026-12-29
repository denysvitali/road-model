//! Trains the sign finder on synthetic signs in real frames.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams};
use burn::store::ModuleRecord;
use burn::tensor::Device;
use fastrand::Rng;

use crate::detect::Boxes;
use crate::labels::Labels;
use crate::locate::PixelBox;
use crate::model::{Batch, Finder, overlap};
use crate::synth::{BACKGROUND, Background, Backgrounds, Painter};
use crate::{art, camera, video};

/// Pictures per step, split among the threads.
const BATCH: usize = 16;
const LEARNING_RATE: f64 = 2e-3;
/// Frames this close to a test stretch show the same signs, seconds.
const MARGIN: f64 = 15.0;
/// Score from which something nobody reviewed might be a sign.
const SUSPICIOUS: f32 = 0.35;
/// Below this speed there is a lot to see and it keeps changing, metres per second.
const SLOW: f64 = 20.0;
/// Random pieces per frame there, and the chance of one elsewhere.
const STREET: usize = 5;
const MOTORWAY: f32 = 0.5;
/// Time between lines of the log and saved models.
const REPORT: Duration = Duration::from_secs(20);

/// A folder with everything about one drive.
pub struct Drive {
    video: PathBuf,
    /// Test stretches to stay away from.
    labels: Labels,
    known: Known,
}

impl Drive {
    /// Needs `video.mp4` and `labels.json`. `reviewed.json` and `boxes.json` go together.
    pub fn read(folder: &Path) -> Result<Self> {
        let labels = Labels::read(&folder.join("labels.json"))?;
        let known = match folder.join("reviewed.json") {
            path if path.exists() => Known::new(&Labels::read(&path)?, &Boxes::read(&folder.join("boxes.json"))?),
            _ => Known::default(),
        };
        Ok(Self { video: folder.join("video.mp4"), labels, known })
    }
}

/// What a person said about things in the training frames, by milliseconds.
#[derive(Default)]
struct Known {
    signs: HashMap<u64, Vec<PixelBox>>,
    /// They look like signs, but aren't.
    others: HashMap<u64, Vec<PixelBox>>,
    unsure: HashMap<u64, Vec<PixelBox>>,
}

impl Known {
    /// Reviewed finds of an earlier model, and all that it saw. What nobody reviewed is unsure.
    fn new(reviewed: &Labels, seen: &Boxes) -> Self {
        let mut known = Self::default();
        for sign in &reviewed.signs {
            let group = match sign.class.as_str() {
                "none" => &mut known.others,
                "unsure" => &mut known.unsure,
                _ => &mut known.signs,
            };
            for view in &sign.views {
                group.entry(view.ms).or_default().push(view.pixels);
            }
        }
        for (ms, boxes) in &seen.0 {
            for (pixels, _) in boxes.iter().filter(|(_, score)| *score >= SUSPICIOUS) {
                let same = |of: &HashMap<u64, Vec<PixelBox>>| {
                    of.get(ms).is_some_and(|boxes| boxes.iter().any(|b| overlap(b, pixels) > 0.3))
                };
                if !same(&known.signs) && !same(&known.others) {
                    known.unsure.entry(*ms).or_default().push(*pixels);
                }
            }
        }
        known
    }
}

/// Pieces of the frames that aren't near a test stretch: some anywhere, and one around each
/// thing we know. `share` of them all.
pub fn backgrounds(drives: &[Drive], share: f64) -> Result<Backgrounds> {
    let mut rng = Rng::with_seed(1);
    let mut pieces = Backgrounds::default();
    for drive in drives {
        cut(drive, share, &mut rng, &mut pieces)?;
    }
    ensure!(!pieces.anywhere.is_empty(), "no frames outside the test stretches");
    Ok(pieces)
}

fn cut(Drive { video, labels, known }: &Drive, share: f64, rng: &mut Rng, pieces: &mut Backgrounds) -> Result<()> {
    ensure!(!labels.stretches.is_empty(), "{}: no test stretches to stay away from", video.display());
    let poses = video::read_track(video)?;
    let slow: HashSet<_> =
        poses.iter().filter(|pose| pose.telemetry.speed_mps < SLOW).map(|pose| video::millis(pose.time)).collect();
    let mut chance = Rng::with_seed(2);
    video::read_frames(
        video,
        |time| {
            let test = labels.stretches.iter().any(|[from, to]| (from - MARGIN..to + MARGIN).contains(&time));
            !test && chance.f64() < share
        },
        |time, frame| {
            let ms = video::millis(time);
            let boxes = |of: &HashMap<u64, Vec<PixelBox>>| of.get(&ms).cloned().unwrap_or_default();
            let (signs, others, unsure) = (boxes(&known.signs), boxes(&known.others), boxes(&known.unsure));
            let (right, bottom) = (frame.width() - BACKGROUND, camera::LOWEST - BACKGROUND);
            let cut = |x: u32, y: u32| {
                let shift = |boxes: &[PixelBox]| {
                    boxes.iter().map(|[l, t, w, h]| [l - f64::from(x), t - f64::from(y), *w, *h]).collect()
                };
                let image = image::imageops::crop_imm(&frame, x, y, BACKGROUND, BACKGROUND).to_image();
                Background { image, signs: shift(&signs), unsure: shift(&unsure) }
            };
            let pieces_anywhere = if slow.contains(&ms) { STREET } else { usize::from(rng.f32() < MOTORWAY) };
            for _ in 0..pieces_anywhere {
                pieces.anywhere.push(cut(rng.u32(..right), rng.u32(..bottom)));
            }
            for (boxes, group) in [(&signs, &mut pieces.signs), (&others, &mut pieces.others)] {
                for [x, y, w, h] in boxes {
                    // Somewhere in the piece, not always in its middle.
                    let mut around = |middle: f64, most: u32| {
                        let shift = f64::from(BACKGROUND) * (0.3 + 0.4 * rng.f64());
                        (middle - shift).clamp(0.0, f64::from(most)) as u32
                    };
                    group.push(cut(around(x + w / 2.0, right), around(y + h / 2.0, bottom)));
                }
            }
            Ok(())
        },
    )
}

pub fn load(path: &Path, device: &Device) -> Result<Finder> {
    let record = ModuleRecord::load(path).with_context(|| format!("read {}", path.display()))?;
    Ok(Finder::new(device).load_record(record))
}

pub fn train(
    backgrounds: Backgrounds,
    signs: &Path,
    start: Option<&Path>,
    output: &Path,
    time: Duration,
) -> Result<()> {
    let device = Device::flex().autodiff();
    let mut model = match start {
        Some(path) => load(path, &device)?,
        None => Finder::new(&device),
    };
    println!("{} parameters, {backgrounds}", model.num_params());
    let mut painter = Painter::new(art::load(signs)?, backgrounds, 2)?;
    let mut optimizer =
        AdamWConfig::new().with_weight_decay(1e-4).with_grad_clipping(Some(GradientClippingConfig::Norm(20.0))).init();

    // Painting goes on while the network computes.
    let threads = std::thread::available_parallelism()?.get();
    let share = BATCH.div_ceil(threads);
    let (sender, batches) = sync_channel(2 * threads);
    std::thread::spawn(move || {
        loop {
            let scenes: Vec<_> = (0..share).map(|_| painter.scene()).collect();
            if sender.send(Batch::new(&scenes)).is_err() {
                return;
            }
        }
    });

    let begin = Instant::now();
    let (mut steps, mut sum, mut report) = (0u32, 0.0, Instant::now());
    let mut summed = 0;
    while begin.elapsed() < time {
        let done = begin.elapsed().as_secs_f64() / time.as_secs_f64();
        // Up over the first steps, then down to nothing.
        let rate = LEARNING_RATE * (f64::from(steps + 1) / 100.0).min(1.0) * (1.0 - done).max(0.02);
        // Convolutions run on one thread each, so every thread takes a share of the pictures.
        let work = batches.iter().take(threads).collect::<Vec<_>>();
        let parts: Vec<_> = std::thread::scope(|scope| {
            let running: Vec<_> = work
                .into_iter()
                .map(|batch| {
                    // A plain clone shares the gradient graph, and then the threads block each other.
                    let (model, device) = (model.clone().fork(&device), device.clone());
                    scope.spawn(move || {
                        let loss = batch.loss(&model, &device);
                        let value: f32 = loss.clone().into_scalar();
                        (value, GradientsParams::from_grads(loss.backward(), &model))
                    })
                })
                .collect();
            running.into_iter().map(|thread| thread.join().expect("training thread")).collect()
        });
        let value = parts.iter().map(|(value, _)| value).sum::<f32>() / threads as f32;
        ensure!(value.is_finite(), "training diverged at step {steps}");
        let mut all = GradientsAccumulator::new();
        for (_, gradients) in parts {
            all.accumulate(&model, gradients);
        }
        // Gradients add up here, and Adam doesn't mind their scale.
        model = optimizer.step(rate, model, all.grads());
        (steps, sum, summed) = (steps + 1, sum + value, summed + 1);
        if report.elapsed() > REPORT {
            println!("{:4.0} s  step {steps:5}  loss {:.3}", begin.elapsed().as_secs_f64(), sum / summed as f32);
            (sum, summed, report) = (0.0, 0, Instant::now());
            model.clone().into_record().save(output)?;
        }
    }
    model.into_record().save(output)?;
    println!("{steps} steps, saved {}", output.display());
    Ok(())
}
