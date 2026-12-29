//! The judge: a second small network that looks closely at every view of one candidate and says
//! whether it is a sign and what it says. The finder may then be generous.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::store::ModuleRecord;
use burn::tensor::activation::{log_sigmoid, log_softmax};
use burn::tensor::{Device, Tensor, TensorData};
use fastrand::Rng;
use image::RgbImage;
use image::imageops::{FilterType, crop_imm, resize};

use crate::art;
use crate::kinds::{self, KINDS, Kind};
use crate::locate::PixelBox;
use crate::model::{Block, normal};
use crate::synth::{Backgrounds, Painter};
use crate::train::{Drive, Learner, backgrounds, optimise};

/// Side of the picture the network sees, pixels.
const SIDE: usize = 48;
/// How much of the surroundings it sees: side of the picture over the larger side of the box.
const VIEW: f32 = 1.6;
/// The same for stored crops, which leave room to shift and zoom.
const STORED_VIEW: f32 = 2.2;
const STORED: usize = 72;
/// From this size on a sign shows all it has, pixels.
const CLEAR: f32 = 40.0;
/// Below this a sign's kind stays open.
const CERTAIN: f32 = 0.5;
/// Of telling signs apart in the loss, next to telling them from other things.
const KIND_WEIGHT: f32 = 1.0;
/// How much each view adds to what a sign says. Less than 1, because views of one sign are alike.
const VIEW_WEIGHT: f32 = 0.7;
/// Share of painted direction boards to keep. There are so many that all blue signs look like one.
const BOARDS: f32 = 0.15;

/// A candidate and what is around it, enlarged or shrunk to one size.
pub struct Crop {
    image: RgbImage,
    /// How much it can tell, 0 to 1: a sign far away is just a few pixels.
    clarity: f32,
}

impl Crop {
    pub fn new(image: &RgbImage, [x, y, w, h]: &PixelBox) -> Self {
        let side = (w.max(*h) as f32 * STORED_VIEW).max(4.0);
        let (left, top) = ((x + w / 2.0) as f32 - side / 2.0, (y + h / 2.0) as f32 - side / 2.0);
        // Past the edge of the frame it goes on with the last pixels.
        let whole = side.ceil() as u32;
        let inside =
            left >= 0.0 && top >= 0.0 && left + side < image.width() as f32 && top + side < image.height() as f32;
        let part = if inside {
            crop_imm(image, left as u32, top as u32, whole, whole).to_image()
        } else {
            RgbImage::from_fn(whole, whole, |px, py| {
                let at = |from: f32, d: u32, size: u32| (from + d as f32).clamp(0.0, size as f32 - 1.0) as u32;
                *image.get_pixel(at(left, px, image.width()), at(top, py, image.height()))
            })
        };
        let image = resize(&part, STORED as u32, STORED as u32, FilterType::Triangle);
        Self { image, clarity: (w.max(*h) as f32 / CLEAR).min(1.0).powi(2) }
    }

    /// The middle, moved by a share of the box and zoomed, as rows of red, then green, then blue.
    fn pixels(&self, zoom: f32, shift: [f32; 2], mirror: bool, tone: impl Fn(usize, f32) -> f32) -> Vec<f32> {
        let scale = STORED as f32 / STORED_VIEW;
        let step = VIEW * zoom * scale / SIDE as f32;
        let sample = |x: f32, y: f32, c: usize| {
            let limit = STORED as f32 - 1.001;
            let (x, y) = (x.clamp(0.0, limit), y.clamp(0.0, limit));
            let (fx, fy) = (x.fract(), y.fract());
            let at = |dx: u32, dy: u32| f32::from(self.image.get_pixel(x as u32 + dx, y as u32 + dy).0[c]);
            (at(0, 0) * (1.0 - fx) + at(1, 0) * fx) * (1.0 - fy) + (at(0, 1) * (1.0 - fx) + at(1, 1) * fx) * fy
        };
        let mut pixels = Vec::with_capacity(3 * SIDE * SIDE);
        for c in 0..3 {
            for i in 0..SIDE * SIDE {
                let from = |i: usize, shift: f32| {
                    (i as f32 + 0.5 - SIDE as f32 / 2.0) * step + STORED as f32 / 2.0 - 0.5 + shift * scale
                };
                let column = if mirror { SIDE - 1 - i % SIDE } else { i % SIDE };
                let value = sample(from(column, shift[0]), from(i / SIDE, shift[1]), c) / 255.0;
                pixels.push(normal(tone(c, value)));
            }
        }
        pixels
    }

    fn plain(&self) -> Vec<f32> {
        self.pixels(1.0, [0.0; 2], false, |_, v| v)
    }

    /// `mirror` it now and then only if that doesn't change what it says.
    fn varied(&self, mirror: bool, rng: &mut Rng) -> Vec<f32> {
        let mut around = |by: f32| (rng.f32() * 2.0 - 1.0) * by;
        let (zoom, shift) = (1.0 + around(0.3), [around(0.18), around(0.18)]);
        let gain = [0; 3].map(|_| 1.0 + around(0.08));
        let (exposure, gamma) = (1.0 + around(0.3), 1.0 + around(0.3));
        self.pixels(zoom, shift, mirror && rng.bool(), |c, v| (v * gain[c] * exposure).clamp(0.0, 1.0).powf(gamma))
    }
}

/// What the judge learns from.
#[derive(Default)]
pub struct Crops {
    pub signs: Vec<(Crop, Option<Kind>)>,
    /// Look-alikes that a person sorted out.
    pub others: Vec<Crop>,
    /// Finds that nobody looked at, too faint to be signs.
    pub faint: Vec<Crop>,
}

#[derive(Module, Debug)]
pub struct Judge {
    blocks: Vec<Block>,
    out: Linear,
}

impl Judge {
    pub fn new(device: &Device) -> Self {
        let block = |from, to, stride| Block::new(from, to, 3, stride, device);
        let blocks = vec![
            block(3, 16, 1),
            block(16, 32, 2),
            block(32, 32, 1),
            block(32, 64, 2),
            block(64, 64, 1),
            block(64, 96, 2),
            block(96, 96, 1),
        ];
        Self { blocks, out: LinearConfig::new(2 * 96, 1 + KINDS.len()).init(device) }
    }

    /// Per picture a logit that it is a sign, then one for each kind.
    fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = self.blocks.iter().fold(x, |x, block| block.forward(x));
        let [count, channels, height, width] = x.dims();
        let x = x.reshape([count, channels, height * width]);
        let (mean, most) = (x.clone().mean_dim(2), x.max_dim(2));
        self.out.forward(Tensor::cat(vec![mean, most], 1).reshape([count, 2 * channels]))
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let record = ModuleRecord::load(path).with_context(|| format!("read {}", path.display()))?;
        Ok(Self::new(device).load_record(record))
    }

    /// What it thinks of each crop.
    pub fn look(&self, crops: &[Crop], device: &Device) -> Vec<Opinion> {
        if crops.is_empty() {
            return Vec::new();
        }
        let pixels: Vec<_> = crops.iter().flat_map(Crop::plain).collect();
        let input = Tensor::from_data(TensorData::new(pixels, [crops.len(), 3, SIDE, SIDE]), device);
        let output = self.forward(input);
        let kinds = log_softmax(output.clone().slice([0..crops.len(), 1..1 + KINDS.len()]), 1);
        let kinds: Vec<f32> = kinds.into_data().iter::<f32>().collect();
        let signs = output.slice([0..crops.len(), 0..1]).into_data().iter::<f32>().collect::<Vec<_>>();
        let opinions = signs.into_iter().zip(kinds.chunks(KINDS.len())).zip(crops);
        opinions.map(|((sign, k), crop)| Opinion { clarity: crop.clarity, sign, kinds: k.to_vec() }).collect()
    }
}

/// Of one view.
pub struct Opinion {
    clarity: f32,
    /// How sure it is a sign, as a logit.
    sign: f32,
    /// Logarithm of how likely each kind is, if it is one.
    kinds: Vec<f32>,
}

/// Of all views together.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    /// How likely it is a sign.
    pub sign: f32,
    /// The likeliest kind, unless none stands out.
    pub kind: Option<Kind>,
}

/// Several views that agree count more than one.
pub fn verdict(views: &[Opinion]) -> Verdict {
    let total: f32 = views.iter().map(|v| v.clarity).sum();
    let mean = views.iter().map(|v| v.clarity * v.sign).sum::<f32>() / total;
    let logit = mean * total.sqrt().clamp(1.0, 2.0);
    // Here views add up instead: a blurred one says nothing and mustn't water down a clear one.
    let add = |k: usize| VIEW_WEIGHT * views.iter().map(|v| v.kinds[k]).sum::<f32>();
    let kinds: Vec<f32> = (0..KINDS.len()).map(add).collect();
    let most = kinds.iter().copied().fold(f32::MIN, f32::max);
    let total: f32 = kinds.iter().map(|k| (k - most).exp()).sum();
    let kind = kinds.iter().position(|k| *k == most).filter(|_| 1.0 / total >= CERTAIN);
    Verdict { sign: 1.0 / (1.0 + (-logit).exp()), kind }
}

pub struct Batch {
    pixels: Vec<f32>,
    /// 1 for a sign, -1 for something else.
    signs: Vec<f32>,
    kinds: Vec<Option<Kind>>,
}

impl Learner for Judge {
    type Batch = Batch;
    const BATCH: usize = 64;

    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        let count = batch.signs.len();
        let input = Tensor::from_data(TensorData::new(batch.pixels, [count, 3, SIDE, SIDE]), device);
        let signs = Tensor::<2>::from_data(TensorData::new(batch.signs, [count, 1]), device);
        let mut said = vec![0.0f32; count * KINDS.len()];
        for (i, kind) in batch.kinds.iter().enumerate() {
            if let Some(kind) = kind {
                said[i * KINDS.len() + kind] = 1.0;
            }
        }
        let known = batch.kinds.iter().flatten().count().max(1) as f32;
        let said = Tensor::<2>::from_data(TensorData::new(said, [count, KINDS.len()]), device);
        let output = self.forward(input);
        let is_sign = -log_sigmoid(output.clone().slice([0..count, 0..1]) * signs).mean();
        let kinds = log_softmax(output.slice([0..count, 1..1 + KINDS.len()]), 1);
        is_sign - (kinds * said).sum() * (KIND_WEIGHT / known)
    }
}

pub fn train(drives: &[Drive], signs: &Path, start: Option<&Path>, output: &Path, time: Duration) -> Result<()> {
    let mut crops = Crops::default();
    for drive in drives {
        drive.crops(&mut crops)?;
    }
    let Crops { signs: real, others, faint } = crops;
    println!("{} views of real signs, {} of look-alikes, {} faint", real.len(), others.len(), faint.len());
    ensure!(!real.is_empty() && !others.is_empty() && !faint.is_empty(), "review some finds first");
    let scenery: Backgrounds = backgrounds(drives, 0.25)?;
    let mut painter = Painter::new(art::load(signs)?, scenery, 4)?;
    let mut rng = Rng::with_seed(6);
    // Real signs by kind, those of unknown kind last, so that rare kinds come up as well.
    let mut by_kind: BTreeMap<Option<Kind>, Vec<Crop>> = BTreeMap::new();
    for (crop, kind) in real {
        by_kind.entry(kind).or_default().push(crop);
    }
    let real: Vec<_> = by_kind.into_iter().collect();
    let mut painted: Vec<(Crop, Option<Kind>)> = Vec::new();
    let next = move |size| {
        let mut batch = Batch { pixels: Vec::new(), signs: Vec::new(), kinds: Vec::new() };
        for i in 0..size {
            if i % 4 > 1 {
                let group = if i % 4 == 2 { &others } else { &faint };
                batch.pixels.extend(group[rng.usize(..group.len())].varied(true, &mut rng));
                batch.signs.push(-1.0);
                batch.kinds.push(None);
                continue;
            }
            batch.signs.push(1.0);
            if i % 4 == 0 {
                let (kind, crops) = &real[rng.usize(..real.len())];
                batch.pixels.extend(crops[rng.usize(..crops.len())].varied(false, &mut rng));
                batch.kinds.push(*kind);
                continue;
            }
            while painted.is_empty() {
                let scene = painter.scene();
                let image = scene.to_image();
                let keep = |kind: Option<Kind>, rng: &mut Rng| kind != kinds::find("direction") || rng.f32() < BOARDS;
                let signs: Vec<_> = scene.signs.iter().filter(|sign| keep(sign.kind, &mut rng)).collect();
                painted.extend(signs.iter().map(|sign| (Crop::new(&image, &sign.pixels), sign.kind)));
            }
            let (crop, kind) = painted.pop().expect("just filled");
            batch.pixels.extend(crop.varied(false, &mut rng));
            batch.kinds.push(kind);
        }
        batch
    };
    let device = Device::flex().autodiff();
    let model = match start {
        Some(path) => Judge::load(path, &device)?,
        None => Judge::new(&device),
    };
    optimise(model, next, output, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crop_has_its_box_in_the_middle() {
        // A white box on black, also at the edge of the frame.
        for x in [40u32, 0] {
            let image = RgbImage::from_fn(100, 100, |px, py| {
                let inside = (x..x + 20).contains(&px) && (40..60).contains(&py);
                image::Rgb([if inside { 255 } else { 0 }; 3])
            });
            let pixels = Crop::new(&image, &[f64::from(x), 40.0, 20.0, 20.0]).plain();
            let at = |x: usize, y: usize| pixels[y * SIDE + x];
            assert!(at(24, 24) > 1.0, "white middle");
            assert!(at(24, 2) < 0.0 && at(45, 24) < 0.0, "black around");
        }
    }

    #[test]
    fn agreement_counts() {
        let view = |sign: f32, sure: f32| {
            let mut kinds = vec![((1.0 - sure) / (KINDS.len() - 1) as f32).ln(); KINDS.len()];
            kinds[3] = sure.ln();
            Opinion { clarity: 1.0, sign, kinds }
        };
        assert!(verdict(&[view(1.0, 0.4), view(1.0, 0.4)]).sign > verdict(&[view(1.0, 0.4)]).sign);
        assert!(verdict(&[view(-1.0, 0.4), view(-1.0, 0.4)]).sign < verdict(&[view(-1.0, 0.4)]).sign);
        // From afar it doesn't look like a sign, but up close it does.
        let far = Opinion { clarity: 0.1, ..view(-3.0, 0.4) };
        assert!(verdict(&[far, view(3.0, 0.4)]).sign > 0.9);
        // One view leaves the kind open, four of the same settle it, and blurred ones don't undo that.
        assert_eq!(verdict(&[view(1.0, 0.4)]).kind, None);
        assert_eq!(verdict(&[0; 4].map(|_| view(1.0, 0.4))).kind, Some(3));
        let blurred = || view(1.0, 1.0 / KINDS.len() as f32);
        assert_eq!(verdict(&[blurred(), blurred(), blurred(), view(1.0, 0.95)]).kind, Some(3));
    }
}
