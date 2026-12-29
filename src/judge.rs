//! The judge: a second small network that looks closely at every view of one candidate and says
//! whether it is a sign. The finder may then be generous.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::store::ModuleRecord;
use burn::tensor::activation::log_sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use fastrand::Rng;
use image::RgbImage;
use image::imageops::{FilterType, crop_imm, resize};

use crate::art;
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

/// A candidate and what is around it, enlarged or shrunk to one size.
pub struct Crop(RgbImage);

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
        Self(resize(&part, STORED as u32, STORED as u32, FilterType::Triangle))
    }

    /// The middle, moved by a share of the box and zoomed, as rows of red, then green, then blue.
    fn pixels(&self, zoom: f32, shift: [f32; 2], mirror: bool, tone: impl Fn(usize, f32) -> f32) -> Vec<f32> {
        let scale = STORED as f32 / STORED_VIEW;
        let step = VIEW * zoom * scale / SIDE as f32;
        let sample = |x: f32, y: f32, c: usize| {
            let limit = STORED as f32 - 1.001;
            let (x, y) = (x.clamp(0.0, limit), y.clamp(0.0, limit));
            let (fx, fy) = (x.fract(), y.fract());
            let at = |dx: u32, dy: u32| f32::from(self.0.get_pixel(x as u32 + dx, y as u32 + dy).0[c]);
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

    fn varied(&self, rng: &mut Rng) -> Vec<f32> {
        let mut around = |by: f32| (rng.f32() * 2.0 - 1.0) * by;
        let (zoom, shift) = (1.0 + around(0.2), [around(0.12), around(0.12)]);
        let gain = [0; 3].map(|_| 1.0 + around(0.08));
        let (exposure, gamma) = (1.0 + around(0.3), 1.0 + around(0.3));
        self.pixels(zoom, shift, rng.bool(), |c, v| (v * gain[c] * exposure).clamp(0.0, 1.0).powf(gamma))
    }
}

/// What the judge learns from.
#[derive(Default)]
pub struct Crops {
    pub signs: Vec<Crop>,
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
        Self { blocks, out: LinearConfig::new(2 * 96, 1).init(device) }
    }

    /// One logit per picture.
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

    /// How sure each crop is of a sign, as a logit.
    pub fn look(&self, crops: &[Crop], device: &Device) -> Vec<f32> {
        if crops.is_empty() {
            return Vec::new();
        }
        let pixels: Vec<_> = crops.iter().flat_map(Crop::plain).collect();
        let input = Tensor::from_data(TensorData::new(pixels, [crops.len(), 3, SIDE, SIDE]), device);
        self.forward(input).into_data().iter::<f32>().collect()
    }
}

/// From the logit of each view to how likely it is a sign. Several views that agree count more.
pub fn verdict(logits: &[f32]) -> f32 {
    let mean = logits.iter().sum::<f32>() / logits.len() as f32;
    let logit = mean * (logits.len() as f32).sqrt().min(2.0);
    1.0 / (1.0 + (-logit).exp())
}

pub struct Batch {
    pixels: Vec<f32>,
    /// 1 for a sign, -1 for something else.
    signs: Vec<f32>,
}

impl Learner for Judge {
    type Batch = Batch;
    const BATCH: usize = 64;

    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        let count = batch.signs.len();
        let input = Tensor::from_data(TensorData::new(batch.pixels, [count, 3, SIDE, SIDE]), device);
        let signs = Tensor::<2>::from_data(TensorData::new(batch.signs, [count, 1]), device);
        -log_sigmoid(self.forward(input) * signs).mean()
    }
}

pub fn train(drives: &[Drive], signs: &Path, output: &Path, time: Duration) -> Result<()> {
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
    let mut painted: Vec<Crop> = Vec::new();
    let next = move |size| {
        let mut batch = Batch { pixels: Vec::new(), signs: Vec::new() };
        for i in 0..size {
            let (group, sign) = match i % 4 {
                0 => (&real, 1.0),
                1 => {
                    while painted.is_empty() {
                        let scene = painter.scene();
                        let image = scene.to_image();
                        painted.extend(scene.signs.iter().map(|b| Crop::new(&image, b)));
                    }
                    batch.pixels.extend(painted.pop().expect("just filled").varied(&mut rng));
                    batch.signs.push(1.0);
                    continue;
                }
                2 => (&others, -1.0),
                _ => (&faint, -1.0),
            };
            batch.pixels.extend(group[rng.usize(..group.len())].varied(&mut rng));
            batch.signs.push(sign);
        }
        batch
    };
    optimise(Judge::new(&Device::flex().autodiff()), next, output, time)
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
        assert!(verdict(&[1.0, 1.0, 1.0]) > verdict(&[1.0]));
        assert!(verdict(&[-1.0, -1.0]) < verdict(&[-1.0]));
        assert_eq!(verdict(&[0.0]), 0.5);
    }
}
