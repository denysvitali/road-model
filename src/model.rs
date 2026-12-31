//! The sign finder: a small convolutional network that marks the middle of each sign and its size.

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Tensor, TensorData};
use image::RgbImage;

use crate::camera;
use crate::camera::PixelBox;

/// Pixels per output cell.
pub const CELL: usize = 4;
/// Width and height of a picture must be multiples of this.
pub const MULTIPLE: usize = 32;
/// Size that the network's zero output stands for, pixels.
const TYPICAL: f64 = 32.0;

#[derive(Module, Debug)]
pub struct Block {
    conv: Conv2d,
    norm: GroupNorm,
}

impl Block {
    pub fn new(from: usize, to: usize, kernel: usize, stride: usize, device: &Device) -> Self {
        Self::with_groups(from, to, kernel, stride, 8, device)
    }

    pub fn with_groups(from: usize, to: usize, kernel: usize, stride: usize, groups: usize, device: &Device) -> Self {
        let pad = kernel / 2;
        let conv = Conv2dConfig::new([from, to], [kernel, kernel])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
            .with_bias(false)
            .init(device);
        Self { conv, norm: GroupNormConfig::new(groups, to).init(device) }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        relu(self.norm.forward(self.conv.forward(x)))
    }
}

#[derive(Module, Debug)]
pub struct Finder {
    /// To a half and a quarter of the size.
    stem: Vec<Block>,
    /// Each halves the size once more.
    down: Vec<Vec<Block>>,
    /// From coarse to fine, to add what surrounds a cell to what is in it.
    up: Vec<Block>,
    head: Block,
    out: Conv2d,
}

impl Finder {
    pub fn new(device: &Device) -> Self {
        const WIDTHS: [usize; 4] = [32, 64, 96, 128];
        let block = |from, to, kernel, stride| Block::new(from, to, kernel, stride, device);
        let down = WIDTHS.windows(2).map(|w| vec![block(w[0], w[1], 3, 2), block(w[1], w[1], 3, 1)]).collect();
        let up = WIDTHS.windows(2).rev().map(|w| block(w[1], w[0], 1, 1)).collect();
        let mut out = Conv2dConfig::new([WIDTHS[0], 5], [1, 1]).init(device);
        // Signs are rare. Knowing that from the start saves the first steps.
        out.bias = Some(Param::from_data(TensorData::from([-4.5f32, 0.0, 0.0, 0.0, 0.0]), device));
        Self {
            stem: vec![block(3, 16, 3, 2), block(16, WIDTHS[0], 3, 2), block(WIDTHS[0], WIDTHS[0], 3, 1)],
            down,
            up,
            head: block(WIDTHS[0], WIDTHS[0], 3, 1),
            out,
        }
    }

    /// Per cell: how likely a sign's middle is (as a logit), where in the cell, log width and height.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let run = |blocks: &[Block], x| blocks.iter().fold(x, |x, b| b.forward(x));
        let mut levels = vec![run(&self.stem, x)];
        for blocks in &self.down {
            let last = levels[levels.len() - 1].clone();
            levels.push(run(blocks, last));
        }
        let mut x = levels.pop().expect("the stem's output is always there");
        for (up, finer) in self.up.iter().zip(levels.into_iter().rev()) {
            x = double(up.forward(x)) + finer;
        }
        self.out.forward(self.head.forward(x))
    }

    /// Signs with their score, best first.
    pub fn find(&self, image: &RgbImage, threshold: f32, device: &Device) -> Vec<(PixelBox, f32)> {
        let width = image.width() as usize / MULTIPLE * MULTIPLE;
        let height = image.height().min(camera::LOWEST) as usize / MULTIPLE * MULTIPLE;
        let mut data = vec![0.0; 3 * width * height];
        for (i, value) in data.iter_mut().enumerate() {
            let (channel, at) = (i / (width * height), i % (width * height));
            let pixel = image.get_pixel((at % width) as u32, (at / width) as u32);
            *value = normal(f32::from(pixel.0[channel]) / 255.0);
        }
        let input = Tensor::<4>::from_data(TensorData::new(data, [1, 3, height, width]), device);
        let output: Vec<f32> = self.forward(input).into_data().iter::<f32>().collect();
        peaks(&output, width / CELL, height / CELL, threshold)
    }
}

/// Brightness 0..=1 as the networks want it.
pub fn normal(v: f32) -> f32 {
    (v - 0.45) * 4.0
}

/// Twice as wide and high.
pub fn double(x: Tensor<4>) -> Tensor<4> {
    let [batch, channels, height, width] = x.dims();
    x.reshape([batch, channels, height, 1, width, 1]).repeat_dim(3, 2).repeat_dim(5, 2).reshape([
        batch,
        channels,
        height * 2,
        width * 2,
    ])
}

/// Cells that beat their neighbours, as boxes without duplicates.
fn peaks(output: &[f32], width: usize, height: usize, threshold: f32) -> Vec<(PixelBox, f32)> {
    let cells = width * height;
    let mut found = Vec::new();
    for at in 0..cells {
        let (x, y) = (at % width, at / width);
        let logit = output[at];
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < threshold {
            continue;
        }
        let beaten = (y.saturating_sub(1)..(y + 2).min(height))
            .flat_map(|y| (x.saturating_sub(1)..(x + 2).min(width)).map(move |x| y * width + x))
            .any(|other| output[other] > logit);
        if beaten {
            continue;
        }
        let value = |channel: usize| f64::from(output[channel * cells + at]);
        let cell = CELL as f64;
        let (cx, cy) = ((x as f64 + value(1)) * cell, (y as f64 + value(2)) * cell);
        let (w, h) = (TYPICAL * value(3).clamp(-3.0, 4.0).exp(), TYPICAL * value(4).clamp(-3.0, 4.0).exp());
        let (right, bottom) = ((cx + w / 2.0).min((width * CELL) as f64), (cy + h / 2.0).min((height * CELL) as f64));
        let (left, top) = ((cx - w / 2.0).max(0.0), (cy - h / 2.0).max(0.0));
        if right > left && bottom > top {
            found.push(([left, top, right - left, bottom - top], score));
        }
    }
    found.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<(PixelBox, f32)> = Vec::new();
    for (candidate, score) in found {
        if kept.iter().all(|(k, _)| overlap(k, &candidate) < 0.4) {
            kept.push((candidate, score));
        }
    }
    kept
}

/// Shared area over joint area.
pub fn overlap(a: &PixelBox, b: &PixelBox) -> f64 {
    let shared = shared(a, b);
    shared / (a[2] * a[3] + b[2] * b[3] - shared)
}

/// Shared area.
pub fn shared(a: &PixelBox, b: &PixelBox) -> f64 {
    let along = |i: usize| (a[i] + a[i + 2]).min(b[i] + b[i + 2]) - a[i].max(b[i]);
    along(0).max(0.0) * along(1).max(0.0)
}

#[cfg(not(target_arch = "wasm32"))]
mod training;
#[cfg(not(target_arch = "wasm32"))]
pub use training::Batch;
