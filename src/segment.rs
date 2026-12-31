//! Semantic segmentation for the calibrated front camera. One logit per class
//! per 2 × 2 pixels. The palette is shared by labels, PNGs and the browser.
use anyhow::Result;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Tensor, TensorData};
use image::RgbImage;

use crate::camera;
use crate::model::{Block, double};

mod dino;
mod thin;
pub use dino::Dino;

/// Class index is part of the model format. Append new classes at the end.
pub const PALETTE: [(&str, u32); 21] = [
    ("Road", 0x434d6c),
    ("Sky", 0x92c5ec),
    ("Trees", 0x21745b),
    ("Verge", 0x85c553),
    ("Building", 0xab92bf),
    ("Fence", 0x786394),
    ("Low wall", 0xff8150),
    ("Sidewalk", 0xad86fa),
    ("Curb", 0xffcf53),
    ("Parking area", 0x5279a1),
    ("Road paint", 0xf5f5e8),
    ("Poles", 0x32e9e3),
    ("Fixtures", 0x372d51),
    ("Sign backs", 0x946b53),
    ("Signs", 0xff4f88),
    ("Vehicles", 0x407dff),
    ("Bollards", 0xff493b),
    ("Manhole", 0x252d43),
    ("Pylon", 0x4d426b),
    ("Camera car", 0x171f33),
    ("Guardrail", 0xd59336),
];
const CLASSES: usize = PALETTE.len();
pub(crate) const ROAD: u8 = 0;
const SKY: u8 = 1;
pub(crate) const VERGE: u8 = 3;
pub(crate) const WALL: u8 = 6;
pub(crate) const SIDEWALK: u8 = 7;
pub(crate) const CURB: u8 = 8;
pub(crate) const PARKING: u8 = 9;
pub(crate) const PAINT: u8 = 10;
pub(crate) const POLE: u8 = 11;
const FIXTURE: u8 = 12;
pub(crate) const SIGN: u8 = 14;
pub(crate) const VEHICLE: u8 = 15;
pub(crate) const BOLLARD: u8 = 16;
pub(crate) const MANHOLE: u8 = 17;
pub(crate) const GUARDRAIL: u8 = 20;
// Sparse labels get more weight during training. Cap the effect of uncertain outlines.
const WEIGHT: [f32; CLASSES] = [1., 1., 1.3, 2., 2., 3., 3., 3., 5., 3., 4., 6., 6., 5., 6., 4., 7., 5., 5., 2., 3.];
const CHANNELS: usize = 8;
const W: usize = camera::SIZE.0 as usize / 2;
const H: usize = camera::SIZE.1 as usize / 2;

const WIDTHS: [usize; 5] = [16, 24, 40, 64, 96];
const DETAIL: usize = CHANNELS + 24;
const HIDDEN: usize = 96;
const DESCRIPTOR: usize = DETAIL + WIDTHS[0] + WIDTHS[1] + WIDTHS[2] + WIDTHS[3] + WIDTHS[4];

#[derive(Module, Debug)]
struct Encoder {
    stem: Block,
    down: Vec<Vec<Block>>,
    up: Vec<Vec<Block>>,
    out: Conv2d,
}

impl Encoder {
    fn new(device: &Device) -> Self {
        // Normalise across channels together: training crops may be almost all sky.
        let block = |a, b, k, s| Block::with_groups(a, b, k, s, 1, device);
        Self {
            stem: block(CHANNELS, WIDTHS[0], 3, 1),
            down: WIDTHS.windows(2).map(|w| vec![block(w[0], w[1], 3, 2), block(w[1], w[1], 3, 1)]).collect(),
            up: WIDTHS.windows(2).rev().map(|w| vec![block(w[1], w[0], 1, 1), block(w[0], w[0], 3, 1)]).collect(),
            out: Conv2dConfig::new([WIDTHS[0], CLASSES], [1, 1]).init(device),
        }
    }

    fn levels(&self, x: Tensor<4>) -> Vec<Tensor<4>> {
        let mut x = self.stem.forward(x);
        let mut skip = Vec::new();
        for layer in &self.down {
            skip.push(x.clone());
            x = layer[1].forward(layer[0].forward(x));
        }
        let mut features = vec![x.clone()];
        for (layer, fine) in self.up.iter().zip(skip.into_iter().rev()) {
            x = layer[1].forward(double(layer[0].forward(x)) + fine);
            features.push(x.clone());
        }
        features
    }

    fn encode(&self, pixels: &[Pixel], device: &Device) -> Pyramid {
        let mut input = Vec::new();
        features(&mut input, pixels, W);
        let tensor = Tensor::from_data(TensorData::new(input.clone(), [1, CHANNELS, H, W]), device);
        let levels = self
            .levels(tensor)
            .into_iter()
            .rev()
            .map(|x| x.permute([0, 2, 3, 1]).into_data().try_to_vec::<f32>().expect("float features"))
            .collect();
        Pyramid { input, levels }
    }
}

/// Frozen full-frame features. Cache the grids once, sample only the pixels
/// requested by a batch. Expanding every grid to full resolution would not fit.
struct Pyramid<T = f32> {
    input: Vec<T>,
    levels: Vec<Vec<T>>,
}

impl<T: Copy + Into<f32>> Pyramid<T> {
    fn describe(&self, i: usize, row: &mut [f32]) {
        for (c, v) in row[..CHANNELS].iter_mut().enumerate() {
            *v = self.input[c * W * H + i].into();
        }
        let (x, y) = (i % W, i / W);
        for (k, r) in [3, 12].into_iter().enumerate() {
            let neighbours = [
                y * W + x.saturating_sub(r),
                y * W + (x + r).min(W - 1),
                y.saturating_sub(r) * W + x,
                (y + r).min(H - 1) * W + x,
            ];
            for (j, near) in neighbours.into_iter().enumerate() {
                row[CHANNELS + k * 4 + j] = self.input[near].into() - row[0];
            }
        }
        // Unlike a single strong edge, posts stand out on both sides
        // and persist across rows. Sample both polarities and widths.
        for (k, radius) in [1, 2, 4, 8].into_iter().enumerate() {
            let left = x.saturating_sub(radius);
            let right = (x + radius).min(W - 1);
            let mut a = 0.;
            let mut b = 0.;
            let mut dark = 0.;
            let mut bright = 0.;
            // A faint pole persists much farther vertically than a spot.
            // Bound each vote so one high-contrast row cannot dominate.
            for dy in [-32, -24, -16, -8, -4, 0, 4, 8, 16, 24, 32] {
                let start = y.saturating_add_signed(dy).min(H - 1) * W;
                let centre = self.input[start + x].into();
                let l = self.input[start + left].into() - centre;
                let r = self.input[start + right].into() - centre;
                if dy.abs() <= 8 {
                    a += l;
                    b += r;
                }
                dark += l.min(r).clamp(0., 0.25);
                bright += (-l).min(-r).clamp(0., 0.25);
            }
            row[CHANNELS + 8 + k] = a * 0.2;
            row[CHANNELS + 12 + k] = b * 0.2;
            row[CHANNELS + 16 + k] = dark;
            row[CHANNELS + 20 + k] = bright;
        }
        let mut at = DETAIL;
        for (level, (&channels, data)) in WIDTHS.iter().zip(&self.levels).enumerate() {
            interpolate(data, &mut row[at..at + channels], i, level);
            at += channels;
        }
    }
}

// Channels are contiguous at each location. Align pixel centres, clamping
// to the first and last patch near the image boundary.
fn interpolate<T: Copy + Into<f32>>(data: &[T], row: &mut [f32], i: usize, level: usize) {
    let w = W >> level;
    let h = H >> level;
    let position = |coord: usize, size: usize| {
        let f = ((coord as f32 + 0.5) / (1 << level) as f32 - 0.5).max(0.);
        let a = f as usize;
        (a, (a + 1).min(size - 1), f - a as f32)
    };
    let (x0, x1, u) = position(i % W, w);
    let (y0, y1, v) = position(i / W, h);
    let channels = row.len();
    let get = |x, y| {
        let start: usize = (y * w + x) * channels;
        &data[start..start + channels]
    };
    let (a, b, c, d) = (get(x0, y0), get(x1, y0), get(x0, y1), get(x1, y1));
    for k in 0..channels {
        row[k] = ((1. - u) * a[k].into() + u * b[k].into()) * (1. - v) + ((1. - u) * c[k].into() + u * d[k].into()) * v;
    }
}

#[derive(Module, Debug)]
struct Head {
    local: Linear,
    context: Linear,
    b: Linear,
    out: Linear,
    dropout: Dropout,
    feature_dropout: Dropout,
}

impl Head {
    fn new(device: &Device) -> Self {
        Self {
            local: LinearConfig::new(DESCRIPTOR, HIDDEN).init(device),
            context: LinearConfig::new(dino::FEATURES, HIDDEN).with_bias(false).init(device),
            b: LinearConfig::new(HIDDEN, 64).init(device),
            out: LinearConfig::new(64, CLASSES).init(device),
            dropout: DropoutConfig::new(0.1).init(),
            feature_dropout: DropoutConfig::new(0.4).init(),
        }
    }

    fn project(&self, context: Tensor<2>) -> Tensor<2> {
        self.context.forward(self.feature_dropout.forward(context)) * 0.12
    }

    fn forward(&self, local: Tensor<2>, projected: Tensor<2>) -> Tensor<2> {
        let x = self.local.forward(local) + projected;
        let x = self.dropout.forward(relu(x));
        self.out.forward(relu(self.b.forward(x)))
    }
}

#[derive(Module, Debug)]
pub struct Segmenter {
    encoder: Encoder,
    head: Head,
}

impl Segmenter {
    pub fn new(device: &Device) -> Self {
        Self { encoder: Encoder::new(device), head: Head::new(device) }
    }

    /// Return palette indices, one per source pixel, in row-major order.
    pub fn segment(&self, image: &RgbImage, dino: &Dino, device: &Device) -> Result<Vec<u8>> {
        camera::check_size(image.dimensions())?;
        // A linear projection commutes with bilinear interpolation. Run it
        // once per patch instead of 256 times for each of its grid samples.
        let patches = TensorData::new(dino.encode(image), [dino::PATCHES, dino::FEATURES]);
        let context =
            self.head.project(Tensor::from_data(patches, device)).into_data().try_to_vec::<f32>().expect("context");
        let pixels = sample(image, W, H, |x, y| (x * 2, y * 2), |rgb| rgb);
        let pyramid = self.encoder.encode(&pixels, device);
        // Partially compensate for rare-class sampling so thin predictions
        // do not spread across adjacent road and sky.
        let correction: [f32; CLASSES] = std::array::from_fn(|i| {
            let factor = match i as u8 {
                POLE => 0.2,
                BOLLARD => 0.7,
                _ => 0.3,
            };
            factor * WEIGHT[i].ln()
        });
        let mut scores = vec![0.; W * H * CLASSES];
        // Process strips so the browser does not need a second full feature map.
        const STRIP: usize = W * 16;
        for start in (0..W * H).step_by(STRIP) {
            let mut points = vec![0.; STRIP * DESCRIPTOR];
            for (i, row) in points.as_chunks_mut::<DESCRIPTOR>().0.iter_mut().enumerate() {
                pyramid.describe(start + i, row);
            }
            let input = Tensor::from_data(TensorData::new(points, [STRIP, DESCRIPTOR]), device);
            let mut projected = vec![0.; STRIP * HIDDEN];
            for (i, row) in projected.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
                interpolate(&context, row, start + i, dino::LEVEL);
            }
            let hints = Tensor::from_data(TensorData::new(projected, [STRIP, HIDDEN]), device);
            let output = self.head.forward(input, hints).into_data().try_to_vec::<f32>().expect("float logits");
            for (i, row) in output.as_chunks::<CLASSES>().0.iter().enumerate() {
                for (c, &value) in row.iter().enumerate() {
                    scores[c * W * H + start + i] = value - correction[c];
                }
            }
        }
        thin::align(&mut scores, W, H);
        let labels = decode(&scores, W, H);
        let edges = smooth(image, &refine(image, &labels));
        Ok(thin::finish(image, &smooth(image, &sky_poles(image, &edges))))
    }
}

struct Pixel {
    rgb: [f32; 3],
    x: usize,
    y: usize,
}

fn sample(
    image: &RgbImage,
    width: usize,
    height: usize,
    position: impl Fn(usize, usize) -> (usize, usize),
    colour: impl Fn([f32; 3]) -> [f32; 3],
) -> Vec<Pixel> {
    (0..width * height)
        .map(|i| {
            let (x, y) = position(i % width, i / width);
            let mut rgb = [0.; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = image.get_pixel((x + dx) as u32, (y + dy) as u32);
                for c in 0..3 {
                    rgb[c] += f32::from(p[c]) * 0.25;
                }
            }
            Pixel { rgb: colour(rgb), x, y }
        })
        .collect()
}

// Give the first layer luminance, colour differences, camera position and
// local contrast. The last three channels help distinguish narrow posts.
fn features(input: &mut Vec<f32>, pixels: &[Pixel], width: usize) {
    let n = pixels.len();
    let start = input.len();
    input.resize(start + n * CHANNELS, 0.);
    let out = &mut input[start..];
    for (i, p) in pixels.iter().enumerate() {
        let [r, g, b] = p.rgb;
        out[i] = (r + 2. * g + b - 440.) / 220.;
        out[n + i] = (r - g) / 32.;
        out[2 * n + i] = (b - g) / 32.;
        out[3 * n + i] = (p.x as f32 / W as f32 - 1.).abs() * 2. - 1.;
        out[4 * n + i] = (p.y as f32 / H as f32 - 1.) * 2.;
    }
    for i in width..n - width {
        if i % width == 0 || i % width == width - 1 {
            continue;
        }
        out[5 * n + i] = (out[i + 1] - out[i - 1]) * 2.;
        out[6 * n + i] = (out[i + width] - out[i - width]) * 2.;
        out[7 * n + i] = 4. * out[i] - out[i - 1] - out[i + 1] - out[i - width] - out[i + width];
    }
}

/// At each source pixel centre the nearest grid sample has weight 3/4
/// along that axis and its outer neighbour has weight 1/4.
fn neighbour(pixel: usize, size: usize) -> usize {
    let cell = pixel / 2;
    if pixel.is_multiple_of(2) { cell.saturating_sub(1) } else { (cell + 1).min(size - 1) }
}

/// Move coarse boundaries towards edges in the original image. Only sample
/// around a possible transition. Weights fall with colour and spatial distance,
/// so pixels across a kerb or a narrow post have little influence.
fn refine(image: &RgbImage, labels: &[u8]) -> Vec<u8> {
    const R: usize = 12;
    const SCALE: u32 = 3 * 16 * 16;
    let w = image.width() as usize;
    let h = image.height() as usize;
    let rgb = image.as_raw().as_chunks::<3>().0;
    let mut result = labels.to_vec();
    for y in R..h - R {
        for x in R..w - R {
            let i = y * w + x;
            let class = labels[i];
            if [1, 4, 8, R]
                .into_iter()
                .all(|d| [i - d, i + d, i - w * d, i + w * d].into_iter().all(|k| labels[k] == class))
            {
                continue;
            }
            let mut votes = [0u32; CLASSES];
            votes[class as usize] = 512;
            for v in (y - R..=y + R).step_by(2) {
                let dy = y.abs_diff(v).pow(2);
                for u in (x - R..=x + R).step_by(2) {
                    let j = v * w + u;
                    let diff: u32 = (0..3).map(|c| u32::from(rgb[i][c].abs_diff(rgb[j][c])).pow(2)).sum();
                    let colour = 512 * SCALE / (SCALE + diff);
                    let space = (x.abs_diff(u).pow(2) + dy) as u32;
                    votes[labels[j] as usize] += colour * colour / 512 * 50 / (50 + space);
                }
            }
            result[i] = votes.iter().enumerate().max_by_key(|(_, votes)| *votes).unwrap().0 as u8;
        }
    }
    result
}

/// Recover thin shafts that disappear on the half-resolution grid. Require a
/// vertical contrast against open sky and an independent prediction nearby.
/// Read the original mask throughout so a new pixel cannot seed another pole.
fn sky_poles(image: &RgbImage, labels: &[u8]) -> Vec<u8> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let rgb = image.as_raw().as_chunks::<3>().0;
    let light = |i: usize| {
        let [r, g, b] = rgb[i].map(i32::from);
        (r + 2 * g + b) / 4
    };
    let contrast = |i: usize| {
        let a = light(i - 10);
        let b = light(i + 10);
        a.abs_diff(b) <= 10 && light(i).abs_diff((a + b) / 2) >= 4
    };
    let mut result = labels.to_vec();
    for y in 0..h {
        for x in 12..w - 12 {
            let i = y * w + x;
            if labels[i] != SKY || labels[i - 12] != SKY || labels[i + 12] != SKY || !contrast(i) {
                continue;
            }
            let nearby = (y.saturating_sub(12)..=(y + 12).min(h - 1)).step_by(3);
            if nearby.filter(|v| contrast(v * w + x)).count() < 6 {
                continue;
            }
            let mut column = (y.saturating_sub(64)..=(y + 64).min(h - 1)).step_by(3);
            if column.any(|v| labels[v * w + x - 4..=v * w + x + 4].iter().any(|&p| matches!(p, POLE | FIXTURE))) {
                result[i] = POLE;
            }
        }
    }
    result
}

/// Suppress speckles while keeping narrow objects with a visible colour edge.
/// Count votes in a 7 × 7 neighbourhood, downweighting dissimilar pixels.
fn smooth(image: &RgbImage, labels: &[u8]) -> Vec<u8> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let rgb = image.as_raw().as_chunks::<3>().0;
    let mut result = labels.to_vec();
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let i = y * w + x;
            let class = labels[i];
            if [1, 2, 3, w, 2 * w, 3 * w].iter().all(|d| labels[i - d] == class && labels[i + d] == class) {
                continue;
            }
            let mut votes = [0u32; CLASSES];
            votes[class as usize] = 2 * 256;
            for v in y - 3..=y + 3 {
                for j in v * w + x - 3..=v * w + x + 3 {
                    let difference = (0..3).map(|c| u32::from(rgb[i][c].abs_diff(rgb[j][c]))).sum::<u32>();
                    votes[labels[j] as usize] += 256 * 900 / (900 + difference * difference);
                }
            }
            result[i] = votes.iter().enumerate().max_by_key(|(_, votes)| *votes).unwrap().0 as u8;
        }
    }
    result
}

/// Interpolate the logits at the full-resolution pixel centres before argmax.
fn decode(scores: &[f32], width: usize, height: usize) -> Vec<u8> {
    let n = width * height;
    let mut labels = vec![0; n * 4];
    let mut best = vec![f32::NEG_INFINITY; n * 4];
    for (class, plane) in scores.chunks_exact(n).enumerate() {
        for y in 0..height * 2 {
            let a = y / 2 * width;
            let b = neighbour(y, height) * width;
            for x in 0..width * 2 {
                let c = x / 2;
                let d = neighbour(x, width);
                let score = 9. * plane[a + c] + 3. * (plane[a + d] + plane[b + c]) + plane[b + d];
                let i = y * width * 2 + x;
                if score > best[i] {
                    best[i] = score;
                    labels[i] = class as u8;
                }
            }
        }
    }
    labels
}

#[cfg(not(target_arch = "wasm32"))]
mod training;
#[cfg(not(target_arch = "wasm32"))]
pub use training::{evaluate, predict, predict_labels, train, train_encoder};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_and_browser_can_project_in_either_order() {
        let device = Device::flex();
        let head = Head::new(&device);
        let n = dino::PATCHES;
        let context: Vec<_> = (0..n * dino::FEATURES).map(|i| (i % 59) as f32 * 0.02).collect();
        let project = |data: &[f32]| {
            let shape = [data.len() / dino::FEATURES, dino::FEATURES];
            let tensor = Tensor::from_data(TensorData::new(data.to_vec(), shape), &device);
            head.project(tensor).into_data().try_to_vec::<f32>().unwrap()
        };
        let projected = project(&context);
        for i in [0, W - 1, 123 * W + 7, 219 * W + 341, W * H - 1] {
            let mut local = [0.; dino::FEATURES];
            let mut expected = [0.; HIDDEN];
            interpolate(&context, &mut local, i, dino::LEVEL);
            interpolate(&projected, &mut expected, i, dino::LEVEL);
            for (a, b) in project(&local).iter().zip(expected) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn sky_contrast_only_extends_nearby_predictions() {
        let image = RgbImage::from_fn(64, 180, |x, _| image::Rgb([if x == 25 || x == 44 { 160 } else { 180 }; 3]));
        let mut labels = vec![SKY; 64 * 180];
        for y in 5..16 {
            labels[y * 64 + 25] = FIXTURE;
        }
        labels[40 * 64 + 25] = 14;
        let result = sky_poles(&image, &labels);
        assert_eq!(result[34 * 64 + 25], POLE);
        assert_eq!(result[34 * 64 + 44], SKY);
        assert_eq!(result[40 * 64 + 25], 14);
        assert_eq!(result[122 * 64 + 25], SKY);
    }

    #[test]
    fn refinement_follows_the_photo_when_the_mask_edge_is_offset() {
        let image = RgbImage::from_fn(64, 48, |x, _| image::Rgb([if x < 32 { 0 } else { 255 }; 3]));
        let labels: Vec<_> = (0..64 * 48).map(|i| u8::from(i % 64 >= 34)).collect();
        let output = refine(&image, &labels);
        let middle = 24 * 64;
        assert_eq!(output[middle + 30..middle + 36], [0, 0, 1, 1, 1, 1]);
        assert_eq!(&output[..64], &labels[..64]);
    }

    #[test]
    fn smoothing_drops_a_speckle_but_keeps_a_high_contrast_pole() {
        let image = RgbImage::from_fn(15, 11, |x, _| image::Rgb([if x == 4 { 255 } else { 0 }; 3]));
        let mut labels = vec![0; 15 * 11];
        for row in labels.as_chunks_mut::<15>().0 {
            row[4] = 11;
        }
        labels[5 * 15 + 10] = 11;
        let mask = smooth(&image, &labels);
        assert_eq!(mask[5 * 15 + 4], 11);
        assert_eq!(mask[5 * 15 + 10], 0);
    }

    #[test]
    fn interpolate_before_classifying_and_clamp_borders() {
        // Class 1 wins only at the left edge. A 25% contribution from the
        // strong right-hand score already flips the second pixel to class 0.
        assert_eq!(decode(&[0., 5., 1., 0.], 2, 1), [1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(decode(&[0., 0., 1., 2., -1., -1., 3., 0.], 2, 2), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn shared_grid_matches_training_pixel_coordinates() {
        let image = RgbImage::from_fn(6, 6, |x, y| image::Rgb([x as u8, y as u8, 0]));
        let pixels = sample(&image, 3, 3, |x, y| (x * 2, y * 2), |rgb| rgb);
        assert_eq!(pixels[4].rgb, [2.5, 2.5, 0.]);
        let mut input = Vec::new();
        features(&mut input, &pixels, 3);
        assert_eq!(input.len(), 9 * CHANNELS);
        assert!(input[5 * 9 + 4] > 0. && input[6 * 9 + 4] > 0.);
        assert!(input[7 * 9 + 4].abs() < 1e-5);
    }

    #[test]
    fn both_stages_have_the_same_number_of_classes() {
        let device = Device::flex();
        let net = Segmenter::new(&device);
        let levels = net.encoder.levels(Tensor::zeros([1, CHANNELS, 32, 32], &device));
        for (i, level) in levels.iter().rev().enumerate() {
            assert_eq!(level.dims(), [1, WIDTHS[i], 32 >> i, 32 >> i]);
        }
        assert_eq!(net.encoder.out.forward(levels.last().unwrap().clone()).dims(), [1, CLASSES, 32, 32]);
        assert_eq!(
            net.head
                .forward(
                    Tensor::zeros([6, DESCRIPTOR], &device),
                    net.head.project(Tensor::zeros([6, dino::FEATURES], &device))
                )
                .dims(),
            [6, CLASSES]
        );
    }
}
