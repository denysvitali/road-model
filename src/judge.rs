//! The judge: a second small network that looks closely at every view of one candidate and says
//! whether it is a sign, what it says and where exactly it is. The finder may then be generous.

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
use crate::camera;
use crate::kinds::{self, KINDS, Kind};
use crate::locate::PixelBox;
use crate::model::{Block, normal};
use crate::synth::{Backgrounds, Painter};
use crate::train::{Drive, Learner, backgrounds, optimise};

/// Side of the picture the network sees, pixels.
const SIDE: usize = 64;
/// How much of the surroundings it sees: side of the picture over the larger side of the box.
const VIEW: f32 = 1.6;
/// The same for stored crops, which leave room to shift and zoom.
const STORED_VIEW: f32 = 2.2;
const STORED: usize = 96;
/// From this size on a sign shows all it has, pixels.
const CLEAR: f32 = 40.0;
/// Below this a sign's kind stays open.
const CERTAIN: f32 = 0.5;
/// Of telling signs apart in the loss, next to telling them from other things.
const KIND_WEIGHT: f32 = 1.0;
/// Of the exact place in the loss.
const PLACE_WEIGHT: f32 = 2.0;
/// How much each view adds to what a sign says. Less than 1, because views of one sign are alike.
const VIEW_WEIGHT: f32 = 0.7;
/// Share of painted direction boards to keep. There are so many that all blue signs look like one.
const BOARDS: f32 = 0.15;
/// Share of the real signs in training that are of no kind we know.
const OTHER: f32 = 0.1;

/// A candidate and what is around it, enlarged or shrunk to one size.
pub struct Crop {
    image: RgbImage,
    /// What it is a crop of.
    pixels: PixelBox,
    /// Its middle, and the larger side of the box as whole pixels allow, in pixels of the frame.
    middle: [f64; 2],
    side: f64,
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
        // As cut, which is a bit off.
        let middle =
            [left, top].map(|from| if inside { from.floor() } else { from } + side.ceil() / 2.0).map(f64::from);
        let cut = f64::from(side.ceil() / STORED_VIEW);
        Self {
            image,
            pixels: [*x, *y, *w, *h],
            middle,
            side: cut,
            clarity: (w.max(*h) as f32 / CLEAR).min(1.0).powi(2),
        }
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
    /// Also where the sign then is: its middle from the picture's, and the logarithms of its width
    /// and height. In larger sides of the box that this picture is made for.
    fn varied(&self, mirror: bool, rng: &mut Rng) -> (Vec<f32>, [f32; 4]) {
        let mut around = |by: f32| (rng.f32() * 2.0 - 1.0) * by;
        let (zoom, shift) = (1.0 + around(0.3), [around(0.18), around(0.18)]);
        let gain = [0; 3].map(|_| 1.0 + around(0.08));
        let (exposure, gamma) = (1.0 + around(0.3), 1.0 + around(0.3));
        let [x, y, w, h] = self.pixels;
        let off = |k: usize, middle: f64| (((middle - self.middle[k]) / self.side) as f32 - shift[k]) / zoom;
        let size = |side: f64| ((side / self.side) as f32 / zoom).ln();
        let place = [off(0, x + w / 2.0), off(1, y + h / 2.0), size(w), size(h)];
        let tone = |c: usize, v: f32| (v * gain[c] * exposure).clamp(0.0, 1.0).powf(gamma);
        let pixels = self.pixels(zoom, shift, mirror && rng.bool(), tone);
        (pixels, place)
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

/// Channels that tell the place.
const NARROW: usize = 16;

#[derive(Module, Debug)]
pub struct Judge {
    blocks: Vec<Block>,
    out: Linear,
    /// For the place, which needs to know what is where.
    narrow: Block,
    place: Linear,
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
        Self {
            blocks,
            out: LinearConfig::new(2 * 96, 1 + KINDS.len()).init(device),
            narrow: Block::new(96, NARROW, 1, 1, device),
            place: LinearConfig::new(NARROW * (SIDE / 8).pow(2), 4).init(device),
        }
    }

    /// Per picture a logit that it is a sign, one for each kind, and the place as [`Crop::varied`] has it.
    fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = self.blocks.iter().fold(x, |x, block| block.forward(x));
        let [count, channels, height, width] = x.dims();
        let place = self.place.forward(self.narrow.forward(x.clone()).reshape([count, NARROW * height * width]));
        let x = x.reshape([count, channels, height * width]);
        let (mean, most) = (x.clone().mean_dim(2), x.max_dim(2));
        let says = self.out.forward(Tensor::cat(vec![mean, most], 1).reshape([count, 2 * channels]));
        Tensor::cat(vec![says, place], 1)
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
        let signs = output.clone().slice([0..crops.len(), 0..1]).into_data().iter::<f32>().collect::<Vec<_>>();
        let places = output.slice([0..crops.len(), 1 + KINDS.len()..5 + KINDS.len()]);
        let places: Vec<f64> = places.into_data().iter::<f64>().collect();
        let opinion = |(i, crop): (usize, &Crop)| {
            let ([x, y], side) = (crop.middle, crop.side);
            let place = &places[4 * i..4 * i + 4];
            let (cx, cy) = (x + place[0] * side, y + place[1] * side);
            let [w, h] = [place[2], place[3]].map(|size| side * size.clamp(-3.0, 1.0).exp());
            Opinion {
                pixels: inside([cx, cy], [w, h]),
                clarity: crop.clarity,
                sign: signs[i],
                kinds: kinds[i * KINDS.len()..(i + 1) * KINDS.len()].to_vec(),
            }
        };
        crops.iter().enumerate().map(opinion).collect()
    }
}

/// The part of a box around `middle` that is in the frame.
fn inside(middle: [f64; 2], size: [f64; 2]) -> PixelBox {
    let limits = [camera::SIZE.0, camera::SIZE.1].map(f64::from);
    let [(x, w), (y, h)] = [0, 1].map(|k| {
        let from = (middle[k] - size[k] / 2.0).clamp(0.0, limits[k] - 1.0);
        (from, (middle[k] + size[k] / 2.0).clamp(from + 1.0, limits[k]) - from)
    });
    [x, y, w, h]
}

/// Of one view.
#[derive(Clone)]
pub struct Opinion {
    /// Where the sign is, more exactly than the finder has it.
    pub pixels: PixelBox,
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

impl Opinion {
    /// How likely it is a sign.
    pub fn score(&self) -> f32 {
        1.0 / (1.0 + (-self.sign).exp())
    }

    /// How much two views contradict each other, from 0 to 1. A blurred one hardly can.
    pub fn against(&self, other: &Self) -> f32 {
        let shared: f32 = self.kinds.iter().zip(&other.kinds).map(|(a, b)| a.min(*b).exp()).sum();
        (1.0 - shared) * (self.clarity * other.clarity).sqrt()
    }
}

/// Several views that agree count more than one.
pub fn verdict(views: &[&Opinion]) -> Verdict {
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
    kinds: Vec<Says>,
    /// Where they are exactly, for painted signs. The boxes of others are not that good.
    places: Vec<Option<[f32; 4]>>,
}

/// What a sign in training says.
#[derive(Clone, Copy)]
enum Says {
    Kind(Kind),
    /// A person saw that it is none of the kinds.
    Other,
    /// Nobody told.
    Unknown,
}

impl Says {
    /// How sure the judge should be of each kind. For a sign that is of none it should waver between all.
    fn shares(self) -> Vec<f32> {
        match self {
            Self::Kind(kind) => (0..KINDS.len()).map(|k| f32::from(u8::from(k == kind))).collect(),
            Self::Other => vec![1.0 / KINDS.len() as f32; KINDS.len()],
            Self::Unknown => vec![0.0; KINDS.len()],
        }
    }
}

impl Learner for Judge {
    type Batch = Batch;
    const BATCH: usize = 64;

    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        let count = batch.signs.len();
        let input = Tensor::from_data(TensorData::new(batch.pixels, [count, 3, SIDE, SIDE]), device);
        let signs = Tensor::<2>::from_data(TensorData::new(batch.signs, [count, 1]), device);
        let said: Vec<f32> = batch.kinds.iter().flat_map(|kind| kind.shares()).collect();
        let placed = batch.places.iter().flatten().count().max(1) as f32;
        let care = batch.places.iter().map(|place| f32::from(u8::from(place.is_some()))).collect();
        let care = Tensor::<2>::from_data(TensorData::new(care, [count, 1]), device);
        let places: Vec<f32> = batch.places.iter().flat_map(|place| place.unwrap_or_default()).collect();
        let places = Tensor::<2>::from_data(TensorData::new(places, [count, 4]), device);
        let known = batch.kinds.iter().filter(|kind| !matches!(kind, Says::Unknown)).count().max(1) as f32;
        let said = Tensor::<2>::from_data(TensorData::new(said, [count, KINDS.len()]), device);
        let output = self.forward(input);
        let is_sign = -log_sigmoid(output.clone().slice([0..count, 0..1]) * signs).mean();
        let off = (output.clone().slice([0..count, 1 + KINDS.len()..5 + KINDS.len()]) - places).abs() * care;
        let kinds = log_softmax(output.slice([0..count, 1..1 + KINDS.len()]), 1);
        is_sign - (kinds * said).sum() * (KIND_WEIGHT / known) + off.sum() * (PLACE_WEIGHT / 4.0 / placed)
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
    // Real signs by kind, those of no kind first, so that rare kinds come up as well.
    let mut by_kind: BTreeMap<Option<Kind>, Vec<Crop>> = BTreeMap::new();
    for (crop, kind) in real {
        by_kind.entry(kind).or_default().push(crop);
    }
    let real: Vec<_> = by_kind.into_iter().collect();
    let mut painted: Vec<(Crop, Option<Kind>)> = Vec::new();
    let next = move |size| {
        let mut batch = Batch { pixels: Vec::new(), signs: Vec::new(), kinds: Vec::new(), places: Vec::new() };
        for i in 0..size {
            if i % 4 > 1 {
                let group = if i % 4 == 2 { &others } else { &faint };
                batch.pixels.extend(group[rng.usize(..group.len())].varied(true, &mut rng).0);
                batch.signs.push(-1.0);
                batch.kinds.push(Says::Unknown);
                batch.places.push(None);
                continue;
            }
            batch.signs.push(1.0);
            if i % 4 == 0 {
                // Those of no kind are many sorts in one.
                let group = if rng.f32() < OTHER { 0 } else { rng.usize(..real.len()) };
                let (kind, crops) = &real[group];
                batch.pixels.extend(crops[rng.usize(..crops.len())].varied(false, &mut rng).0);
                batch.kinds.push(kind.map_or(Says::Other, Says::Kind));
                batch.places.push(None);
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
            let (pixels, place) = crop.varied(false, &mut rng);
            batch.pixels.extend(pixels);
            batch.kinds.push(kind.map_or(Says::Unknown, Says::Kind));
            // Real signs in the background come without a kind, and their boxes aren't exact.
            batch.places.push(kind.map(|_| place));
        }
        batch
    };
    let device = Device::flex().autodiff();
    let model = match start {
        Some(path) => Judge::load(path, &device)?,
        None => Judge::new(&device),
    };
    optimise(model, next, output, time, crate::train::LEARNING_RATE)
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
            assert!(at(32, 32) > 1.0, "white middle");
            assert!(at(32, 3) < 0.0 && at(60, 32) < 0.0, "black around");
        }
    }

    #[test]
    fn a_box_stays_in_the_frame() {
        assert_eq!(inside([50.0, 40.0], [20.0, 10.0]), [40.0, 35.0, 20.0, 10.0]);
        assert_eq!(inside([1275.0, 2.0], [20.0, 10.0]), [1265.0, 0.0, 15.0, 7.0]);
        assert_eq!(inside([1290.0, 970.0], [4.0, 4.0]), [1279.0, 959.0, 1.0, 1.0]);
    }

    #[test]
    fn agreement_counts() {
        let view = |sign: f32, sure: f32| {
            let mut kinds = vec![((1.0 - sure) / (KINDS.len() - 1) as f32).ln(); KINDS.len()];
            kinds[3] = sure.ln();
            Opinion { pixels: [0.0; 4], clarity: 1.0, sign, kinds }
        };
        let all = |views: &[Opinion]| verdict(&views.iter().collect::<Vec<_>>());
        assert!(all(&[view(1.0, 0.4), view(1.0, 0.4)]).sign > all(&[view(1.0, 0.4)]).sign);
        assert!(all(&[view(-1.0, 0.4), view(-1.0, 0.4)]).sign < all(&[view(-1.0, 0.4)]).sign);
        // From afar it doesn't look like a sign, but up close it does.
        let far = Opinion { clarity: 0.1, ..view(-3.0, 0.4) };
        assert!(all(&[far, view(3.0, 0.4)]).sign > 0.9);
        // One view leaves the kind open, four of the same settle it, and blurred ones don't undo that.
        assert_eq!(all(&[view(1.0, 0.4)]).kind, None);
        assert_eq!(all(&[0; 4].map(|_| view(1.0, 0.4))).kind, Some(3));
        let blurred = || view(1.0, 1.0 / KINDS.len() as f32);
        assert_eq!(all(&[blurred(), blurred(), blurred(), view(1.0, 0.95)]).kind, Some(3));
    }
}
