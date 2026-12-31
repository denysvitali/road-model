use super::*;
use crate::art;
use crate::kinds;
use crate::synth::{Backgrounds, Painter};
use crate::train::{Drive, Learner, backgrounds, optimise};
use anyhow::ensure;
use burn::tensor::activation::log_sigmoid;
use std::collections::BTreeMap;
use std::time::Duration;

/// Of telling signs apart in the loss, next to telling them from other things.
const KIND_WEIGHT: f32 = 1.0;
/// Of the exact place in the loss.
const PLACE_WEIGHT: f32 = 2.0;
/// Share of painted direction boards to keep. There are so many that all blue signs look like one.
const BOARDS: f32 = 0.15;
/// Share of the real signs in training that are of no kind we know.
const OTHER: f32 = 0.1;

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
