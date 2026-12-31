//! Single-frame inference for the Pages worker. The three records travel inside the wasm.
#![cfg(target_arch = "wasm32")]

// Shared native modules also expose training and mapping helpers.
#[allow(dead_code)]
mod camera;
#[allow(dead_code)]
mod ground;
#[allow(dead_code)]
mod judge;
#[allow(dead_code)]
mod kinds;
mod model;
#[allow(dead_code)]
mod paint;

use burn::module::Module;
use burn::store::ModuleRecord;
use burn::tensor::{Bytes, Device};
use ground::{COLUMNS, View, place};
use judge::{Crop, Judge, verdict};
use model::{Finder, overlap};
use paint::{COARSE, Paint, Reader};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Detector {
    finder: Finder,
    judge: Judge,
    paint: Reader,
}

fn record(bytes: &[u8]) -> Result<ModuleRecord, JsError> {
    Ok(ModuleRecord::from_bytes(Bytes::from_bytes_vec(bytes.to_vec()))?)
}

#[wasm_bindgen]
impl Detector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Result<Detector, JsError> {
        let device = Device::flex();
        Ok(Self {
            finder: Finder::new(&device).load_record(record(include_bytes!("../data/finder.model"))?),
            judge: Judge::new(&device).load_record(record(include_bytes!("../data/judge.model"))?),
            paint: Reader::new(&device).load_record(record(include_bytes!("../data/paint.model"))?),
        })
    }

    pub fn detect(&self, jpeg: &[u8]) -> Result<String, JsError> {
        let image = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8();
        camera::check_size(image.dimensions()).map_err(|e| JsError::new(&e.to_string()))?;
        let device = Device::flex();
        let crops: Vec<_> =
            self.finder.find(&image, 0.15, &device).iter().map(|(pixels, _)| Crop::new(&image, pixels)).collect();
        let mut opinions = self.judge.look(&crops, &device);
        opinions.sort_by(|a, b| b.score().total_cmp(&a.score()));
        let mut signs = Vec::new();
        for opinion in opinions {
            if opinion.score() >= 0.1 && signs.iter().all(|(pixels, _, _)| overlap(pixels, &opinion.pixels) < 0.4) {
                let kind = verdict(&[&opinion]).kind.map(|i| kinds::KINDS[i]);
                signs.push((opinion.pixels, opinion.score(), kind));
            }
        }

        // Project each painted cell's corners back onto the calibrated camera image.
        let cells = self.paint.read(&View::new(&image), &device);
        let mut markings = std::collections::BTreeMap::new();
        for (i, kind) in cells.into_iter().enumerate() {
            if kind == Paint::Nothing {
                continue;
            }
            let row = i / (COLUMNS / COARSE) * COARSE;
            let col = i % (COLUMNS / COARSE) * COARSE;
            let quad = [(0, 0), (0, COARSE), (COARSE, COARSE), (COARSE, 0)].map(|(y, x)| {
                let [right, forward] = place((row + y) as f64, (col + x) as f64);
                camera::on_road(right, forward).map(|p| p.round() as i32)
            });
            markings.entry(kind.name()).or_insert_with(Vec::new).push(quad);
        }
        Ok(serde_json::json!({"signs":signs,"markings":markings}).to_string())
    }
}
