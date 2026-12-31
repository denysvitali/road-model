//! Single-frame inference for the Pages worker. Model records travel inside the wasm.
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
mod roadside;
mod scene;
mod segment;

use burn::module::Module;
use burn::store::ModuleRecord;
use burn::tensor::{Bytes, Device};

use judge::Judge;
use model::Finder;
use paint::Reader;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Detector {
    finder: Finder,
    judge: Judge,
    paint: Reader,
    segmenter: segment::Segmenter,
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
            segmenter: segment::Segmenter::new(&device).load_record(record(include_bytes!("../data/segment.model"))?),
        })
    }

    pub fn palette(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&segment::PALETTE)?)
    }

    pub fn segment(&self, jpeg: &[u8]) -> Result<Vec<u8>, JsError> {
        let image = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8();
        self.segmenter.segment(&image, &Device::flex()).map_err(|e| JsError::new(&e.to_string()))
    }

    pub fn detect(&self, jpeg: &[u8]) -> Result<String, JsError> {
        let image = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8();
        let scene =
            scene::extract(&image, &self.finder, &self.judge, &self.paint).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(serde_json::to_string(&scene)?)
    }
}
