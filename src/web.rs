//! Single-frame inference for the Pages worker. Model records travel inside the wasm.
#![cfg(target_arch = "wasm32")]

// Shared native modules also expose training and mapping helpers.
#[allow(dead_code)]
mod camera;
mod geometry;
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
    depth: scene::depth::Depth,
    segmenter: segment::Segmenter,
    context: Option<segment::Dino>,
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
            depth: scene::depth::Depth::new(&device).load_record(record(include_bytes!("../data/depth.model"))?),
            segmenter: segment::Segmenter::new(&device).load_record(record(include_bytes!("../data/segment.model"))?),
            context: None,
        })
    }

    pub fn palette(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&segment::PALETTE)?)
    }

    /// Loaded on demand so signs, markings and 3D keep their original download size.
    pub fn load_context(&mut self, weights: &[u8]) -> Result<(), JsError> {
        self.context = Some(segment::Dino::load(weights, &Device::flex()).map_err(|e| JsError::new(&e.to_string()))?);
        Ok(())
    }

    pub fn segment(&self, jpeg: &[u8]) -> Result<Vec<u8>, JsError> {
        let image = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8();
        let context = self.context.as_ref().ok_or_else(|| JsError::new("Missing context encoder"))?;
        self.segmenter.segment(&image, context, &Device::flex()).map_err(|e| JsError::new(&e.to_string()))
    }

    pub fn detect(&self, jpeg: &[u8], labels: &[u8]) -> Result<String, JsError> {
        let image = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8();
        let scene = scene::extract(
            &image,
            &self.finder,
            &self.judge,
            &self.paint,
            Some(&self.depth),
            (!labels.is_empty()).then_some(labels),
        )
        .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(serde_json::to_string(&scene)?)
    }
}
