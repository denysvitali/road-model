//! Learn the scale of a sign face from reviewed tracks. Inference sees only
//! the single-frame detector box and predicted class.
use super::Sign;
use crate::camera::{self, PixelBox};
use crate::kinds;
use burn::module::Module;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::tensor::{Device, Tensor, TensorData};

#[cfg(not(target_arch = "wasm32"))]
mod training;
#[cfg(not(target_arch = "wasm32"))]
pub use training::train;
#[cfg(not(target_arch = "wasm32"))]
mod evaluation;
#[cfg(not(target_arch = "wasm32"))]
pub use evaluation::evaluate;

const DIM: usize = kinds::KINDS.len() + 7;

#[derive(Module, Debug)]
pub struct Depth {
    correction: Linear,
}

/// Position in image heights of the sign is proportional to the lateral
/// offset and mounting height in multiples of its physical height.
fn features([x, y, w, h]: PixelBox, kind: Option<kinds::Kind>) -> [f32; DIM] {
    let mut row = [0.; DIM];
    if let Some(i) = kind {
        row[i] = 1.;
    }
    let name = kind.map_or("", |i| kinds::KINDS[i]);
    let side = ((x + 0.5 * w - camera::CENTRE[0]) / h).abs();
    let up = (camera::CENTRE[1] - y - 0.5 * h) / h;
    let aspect = if kinds::is_fixed_shape(kind) { 0. } else { (w / h).ln() };
    let shape = [
        f64::from(kind.is_none()),
        f64::from(name.starts_with("maxspeed:")),
        f64::from(name.starts_with("warning:")),
        3. * aspect,
        2. * aspect.abs(),
        (side - 6.) / 4.,
        // High `up` identifies smaller urban signs on tall poles; do not extrapolate
        // upward for low-mounted signs (traffic-island bollards, temporary tripods).
        ((up - 1.5) / 1.5).max(0.),
    ];
    row[kinds::KINDS.len()..].copy_from_slice(&shape.map(|v| v.clamp(-2., 2.) as f32));
    row
}

fn eligible([x, y, w, h]: PixelBox, kind: Option<kinds::Kind>) -> bool {
    kind != kinds::find("direction")
        && w >= 12.
        && h >= 14.
        && x >= 1.
        && y >= 1.
        && x + w <= f64::from(camera::SIZE.0) - 1.
        && y + h <= f64::from(camera::SIZE.1) - 1.
}

impl Depth {
    pub fn new(device: &Device) -> Self {
        Self { correction: LinearConfig::new(DIM, 1).with_initializer(Initializer::Zeros).init(device) }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &std::path::Path, device: &Device) -> anyhow::Result<Self> {
        Ok(Self::new(device).try_load_record(burn::store::ModuleRecord::load(path)?)?)
    }

    // Apply before wall and stack constraints. Rescale the existing size
    // uncertainty as well. Training on motion does not eliminate it.
    pub(super) fn apply(&self, signs: &mut [Sign]) {
        let mut indices = Vec::new();
        let mut input = Vec::new();
        for (i, sign) in signs.iter().enumerate() {
            let kind = sign.kind.and_then(kinds::find);
            if sign.score >= 0.8 && eligible(sign.pixels, kind) {
                indices.push(i);
                input.extend(features(sign.pixels, kind));
            }
        }
        if indices.is_empty() {
            return;
        }
        let tensor = Tensor::<2>::from_data(TensorData::new(input, [indices.len(), DIM]), &Device::flex());
        let offsets = self.correction.forward(tensor).into_data();
        for (i, offset) in indices.into_iter().zip(offsets.iter::<f64>()) {
            let s = &mut signs[i];
            let scale = offset.clamp(-0.35, 0.35).exp();
            s.depth_error *= scale;
            s.project_at(s.centre[2] * scale);
        }
    }
}
