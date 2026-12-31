use super::*;
use crate::roadwork::{Crew, HIGH, Scene, WIDE};
use crate::train::{Learner, optimise};
use burn::tensor::activation::log_softmax;
use std::time::Duration;

/// Weight of a painted place against an empty one. There are far fewer.
const PAINTED: f32 = 5.0;

pub struct Batch {
    size: usize,
    pixels: Vec<f32>,
    /// Weight of the right answer at each place, 0 elsewhere.
    truth: Vec<f32>,
    total: f32,
}

impl Batch {
    fn new(scenes: &[Scene]) -> Self {
        const CELLS: usize = HIGH / COARSE * (WIDE / COARSE);
        let kinds = Paint::ALL.len();
        let mut batch = Self {
            size: scenes.len(),
            pixels: Vec::with_capacity(scenes.len() * 3 * HIGH * WIDE),
            truth: vec![0.0; scenes.len() * kinds * CELLS],
            total: 0.0,
        };
        for (i, scene) in scenes.iter().enumerate() {
            for channel in 0..3 {
                batch.pixels.extend(scene.pixels.iter().map(|p| normal(p[channel])));
            }
            for cell in 0..CELLS {
                let (row, column) = (cell / (WIDE / COARSE) * COARSE, cell % (WIDE / COARSE) * COARSE);
                let here = [0, 1, WIDE, WIDE + 1].map(|d| scene.paint[row * WIDE + column + d]);
                if here.contains(&None) {
                    continue;
                }
                // Thin lines fill just a part of a cell.
                let painted = here.iter().flatten().filter(|p| **p != Paint::Nothing);
                let (kind, weight) = match (painted.clone().next(), painted.count()) {
                    (Some(kind), 2..) => (*kind, PAINTED),
                    (Some(_), _) => continue,
                    (None, _) => (Paint::Nothing, 1.0),
                };
                batch.truth[(i * kinds + kind as usize) * CELLS + cell] = weight;
                batch.total += weight;
            }
        }
        batch
    }
}

impl Learner for Reader {
    type Batch = Batch;
    const BATCH: usize = 16;

    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        let input = TensorData::new(batch.pixels, [batch.size, 3, HIGH, WIDE]);
        let truth = TensorData::new(batch.truth, [batch.size, Paint::ALL.len(), HIGH / COARSE, WIDE / COARSE]);
        let output = log_softmax(self.forward(Tensor::from_data(input, device)), 1);
        (output * Tensor::from_data(truth, device)).sum() / -batch.total.max(1.0)
    }
}

pub fn train(mut crew: Crew, start: Option<&Path>, output: &Path, time: Duration, learning_rate: f64) -> Result<()> {
    let device = Device::flex().autodiff();
    let model = match start {
        Some(path) => Reader::load(path, &device)?,
        None => Reader::new(&device),
    };
    let next = move |size| Batch::new(&(0..size).map(|_| crew.scene()).collect::<Vec<_>>());
    optimise(model, next, output, time, learning_rate)
}
