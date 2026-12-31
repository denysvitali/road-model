use super::*;
use crate::synth::{Placed, SIDE, Scene};
use crate::train::Learner;
use burn::tensor::activation::{log_sigmoid, sigmoid};

/// Of place and size in the loss. They count in several cells per sign, finding it in one.
const SHAPE_WEIGHT: f32 = 0.1;

impl Learner for Finder {
    type Batch = Batch;
    const BATCH: usize = 16;

    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        batch.loss(self, device)
    }
}

/// Training pictures with what the network should say about them.
pub struct Batch {
    size: usize,
    pixels: Vec<f32>,
    /// 1 at the middle of a sign, falling off around it.
    heat: Vec<f32>,
    /// 0 where nobody knows.
    care: Vec<f32>,
    /// Offset and log size, and where they count.
    shape: Vec<f32>,
    here: Vec<f32>,
    signs: usize,
}

impl Batch {
    pub fn new(scenes: &[Scene]) -> Self {
        const GRID: usize = SIDE / CELL;
        const CELLS: usize = GRID * GRID;
        let size = scenes.len();
        let mut batch = Self {
            size,
            pixels: Vec::with_capacity(size * 3 * SIDE * SIDE),
            heat: vec![0.0; size * CELLS],
            care: vec![1.0; size * CELLS],
            shape: vec![0.0; size * 4 * CELLS],
            here: vec![0.0; size * CELLS],
            signs: scenes.iter().map(|s| s.signs.len()).sum(),
        };
        for (i, scene) in scenes.iter().enumerate() {
            for channel in 0..3 {
                batch.pixels.extend(scene.pixels.iter().map(|p| normal(p[channel])));
            }
            let start = i * CELLS;
            let cells = |[x, y, w, h]: &PixelBox| {
                let range = |from: f64, len: f64| {
                    let end = ((from + len) / CELL as f64).ceil() as usize;
                    (from / CELL as f64) as usize..end.min(GRID)
                };
                let (rows, columns) = (range(*y, *h), range(*x, *w));
                rows.flat_map(move |y| columns.clone().map(move |x| (x, y)))
            };
            for unsure in &scene.unsure {
                for (x, y) in cells(unsure) {
                    batch.care[start + y * GRID + x] = 0.0;
                }
            }
            for Placed { pixels: sign, .. } in &scene.signs {
                let [left, top, width, height] = sign.map(|v| v / CELL as f64);
                let (cx, cy) = (left + width / 2.0, top + height / 2.0);
                let middle = ((cx as usize).min(GRID - 1), (cy as usize).min(GRID - 1));
                let spread = |size: f64| 2.0 * (size * 0.12).max(0.6).powi(2);
                for (x, y) in cells(sign) {
                    let at = start + y * GRID + x;
                    batch.care[at] = 1.0;
                    let (dx, dy) = (x as f64 - middle.0 as f64, y as f64 - middle.1 as f64);
                    let heat = (-(dx * dx / spread(width) + dy * dy / spread(height))).exp() as f32;
                    // The nearest sign has the say about each cell.
                    if heat <= batch.heat[at] {
                        continue;
                    }
                    batch.heat[at] = heat;
                    if heat > 0.5 {
                        batch.here[at] = heat;
                        let shape = [cx - x as f64, cy - y as f64, (sign[2] / TYPICAL).ln(), (sign[3] / TYPICAL).ln()];
                        for (channel, v) in shape.into_iter().enumerate() {
                            batch.shape[i * 4 * CELLS + channel * CELLS + y * GRID + x] = v as f32;
                        }
                    }
                }
            }
        }
        batch
    }

    fn loss(self, model: &Finder, device: &Device) -> Tensor<1> {
        let grid = SIDE / CELL;
        let size = self.size;
        let tensor = |data: Vec<f32>, channels: usize, side: usize| {
            Tensor::<4>::from_data(TensorData::new(data, [size, channels, side, side]), device)
        };
        let output = model.forward(tensor(self.pixels, 3, SIDE));
        let logit = output.clone().slice([0..size, 0..1, 0..grid, 0..grid]);
        let shape = output.slice([0..size, 1..5, 0..grid, 0..grid]);
        // Focal loss: what is already right counts little, and so does nearly hitting the middle.
        let middle = self.heat.iter().map(|&h| if h >= 0.999 { 1.0 } else { 0.0 }).collect();
        let beside = self.heat.iter().zip(&self.care).map(|(h, c)| (1.0 - h).powi(4) * c).collect();
        let score = sigmoid(logit.clone());
        let hit = (score.clone() * -1.0 + 1.0).powi_scalar(2) * log_sigmoid(logit.clone()) * tensor(middle, 1, grid);
        let miss = score.powi_scalar(2) * log_sigmoid(logit * -1.0) * tensor(beside, 1, grid);
        let near = (shape - tensor(self.shape, 4, grid)).abs() * tensor(self.here, 1, grid);
        let signs = self.signs.max(1) as f32;
        (hit + miss).sum() / -signs + near.sum() * (SHAPE_WEIGHT / signs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_perfect_answer_gives_back_the_boxes() {
        let signs = [[40.0, 60.0, 30.0, 30.0], [41.0, 93.0, 28.0, 26.0], [200.0, 10.0, 12.0, 11.0]];
        let scene = Scene {
            pixels: vec![[0.0; 3]; SIDE * SIDE],
            signs: signs.iter().map(|&pixels| Placed { pixels, kind: None }).collect(),
            unsure: vec![],
        };
        let batch = Batch::new(&[scene]);
        let mut output: Vec<f32> =
            batch.heat.iter().map(|h| (h.clamp(0.001, 0.999) / (1.0 - h.clamp(0.001, 0.999))).ln()).collect();
        output.extend(&batch.shape);
        let mut found = peaks(&output, SIDE / CELL, SIDE / CELL, 0.9);
        found.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]));
        assert_eq!(found.len(), 3);
        for (found, sign) in found.iter().zip([signs[2], signs[0], signs[1]]) {
            assert!(overlap(&found.0, &sign) > 0.99, "{found:?} for {sign:?}");
        }
    }

    #[test]
    fn overlaps() {
        assert_eq!(overlap(&[0.0, 0.0, 2.0, 2.0], &[1.0, 0.0, 2.0, 2.0]), 1.0 / 3.0);
        assert_eq!(overlap(&[0.0, 0.0, 1.0, 1.0], &[5.0, 5.0, 1.0, 1.0]), 0.0);
    }
}
