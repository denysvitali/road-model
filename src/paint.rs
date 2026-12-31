//! Finds road markings in the view from above: what is painted at each place.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::store::ModuleRecord;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor, TensorData};

use serde::Deserialize;

use crate::ground::{COLUMNS, ROWS, View};
use crate::model::{Block, double, normal};
use crate::roadwork::{Crew, HIGH, Scene, WIDE};
use crate::train::{Learner, optimise};

/// What can be at a place on the road.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Paint {
    Nothing,
    /// Along the road, solid or a dash.
    Line,
    Zebra,
    Stop,
    Yield,
    Arrow,
    Hatch,
    /// Letters and symbols.
    Other,
}

impl Paint {
    pub const ALL: [Self; 8] =
        [Self::Nothing, Self::Line, Self::Zebra, Self::Stop, Self::Yield, Self::Arrow, Self::Hatch, Self::Other];

    /// As fsdviz calls it, in small letters.
    pub fn name(self) -> &'static str {
        match self {
            Self::Nothing => "nothing",
            Self::Line => "lane",
            Self::Zebra => "zebra",
            Self::Stop => "stop",
            Self::Yield => "give_way",
            Self::Arrow => "arrow",
            Self::Hatch => "hatch",
            Self::Other => "symbol",
        }
    }

    /// To look at.
    pub fn colour(self) -> [u8; 3] {
        match self {
            Self::Nothing => [0; 3],
            Self::Line => [255; 3],
            Self::Zebra => [0, 160, 255],
            Self::Stop => [255, 0, 0],
            Self::Yield => [255, 160, 0],
            Self::Arrow => [0, 255, 0],
            Self::Hatch => [255, 255, 0],
            Self::Other => [255, 0, 255],
        }
    }
}

/// Cells of the view per cell of the answer, each way.
pub const COARSE: usize = 2;
/// Weight of a painted place against an empty one. There are far fewer.
const PAINTED: f32 = 5.0;

#[derive(Module, Debug)]
pub struct Reader {
    stem: Vec<Block>,
    down: Vec<Vec<Block>>,
    up: Vec<Block>,
    head: Block,
    out: Conv2d,
}

impl Reader {
    pub fn new(device: &Device) -> Self {
        const WIDTHS: [usize; 5] = [24, 32, 64, 96, 128];
        let block = |from, to, kernel, stride| Block::new(from, to, kernel, stride, device);
        Self {
            stem: vec![block(3, 16, 3, 1), block(16, WIDTHS[0], 3, COARSE)],
            down: WIDTHS.windows(2).map(|w| vec![block(w[0], w[1], 3, 2), block(w[1], w[1], 3, 1)]).collect(),
            up: WIDTHS.windows(2).rev().map(|w| block(w[1], w[0], 1, 1)).collect(),
            head: block(WIDTHS[0], WIDTHS[0], 3, 1),
            out: Conv2dConfig::new([WIDTHS[0], Paint::ALL.len()], [1, 1]).init(device),
        }
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let record = ModuleRecord::load(path).with_context(|| format!("read {}", path.display()))?;
        Ok(Self::new(device).load_record(record))
    }

    /// The likeliest paint in each cell of the answer, rows by columns.
    pub fn read(&self, view: &View, device: &Device) -> Vec<Paint> {
        let mut pixels = Vec::with_capacity(3 * ROWS * COLUMNS);
        for channel in 0..3 {
            pixels.extend(view.pixels.iter().map(|p| normal(f32::from(p[channel]) / 255.0)));
        }
        let input = Tensor::from_data(TensorData::new(pixels, [1, 3, ROWS, COLUMNS]), device);
        let output: Vec<f32> = self.forward(input).into_data().iter::<f32>().collect();
        let cells = output.len() / Paint::ALL.len();
        let likeliest = |cell: usize| {
            let score = |kind: &Paint| output[*kind as usize * cells + cell];
            Paint::ALL.into_iter().max_by(|a, b| score(a).total_cmp(&score(b))).unwrap_or(Paint::Nothing)
        };
        let seen = |cell: usize| {
            let columns = COLUMNS / COARSE;
            view.seen[cell / columns * COARSE * COLUMNS + cell % columns * COARSE]
        };
        (0..cells).map(|cell| if seen(cell) { likeliest(cell) } else { Paint::Nothing }).collect()
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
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
}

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
