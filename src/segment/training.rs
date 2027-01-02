use super::*;
use crate::labels::Labels;
use crate::scene::surfaces;
use crate::train::{Learner, MARGIN, optimise, optimise_with};
use crate::video;
use anyhow::{Context, ensure};
use burn::store::ModuleRecord;
use burn::tensor::activation::log_softmax;
use burn::tensor::bf16;
use fastrand::Rng;
use resvg::{tiny_skia, usvg};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

struct Example {
    ms: u64,
    image: RgbImage,
    labels: Vec<u8>,
    rare: Vec<usize>,
}

// Render without antialiasing: blending two colours would invent a new label.
fn rasterize(svg: &str) -> Result<Vec<u8>> {
    let options = usvg::Options { shape_rendering: usvg::ShapeRendering::CrispEdges, ..Default::default() };
    let tree = usvg::Tree::from_str(svg, &options, &usvg::Resolvers::default())?;
    let size = tree.size().to_int_size();
    camera::check_size((size.width(), size.height()))?;
    let mut map = tiny_skia::Pixmap::new(size.width(), size.height()).context("empty mask")?;
    resvg::render(&tree, tiny_skia::Transform::identity(), &mut map.as_mut());
    map.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            ensure!(p[3] == 255, "mask has unlabelled pixels");
            let rgb = u32::from_be_bytes([0, p[0], p[1], p[2]]);
            let id = PALETTE
                .iter()
                .position(|&(_, col)| col == rgb)
                .with_context(|| format!("unknown mask colour #{rgb:06x}"))?;
            Ok(id as u8)
        })
        .collect()
}

// Per view: 20 MiB of local features, 3.6 MiB of context, < 5 MiB
// of image and mask and a class index. Leave room for training below 3 GB.
const MAX_VIEWS: usize = 72;

fn masks(dir: &Path) -> Result<BTreeMap<u64, PathBuf>> {
    let mut masks = BTreeMap::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().is_some_and(|s| s == "svg") {
            let ms = path.file_stem().and_then(|s| s.to_str()).context("bad timestamp")?.parse::<u64>()?;
            ensure!(masks.insert(ms, path).is_none(), "duplicate mask at {ms}");
        }
    }
    ensure!(!masks.is_empty(), "no masks in {}", dir.display());
    Ok(masks)
}

fn example(ms: u64, image: RgbImage, path: &Path) -> Result<Example> {
    camera::check_size(image.dimensions())?;
    let labels = rasterize(&fs::read_to_string(path)?).with_context(|| format!("read {}", path.display()))?;
    let rare = labels
        .iter()
        .enumerate()
        .step_by(7)
        .filter_map(|(i, &class)| (WEIGHT[class as usize] >= 5.).then_some(i))
        .collect();
    Ok(Example { ms, image, labels, rare })
}

fn outside_test(ms: u64, stretches: &[[f64; 2]]) -> bool {
    let time = ms as f64 / 1000.;
    !stretches.iter().any(|[a, b]| (a - MARGIN..=b + MARGIN).contains(&time))
}

fn examples(drives: &[PathBuf], train: bool, include_video: bool) -> Result<Vec<Example>> {
    let mut result = Vec::new();
    for (i, drive) in drives.iter().enumerate() {
        for previous in &drives[..i] {
            ensure!(drive.canonicalize()? != previous.canonicalize()?, "duplicate drive");
        }
        let root = drive.join("segments");
        let split = root.join(if train { "train" } else { "test" });
        let mut pictures = if train && !split.exists() { BTreeMap::new() } else { masks(&split)? };
        let mut extra = BTreeMap::new();
        if train {
            if include_video && root.join("extra").exists() {
                extra = masks(&root.join("extra"))?;
            }
            let mut reserved = Labels::read(&drive.join("labels.json"))?.stretches;
            if root.join("test").exists() {
                // Only filenames, never test pixels or annotations.
                for &ms in masks(&root.join("test"))?.keys() {
                    reserved.push([ms as f64 / 1000.; 2]);
                }
            }
            ensure!(!reserved.is_empty(), "missing test stretches");
            for &ms in pictures.keys().chain(extra.keys()) {
                ensure!(outside_test(ms, &reserved), "{ms} near test stretch in {}", drive.display());
                ensure!(!(pictures.contains_key(&ms) && extra.contains_key(&ms)), "duplicate training frame at {ms}");
            }
        } else if include_video {
            pictures.retain(|&ms, path| {
                if drive.join("pictures").join(format!("{ms}.jpg")).exists() {
                    true
                } else {
                    extra.insert(ms, path.clone());
                    false
                }
            });
        }
        let count = pictures.len() + extra.len();
        ensure!(count > 0, "no frames in {}. For video labels use --include-video", split.display());
        ensure!(result.len() + count <= MAX_VIEWS, "too many frames for the feature cache budget");
        for (ms, path) in pictures {
            let image = image::open(drive.join("pictures").join(format!("{ms}.jpg")))
                .with_context(|| format!("read {ms}.jpg. For video labels use --include-video"))?
                .into_rgb8();
            result.push(example(ms, image, &path)?);
        }
        if !extra.is_empty() {
            let wanted: Vec<_> = extra.keys().copied().collect();
            video::read_frames(
                &drive.join("video.mp4"),
                |time| wanted.binary_search(&video::millis(time)).is_ok(),
                |time, image| {
                    let ms = video::millis(time);
                    let path = extra.remove(&ms).context("duplicate keyframe")?;
                    result.push(example(ms, image, &path)?);
                    Ok(())
                },
            )?;
            ensure!(extra.is_empty(), "video missing {} frames", extra.len());
        }
    }
    ensure!(!result.is_empty(), "no drives supplied");
    Ok(result)
}

const WIDTH: usize = 96;
const HEIGHT: usize = 80;
const CELLS: usize = WIDTH * HEIGHT;

pub struct Batch {
    size: usize,
    input: Vec<f32>,
    truth: Vec<f32>,
    total: f32,
}

fn crop(rng: &mut Rng, example: &Example) -> Vec<Pixel> {
    let scale = if rng.f32() < 0.45 { 2. } else { 1.4 + rng.f32() * 2.4 };
    let sx = scale * (0.85 + 0.3 * rng.f32());
    let sy = scale * (0.85 + 0.3 * rng.f32());
    let w = WIDTH as f32 * sx;
    let h = HEIGHT as f32 * sy;
    let (x0, y0) = if !example.rare.is_empty() && rng.f32() < 0.3 {
        let i = example.rare[rng.usize(..example.rare.len())];
        let x = (i % (2 * W)) as f32 - w * rng.f32();
        let y = (i / (2 * W)) as f32 - h * rng.f32();
        (x.clamp(0., 2. * W as f32 - w), y.clamp(0., 2. * H as f32 - h))
    } else {
        let x0 = rng.f32() * (2. * W as f32 - w);
        // Include both boundaries of the frame, where the car and the sky are.
        let y0 = if rng.bool() {
            (rng.f32() * 2. * H as f32 - h * 0.5).clamp(0., 2. * H as f32 - h)
        } else {
            H as f32 - rng.f32() * h
        };
        (x0, y0)
    };
    let flip = rng.bool();
    let gain = 0.75 + rng.f32() * 0.5;
    let offset = (rng.f32() - 0.5) * 40.;
    let tint = [0, 1, 2].map(|_| offset + (rng.f32() - 0.5) * 14.);
    sample(
        &example.image,
        WIDTH,
        HEIGHT,
        |x, y| {
            let x = if flip { WIDTH - 1 - x } else { x };
            (((x0 + x as f32 * sx) as usize).min(2 * W - 2), ((y0 + y as f32 * sy) as usize).min(2 * H - 2))
        },
        |rgb| [0, 1, 2].map(|c| (rgb[c] * gain + tint[c]).clamp(0., 255.)),
    )
}

impl Batch {
    fn new(rng: &mut Rng, data: &[Example], size: usize) -> Self {
        let mut batch = Self {
            size,
            input: Vec::with_capacity(size * CELLS * CHANNELS),
            truth: vec![0.; size * CLASSES * CELLS],
            total: 0.,
        };
        for b in 0..size {
            // Give scenes containing many thin objects a second chance.
            let mut example = &data[rng.usize(..data.len())];
            if rng.bool() {
                let other = &data[rng.usize(..data.len())];
                if other.rare.len() > example.rare.len() {
                    example = other;
                }
            }
            let pixels = crop(rng, example);
            features(&mut batch.input, &pixels, WIDTH);
            for (i, p) in pixels.iter().enumerate() {
                // Fractional supervision keeps filaments narrower than a model cell visible.
                for d in [0, 1, W * 2, W * 2 + 1] {
                    let class = example.labels[p.y * W * 2 + p.x + d] as usize;
                    batch.truth[(b * CLASSES + class) * CELLS + i] += WEIGHT[class];
                    batch.total += WEIGHT[class];
                }
            }
        }
        batch
    }
}

impl Learner for Encoder {
    type Batch = Batch;
    const BATCH: usize = 4;
    fn loss(&self, batch: Batch, device: &Device) -> Tensor<1> {
        let input = TensorData::new(batch.input, [batch.size, CHANNELS, HEIGHT, WIDTH]);
        let truth = TensorData::new(batch.truth, [batch.size, CLASSES, HEIGHT, WIDTH]);
        let mut levels = self.levels(Tensor::from_data(input, device));
        let logits = self.out.forward(levels.pop().unwrap());
        (log_softmax(logits, 1) * Tensor::from_data(truth, device)).sum() / -batch.total
    }
}

fn load(path: &Path, device: &Device) -> Result<Segmenter> {
    Ok(Segmenter::new(device).try_load_record(ModuleRecord::load(path)?)?)
}

// The published model contains a nested encoder. Only this part transfers
// across changes to the classifier.
#[derive(Module, Debug)]
struct Backbone {
    encoder: Encoder,
}

fn checkpoint(path: &Path, device: &Device) -> Result<Encoder> {
    let encoder = Encoder::new(device);
    let record = ModuleRecord::load(path)?;
    if let Ok(found) = encoder.clone().try_load_record(record) {
        return Ok(found);
    }
    Ok(Backbone { encoder }.try_load_record(ModuleRecord::load(path)?.allow_unused(true))?.encoder)
}

pub fn train_encoder(
    drive: &[PathBuf],
    from: Option<&Path>,
    output: &Path,
    time: Duration,
    rate: f64,
    include_video: bool,
) -> Result<()> {
    ensure!(rate.is_finite() && rate > 0. && !time.is_zero(), "expected positive rate and duration");
    ensure!(!output.exists(), "train into a new file");
    let device = Device::flex().autodiff();
    let model = match from {
        Some(path) => checkpoint(path, &device)?,
        None => Encoder::new(&device),
    };
    let data = examples(drive, true, include_video)?;
    println!("{} training frames, {} MiB of images and masks", data.len(), data.len() * W * H * 16 / (1024 * 1024));
    let mut rng = Rng::with_seed(93);
    optimise(model, move |size| Batch::new(&mut rng, &data, size), output, time, rate)
}

/// Learn to combine all five resolutions, using the same full-frame
/// normalisation at training and inference. Sample rare classes more often.
struct Points {
    grids: Vec<Pyramid<bf16>>,
    context: Vec<Vec<f32>>,
    by_class: [Vec<u32>; CLASSES],
    cumulative: [f32; CLASSES],
}

// Keep the feature maps at half the size between batches. All arithmetic,
// including interpolation and the entire browser path, stays in f32.
impl Pyramid {
    fn compact(self) -> Pyramid<bf16> {
        let pack = |vec: Vec<f32>| vec.into_iter().map(bf16::from_f32).collect();
        Pyramid { input: pack(self.input), levels: self.levels.into_iter().map(pack).collect() }
    }
}

impl Points {
    fn new(encoder: &Encoder, examples: &[Example], device: &Device) -> Result<Self> {
        let views = (MAX_VIEWS / examples.len()).clamp(1, 2);
        let count = examples.len() * views;
        let mut grids = Vec::with_capacity(count);
        let mut context = Vec::with_capacity(count);
        let mut by_class: [Vec<_>; CLASSES] = std::array::from_fn(|_| Vec::new());
        let mut rng = Rng::with_seed(9);
        // Encode the coarse grids first, so attention scratch space never
        // competes with the full-resolution feature cache.
        let dino = pretrained(Path::new("data"), device)?;
        let threads = std::thread::available_parallelism()?.get().min(4);
        for chunk in examples.chunks(threads) {
            std::thread::scope(|scope| {
                let handles = chunk
                    .iter()
                    .map(|example| {
                        let dino = &dino;
                        scope.spawn(move || {
                            let mut result = vec![dino.encode(&example.image)];
                            if views == 2 {
                                result.push(dino.encode(&image::imageops::flip_horizontal(&example.image)));
                            }
                            result
                        })
                    })
                    .collect::<Vec<_>>();
                for handle in handles {
                    context.extend(handle.join().expect("context encoder"));
                }
            });
            println!("Encoded {}/{count} context grids", context.len());
        }
        drop(dino);
        for e in examples {
            for view in 0..views {
                let pixels = sample(
                    &e.image,
                    W,
                    H,
                    |x, y| {
                        let x = if view == 1 { W - 1 - x } else { x };
                        (x * 2, y * 2)
                    },
                    |rgb| rgb,
                );
                for (i, p) in pixels.iter().enumerate() {
                    let offset = rng.usize(0..2) + 2 * W * rng.usize(0..2);
                    let class = e.labels[p.y * 2 * W + p.x + offset];
                    by_class[class as usize].push((grids.len() * W * H + i) as u32);
                }
                grids.push(encoder.encode(&pixels, device).compact());
            }
        }
        let mut total = 0.;
        let cumulative = std::array::from_fn(|i| {
            total += (by_class[i].len() as f32).powf(0.6);
            total
        });
        Ok(Self { grids, context, by_class, cumulative })
    }

    fn batch(&self, rng: &mut Rng, size: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = vec![0.; size * DESCRIPTOR];
        let mut context = vec![0.; size * dino::FEATURES];
        let mut y = vec![0.; size * CLASSES];
        for (i, row) in x.as_chunks_mut::<DESCRIPTOR>().0.iter_mut().enumerate() {
            let p = rng.f32() * self.cumulative[CLASSES - 1];
            let class = self.cumulative.partition_point(|&v| v <= p);
            let pool = &self.by_class[class];
            let point = pool[rng.usize(..pool.len())] as usize;
            let (grid, index) = (point / (W * H), point % (W * H));
            // Sometimes withhold the whole patch descriptor so the local features
            // also have to explain the label, even inside a coarse region.
            if rng.f32() >= 0.15 {
                interpolate(
                    &self.context[grid],
                    &mut context[i * dino::FEATURES..][..dino::FEATURES],
                    index,
                    dino::LEVEL,
                );
            }
            self.grids[grid].describe(index, row);
            y[i * CLASSES + class] = 1.;
        }
        (x, context, y)
    }
}

impl Learner for Head {
    type Batch = (Vec<f32>, Vec<f32>, Vec<f32>);
    const BATCH: usize = 1024;

    fn loss(&self, (x, context, y): Self::Batch, device: &Device) -> Tensor<1> {
        let size = x.len() / DESCRIPTOR;
        let input = Tensor::from_data(TensorData::new(x, [size, DESCRIPTOR]), device);
        let truth = Tensor::from_data(TensorData::new(y, [size, CLASSES]), device);
        let scene = Tensor::from_data(TensorData::new(context, [size, dino::FEATURES]), device);
        (log_softmax(self.forward(input, self.project(scene)), 1) * truth).sum() / -(size as f32)
    }
}

pub fn train(
    drive: &[PathBuf],
    base: &Path,
    output: &Path,
    time: Duration,
    rate: f64,
    continue_head: bool,
    include_video: bool,
) -> Result<()> {
    ensure!(rate.is_finite() && rate > 0. && !time.is_zero(), "expected positive rate and duration");
    ensure!(!output.exists(), "train into a new file");
    let device = Device::flex();
    let encoder = checkpoint(base, &device)?;
    let examples = examples(drive, true, include_video)?;
    println!("Encoding {} training frames", examples.len());
    let points = Points::new(&encoder, &examples, &device)?;
    drop(examples);
    let head = if continue_head { load(base, &device.autodiff())?.head } else { Head::new(&device.autodiff()) };
    let mut rng = Rng::with_seed(84);
    optimise_with(
        head,
        move |size| points.batch(&mut rng, size),
        time,
        rate,
        |head| {
            Segmenter { encoder: encoder.clone(), head }.into_record().save(output)?;
            Ok(())
        },
    )
}

fn pretrained(dir: &Path, device: &Device) -> Result<Dino> {
    let file = dir.join("dino.safetensors");
    Dino::load(&fs::read(&file).with_context(|| format!("read {}", file.display()))?, device)
}

pub fn predict_labels(model: &Path, weights: &Path, image: &RgbImage) -> Result<Vec<u8>> {
    let device = Device::flex();
    load(model, &device)?.segment(image, &pretrained(weights, &device)?, &device)
}

pub fn predict(model: &Path, frame: &Path, output: &Path) -> Result<()> {
    let labels = predict_labels(model, Path::new("data"), &image::open(frame)?.into_rgb8())?;
    let mut map = tiny_skia::Pixmap::new(camera::SIZE.0, camera::SIZE.1).context("empty mask")?;
    for (p, id) in map.data_mut().as_chunks_mut::<4>().0.iter_mut().zip(labels) {
        p[..3].copy_from_slice(&PALETTE[id as usize].1.to_be_bytes()[1..]);
        p[3] = 255;
    }
    map.save_png(output)?;
    Ok(())
}

#[derive(Default)]
struct Scores {
    intersection: [usize; CLASSES],
    union: [usize; CLASSES],
    pixels: usize,
}

impl Scores {
    fn add(&mut self, truth: &[u8], predicted: &[u8]) -> usize {
        let mut hits = 0;
        for (&a, &b) in truth.iter().zip(predicted) {
            self.union[a as usize] += 1;
            if a == b {
                self.intersection[a as usize] += 1;
                hits += 1;
            } else {
                self.union[b as usize] += 1;
            }
        }
        self.pixels += truth.len();
        hits
    }
    fn iou(&self, i: usize) -> Option<f64> {
        (self.union[i] > 0).then(|| self.intersection[i] as f64 / self.union[i] as f64)
    }
}

pub fn evaluate(model: &Path, drive: &Path, train: bool, include_video: bool) -> Result<()> {
    let device = Device::flex();
    let net = load(model, &device)?;
    let dino = pretrained(Path::new("data"), &device)?;
    let mut scores = Scores::default();
    let mut ground = Scores::default();
    let mut fidelity = Scores::default();
    println!("{}", if train { "Training fit" } else { "Held out" });
    for example in examples(&[drive.to_owned()], train, include_video)? {
        let labels = net.segment(&example.image, &dino, &device)?;
        let hits = scores.add(&example.labels, &labels);
        let projected = surfaces::reproject(&labels);
        ground.add(&surfaces::materials(&example.labels), &projected);
        fidelity.add(&surfaces::materials(&labels), &projected);
        println!("{} accuracy {:.2}%", example.ms, 100. * hits as f64 / labels.len() as f64);
    }
    let mut ious = vec![];
    for (i, (name, _)) in PALETTE.iter().enumerate() {
        if let Some(iou) = scores.iou(i) {
            println!("{name:14} {:5.1}% IoU", iou * 100.);
            ious.push(iou);
        }
    }
    println!(
        "accuracy {:.2}%, mean IoU {:.2}% ({} classes)",
        100. * scores.intersection.iter().sum::<usize>() as f64 / scores.pixels as f64,
        100. * ious.iter().sum::<f64>() / ious.len() as f64,
        ious.len()
    );
    println!("Reprojected ground IoU against manual labels and predicted mask");
    for (i, name) in surfaces::NAMES.iter().enumerate() {
        let percent = |s: &Scores| s.iou(i + 1).map_or_else(|| "–".into(), |v| format!("{:.2}%", 100. * v));
        println!("{name:14} {:>7} {:>7}", percent(&ground), percent(&fidelity));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_cache_preserves_interpolated_features() {
        let grid = Pyramid {
            input: vec![0.375, -1.5],
            levels: vec![(0..((W * H) >> 8)).map(|i| (i % 31) as f32 * 0.007).collect()],
        };
        let mut expected = [0.];
        interpolate(&grid.levels[0], &mut expected, 17 * W + 38, 4);
        let cache = grid.compact();
        let mut actual = [0.];
        interpolate(&cache.levels[0], &mut actual, 17 * W + 38, 4);
        assert_eq!(cache.input[1].to_f32(), -1.5);
        assert!((expected[0] - actual[0]).abs() < 0.001);
    }

    #[test]
    fn opaque_svg_labels_follow_paint_order_and_match_palette() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="960">
            <rect width="1280" height="960" fill="#434d6c"/>
            <path d="M0 0L50 0 0 20Z" fill="#92c5ec"/>
        </svg>"##;
        let mask = rasterize(svg).unwrap();
        assert_eq!(mask.len(), 4 * W * H);
        assert_eq!(mask[0], 1);
        assert_eq!(mask[50], 0);
        assert!(rasterize(&svg.replace("#434d6c", "#123456")).is_err());
        assert!(rasterize(&svg.replace("#434d6c", "none")).is_err());
    }

    #[test]
    fn exclude_neighbours_of_held_out_stretches_and_single_frames() {
        let test = [[70., 110.], [180., 180.]];
        for ms in [55_000, 75_000, 125_000, 165_000, 180_000, 195_000] {
            assert!(!outside_test(ms, &test));
        }
        for ms in [54_999, 125_001, 160_000, 195_001] {
            assert!(outside_test(ms, &test));
        }
    }

    #[test]
    fn score_counts_false_positives_and_excludes_empty_classes() {
        let mut scores = Scores::default();
        assert_eq!(scores.add(&[0, 0, 1, 1], &[0, 1, 1, 2]), 2);
        assert_eq!(scores.iou(0), Some(0.5));
        assert_eq!(scores.iou(1), Some(1. / 3.));
        assert_eq!(scores.iou(2), Some(0.));
        assert_eq!(scores.iou(3), None);
    }
}
