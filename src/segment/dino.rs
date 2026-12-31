//! Frozen DINOv2 ViT-S/14 with registers. Each descriptor covers 32 × 32
//! source pixels. Only the patch descriptors go to the segmentation head.
use anyhow::{Result, ensure};
use burn::tensor::{
    Device, Tensor, TensorData,
    activation::{gelu, softmax},
    module::layer_norm,
};
use image::{RgbImage, imageops};
use safetensors::{Dtype, SafeTensors};

const DIM: usize = 384;
// Earlier blocks carry more local shape information than the final embedding.
pub(super) const FEATURES: usize = DIM * 2;
pub(super) const LEVEL: usize = 4;
const HEADS: usize = 6;
const PATCH: usize = 14;
const PREFIX: usize = 5;
const COLS: usize = super::W >> LEVEL;
const ROWS: usize = super::H >> LEVEL;
pub(super) const PATCHES: usize = COLS * ROWS;
const PIXELS: usize = 3 * PATCH * PATCH;

struct Weights<'a> {
    tensors: SafeTensors<'a>,
    device: &'a Device,
}

impl Weights<'_> {
    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let view = self.tensors.tensor(name)?;
        ensure!(view.shape() == shape, "unexpected dimensions of {name}");
        match view.dtype() {
            Dtype::F32 => Ok(view.data().as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect()),
            Dtype::I8 if shape.len() == 2 => {
                let scale = self.values(&format!("{name}.scale"), &[shape[0]])?;
                Ok(view
                    .data()
                    .chunks_exact(shape[1])
                    .zip(scale)
                    .flat_map(|(row, s)| row.iter().map(move |&v| (v as i8) as f32 * s))
                    .collect())
            }
            _ => anyhow::bail!("unexpected type of {name}"),
        }
    }

    fn tensor<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>> {
        Ok(Tensor::from_data(TensorData::new(self.values(name, &shape)?, shape), self.device))
    }
}

struct Projection {
    weight: Tensor<2>,
    bias: Tensor<2>,
}

impl Projection {
    fn load(w: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        let key = &format!("{name}.weight");
        let weight = if input == PIXELS {
            w.tensor(key, [output, 3, PATCH, PATCH])?.reshape([output, input])
        } else {
            w.tensor(key, [output, input])?
        };
        Ok(Self { weight: weight.transpose(), bias: w.tensor(&format!("{name}.bias"), [output])?.unsqueeze() })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weight.clone()) + self.bias.clone()
    }
}

struct Norm {
    scale: Tensor<1>,
    bias: Tensor<1>,
}

impl Norm {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        Ok(Self { scale: w.tensor(&format!("{name}.weight"), [DIM])?, bias: w.tensor(&format!("{name}.bias"), [DIM])? })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        layer_norm(x, self.scale.clone(), Some(self.bias.clone()), 1e-6)
    }
}

struct Block {
    norm1: Norm,
    query: Projection,
    key: Projection,
    value: Projection,
    out: Projection,
    scale1: Tensor<2>,
    norm2: Norm,
    expand: Projection,
    contract: Projection,
    scale2: Tensor<2>,
}

impl Block {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let key = |suffix: &str| format!("encoder.layer.{i}.{suffix}");
        Ok(Self {
            norm1: Norm::load(w, &key("norm1"))?,
            query: Projection::load(w, &key("attention.attention.query"), DIM, DIM)?,
            key: Projection::load(w, &key("attention.attention.key"), DIM, DIM)?,
            value: Projection::load(w, &key("attention.attention.value"), DIM, DIM)?,
            out: Projection::load(w, &key("attention.output.dense"), DIM, DIM)?,
            scale1: w.tensor(&key("layer_scale1.lambda1"), [DIM])?.unsqueeze(),
            norm2: Norm::load(w, &key("norm2"))?,
            expand: Projection::load(w, &key("mlp.fc1"), DIM, DIM * 4)?,
            contract: Projection::load(w, &key("mlp.fc2"), DIM * 4, DIM)?,
            scale2: w.tensor(&key("layer_scale2.lambda1"), [DIM])?.unsqueeze(),
        })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let n = PATCHES + PREFIX;
        let y = self.norm1.forward(x.clone());
        let heads = |p: &Projection| p.forward(y.clone()).reshape([n, HEADS, DIM / HEADS]).swap_dims(0, 1);
        let scale = ((DIM / HEADS) as f32).sqrt();
        let attention = softmax(heads(&self.query).matmul(heads(&self.key).transpose()) / scale, 2);
        let z = attention.matmul(heads(&self.value)).swap_dims(0, 1).reshape([n, DIM]);
        let x = x + self.out.forward(z) * self.scale1.clone();
        let z = self.expand.forward(self.norm2.forward(x.clone()));
        x + self.contract.forward(gelu(z)) * self.scale2.clone()
    }
}

pub struct Dino {
    patch: Projection,
    prefix: Tensor<2>,
    positions: Tensor<2>,
    blocks: Vec<Block>,
    norm: Norm,
}

impl Dino {
    pub fn load(bytes: &[u8], device: &Device) -> Result<Self> {
        let w = Weights { tensors: SafeTensors::deserialize(bytes)?, device };
        let mut prefix = w.values("embeddings.cls_token", &[1, 1, DIM])?;
        let pos = w.values("embeddings.position_embeddings", &[1, 37 * 37 + 1, DIM])?;
        for (x, p) in prefix.iter_mut().zip(&pos) {
            *x += p;
        }
        prefix.extend(w.values("embeddings.register_tokens", &[1, 4, DIM])?);
        let positions = resize_positions(&pos[DIM..]);
        Ok(Self {
            patch: Projection::load(&w, "embeddings.patch_embeddings.projection", PIXELS, DIM)?,
            prefix: Tensor::from_data(TensorData::new(prefix, [PREFIX, DIM]), device),
            positions: Tensor::from_data(TensorData::new(positions, [PATCHES, DIM]), device),
            blocks: (0..12).map(|i| Block::load(&w, i)).collect::<Result<_>>()?,
            norm: Norm::load(&w, "layernorm")?,
        })
    }

    pub(super) fn encode(&self, image: &RgbImage) -> Vec<f32> {
        let rgb = imageops::resize(image, (COLS * PATCH) as u32, (ROWS * PATCH) as u32, imageops::FilterType::Triangle);
        let mut input = vec![0.; PATCHES * PIXELS];
        for (x, y, p) in rgb.enumerate_pixels() {
            let (x, y) = (x as usize, y as usize);
            let offset = (y / PATCH * COLS + x / PATCH) * PIXELS + y % PATCH * PATCH + x % PATCH;
            for c in 0..3 {
                let val = p[c] as f32 / 255.;
                input[offset + c * PATCH * PATCH] = (val - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
            }
        }
        let pixels = Tensor::from_data(TensorData::new(input, [PATCHES, PIXELS]), &self.prefix.device());
        let x = self.patch.forward(pixels) + self.positions.clone();
        let mut x = Tensor::cat(vec![self.prefix.clone(), x], 0);
        let patches = |x: Tensor<2>| x.slice([PREFIX..PREFIX + PATCHES, 0..DIM]);
        let normalise = |x: Tensor<2>| {
            let length = x.clone().square().mean_dim(1).clamp_min(1e-8).sqrt();
            x / length
        };
        let (early, late) = self.blocks.split_at(8);
        for block in early {
            x = block.forward(x);
        }
        let detail = patches(x.clone());
        let detail = normalise(detail.clone() - detail.mean_dim(1));
        for block in late {
            x = block.forward(x);
        }
        let scene = normalise(self.norm.forward(patches(x)));
        Tensor::cat(vec![scene, detail], 1).into_data().try_to_vec().expect("float patch descriptors")
    }
}

// The learned positions form a square grid. Interpolate them once for this camera.
fn resize_positions(pos: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; PATCHES * DIM];
    for (i, row) in out.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
        let axis = |p: usize, n: usize| {
            let a = ((p as f32 + 0.5) * 37. / n as f32 - 0.5).clamp(0., 36.);
            let t = a.fract();
            [(a as usize, 1. - t), ((a as usize + 1).min(36), t)]
        };
        for (y, v) in axis(i / COLS, ROWS) {
            for (x, u) in axis(i % COLS, COLS) {
                let k = (y * 37 + x) * DIM;
                for (d, value) in row.iter_mut().enumerate() {
                    *value += u * v * pos[k + d];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn read_signed_weights_and_validate_scales() {
        let matrix = TensorView::new(Dtype::I8, vec![2, 2], &[0, 255, 127, 129]).unwrap();
        let data = [0.5_f32, 2.].map(f32::to_le_bytes);
        let scales = TensorView::new(Dtype::F32, vec![2], data.as_flattened()).unwrap();
        let bytes = safetensors::serialize([("weights", matrix), ("weights.scale", scales)], None).unwrap();
        let w = Weights { tensors: SafeTensors::deserialize(&bytes).unwrap(), device: &Device::flex() };
        assert_eq!(w.values("weights", &[2, 2]).unwrap(), [0., -0.5, 254., -254.]);
        assert!(w.values("weights", &[4, 1]).is_err());
        assert!(Dino::load(&bytes, w.device).is_err());
    }

    #[test]
    fn positions_follow_image_axes_and_clamp_outside_the_grid() {
        let mut pos = vec![0.; 37 * 37 * DIM];
        for (i, row) in pos.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
            row[0] = (i % 37) as f32;
            row[1] = (i / 37) as f32;
        }
        let output = resize_positions(&pos);
        let patches = output.as_chunks::<DIM>().0;
        assert_eq!(patches.len(), PATCHES);
        assert_eq!(patches[0][0], 0.);
        assert!((patches[COLS - 1][0] - 36.).abs() < 1e-5);
        for i in 0..PATCHES {
            let a = patches[i];
            let b = patches[PATCHES - 1 - i];
            for dim in 0..2 {
                assert!((a[dim] + b[dim] - 36.).abs() < 1e-5);
            }
        }
    }
}
