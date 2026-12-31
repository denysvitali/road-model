//! Prepare Meta's DINOv2 ViT-S/14 with registers for the browser. See docs/segmentation.md.
use anyhow::{Result, ensure};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{env, fs};

fn quantize(data: &[u8], width: usize) -> (Vec<u8>, Vec<u8>) {
    let mut packed = Vec::with_capacity(data.len() / 4);
    let mut scales = Vec::new();
    for bytes in data.chunks_exact(4 * width) {
        let row = bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes);
        let scale = row.clone().map(f32::abs).fold(0., f32::max).max(1e-12) / 127.;
        scales.extend(scale.to_le_bytes());
        packed.extend(row.map(|x| (x / scale).round() as i8 as u8));
    }
    (packed, scales)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().collect();
    ensure!(args.len() == 3, "usage: pack_dino input.safetensors output.safetensors");
    let source = fs::read(&args[1])?;
    let tensors = SafeTensors::deserialize(&source)?;
    ensure!(tensors.tensor("embeddings.register_tokens")?.shape() == [1, 4, 384], "expected ViT-S/14 with registers");
    let mut packed = Vec::new();
    for (name, view) in tensors.tensors() {
        ensure!(view.dtype() == Dtype::F32, "expected f32 for {name}");
        let dims = view.shape().to_vec();
        if dims.len() == 2 && name.ends_with(".weight") {
            let (values, scales) = quantize(view.data(), dims[1]);
            packed.push((format!("{name}.scale"), Dtype::F32, vec![dims[0]], scales));
            packed.push((name, Dtype::I8, dims, values));
        } else if name != "embeddings.mask_token" {
            packed.push((name, Dtype::F32, dims, view.data().to_vec()));
        }
    }
    let mut views = Vec::new();
    for (name, dtype, dims, values) in &packed {
        views.push((name, TensorView::new(*dtype, dims.clone(), values)?));
    }
    let notice = "Meta DINOv2 ViT-S/14 with registers (Apache-2.0), facebook/dinov2-with-registers-small \
                  at 0d9846e56b43a21fa46d7f3f5070f0506a5795a9. Modified by road-model: per-row int8 \
                  quantization of linear weights, unused mask token removed.";
    let metadata = [("notice".to_owned(), notice.to_owned())].into_iter().collect();
    let data = safetensors::serialize(views, Some(metadata))?;
    use std::io::Write;
    fs::File::create_new(&args[2])?.write_all(&data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn signed_per_row_with_independent_scales() {
        let data: Vec<_> = [0.0_f32, 0., -127., 1., 12.7, -1.].into_iter().flat_map(f32::to_le_bytes).collect();
        let (values, scales) = super::quantize(&data, 2);
        assert_eq!(values, [0, 0, 129, 1, 127, 246]);
        assert_eq!(f32::from_le_bytes(scales[4..8].try_into().unwrap()), 1.);
    }
}
