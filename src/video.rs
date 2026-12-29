//! A drive's video with its telemetry.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use openh264::decoder::Decoder;
use openh264::formats::YUVSource;

use crate::mp4::{Reader, Sample};
use crate::telemetry::Telemetry;
use crate::track::{Pose, Raw, smooth};

const IDR: u8 = 5;
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// The smoothed track. Frames without a GPS fix are left out.
pub fn read_track(path: &Path) -> Result<Vec<Pose>> {
    let mut reader = Reader::open(path)?;
    let mut raw = Vec::new();
    while let Some(samples) = reader.fragment()? {
        raw.extend(samples.iter().filter_map(|s| {
            let telemetry = s.nals().find_map(Telemetry::from_nal)?;
            Some(Raw { time: s.time, unix: s.unix, telemetry })
        }));
    }
    ensure!(!raw.is_empty(), "no Tesla telemetry with a GPS fix in {}", path.display());
    Ok(smooth(&raw))
}

/// Milliseconds, the name of a frame.
pub fn millis(time: f64) -> u64 {
    (time * 1000.0).round() as u64
}

/// Decodes the keyframes `wanted` accepts, given their time in seconds.
pub fn read_frames(
    path: &Path,
    mut wanted: impl FnMut(f64) -> bool,
    mut each: impl FnMut(f64, RgbImage) -> Result<()>,
) -> Result<()> {
    let mut reader = Reader::open(path)?;
    let mut decoder = Decoder::new()?;
    while let Some(samples) = reader.fragment()? {
        for sample in samples {
            if sample.nals().any(|n| n[0] & 0x1f == IDR) && wanted(sample.time) {
                let image = decode(&mut decoder, &reader.parameter_sets, &sample)
                    .with_context(|| format!("frame at {:.2} s", sample.time))?;
                each(sample.time, image)?;
            }
        }
    }
    Ok(())
}

fn decode(decoder: &mut Decoder, parameter_sets: &[Vec<u8>], sample: &Sample) -> Result<RgbImage> {
    let mut stream = Vec::with_capacity(sample.data.len() + 64);
    for nal in parameter_sets.iter().map(Vec::as_slice).chain(sample.nals()) {
        stream.extend(START_CODE);
        stream.extend(nal);
    }
    let yuv = decoder.decode(&stream)?.context("the decoder returned no picture")?;
    let (width, height) = yuv.dimensions();
    let mut rgb = vec![0; width * height * 3];
    yuv.write_rgb8(&mut rgb);
    RgbImage::from_raw(width as u32, height as u32, rgb).context("unexpected picture size")
}
