//! The front camera: where a pixel points, and where it hits a flat road.
//!
//! Measured on 1280 × 960 footage of one car, see the constants. Another car or camera needs its own.

use anyhow::{Result, ensure};

pub const SIZE: (u32, u32) = (1280, 960);

/// Below this row there is only the road and the car's own bonnet.
pub const LOWEST: u32 = 800;

/// The point the car drives towards on a straight, level road. From the direction of motion.
const CENTRE: [f64; 2] = [645.0, 488.0];
/// Focal length × camera height, in pixels × metres. From road texture that moves as far as the
/// car drove, ±1 %.
const ROAD_SCALE: f64 = 2116.0;
/// From motorway lanes, 2.88 camera heights wide in 306 frames and by standard 3.75 m.
const HEIGHT: f64 = 1.30;
/// In pixels. Labelled signs seen from several places agree best with 1660 ± 50.
/// It scales how far to the side an object above the road ends up.
const FOCAL: f64 = ROAD_SCALE / HEIGHT;

/// Direction of a pixel to the right of the car's heading, radians.
pub fn bearing(x: f64) -> f64 {
    ((x - CENTRE[0]) / FOCAL).atan()
}

/// Height above the road of a pixel on something `forward` metres ahead.
pub fn height(y: f64, forward: f64) -> f64 {
    HEIGHT + (CENTRE[1] - y) / FOCAL * forward
}

/// Metres that `pixels` span on something `forward` metres ahead.
pub fn length(pixels: f64, forward: f64) -> f64 {
    pixels / FOCAL * forward
}

/// Metres to the right and ahead of the camera where a pixel meets a flat road.
/// `None` at or above the horizon.
#[expect(dead_code, reason = "for road markings, next")]
pub fn on_road(x: f64, y: f64) -> Option<[f64; 2]> {
    let below = y - CENTRE[1];
    (below > 0.0).then(|| [(x - CENTRE[0]) / below * HEIGHT, ROAD_SCALE / below])
}

pub fn check_size(size: (u32, u32)) -> Result<()> {
    ensure!(size == SIZE, "the camera is calibrated for {SIZE:?} pixels, not {size:?}");
    Ok(())
}
