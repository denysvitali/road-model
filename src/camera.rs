//! The front camera: where a pixel points, and where it hits a flat road.
//!
//! Measured on 1280 × 960 footage of one car, see the constants. Another car or camera needs its own.

use anyhow::{Result, ensure};

/// Pixel box: left, top, width, height.
pub type PixelBox = [f64; 4];

pub const SIZE: (u32, u32) = (1280, 960);

/// Below this row there is only the road and the car's own bonnet.
pub const LOWEST: u32 = 800;

/// The point the car drives towards on a straight, level road. From the direction of motion.
pub const CENTRE: [f64; 2] = [645.0, 488.0];
/// Focal length × camera height, in pixels × metres. From road texture that moves as far as the
/// car drove, ±1 %.
const ROAD_SCALE: f64 = 2116.0;
/// From motorway lanes, 2.88 camera heights wide in 306 frames and by standard 3.75 m.
pub const HEIGHT: f64 = 1.30;
/// In pixels. Labelled signs seen from several places agree best with 1660 ± 50.
/// It scales how far to the side an object above the road ends up.
pub const FOCAL: f64 = ROAD_SCALE / HEIGHT;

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

/// Pixel that shows the road `right` and `forward` of the camera, metres, if the road is flat.
pub fn on_road(right: f64, forward: f64) -> [f64; 2] {
    let below = ROAD_SCALE / forward;
    [CENTRE[0] + right / HEIGHT * below, CENTRE[1] + below]
}

pub fn check_size(size: (u32, u32)) -> Result<()> {
    ensure!(size == SIZE, "the camera is calibrated for {SIZE:?} pixels, not {size:?}");
    Ok(())
}

/// Local metres [right, up from the road, ahead] along the ray through a pixel.
pub fn at_depth([x, y]: [f64; 2], depth: f64) -> [f64; 3] {
    [length(x - CENTRE[0], depth), height(y, depth), depth]
}

/// Intersect a visible contact point with the flat road. Near the horizon depth is unstable.
pub fn contact([x, y]: [f64; 2]) -> Option<[f64; 3]> {
    if y < CENTRE[1] + 30.0 {
        return None;
    }
    let depth = ROAD_SCALE / (y - CENTRE[1]);
    Some([length(x - CENTRE[0], depth), 0.0, depth])
}
