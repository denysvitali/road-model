//! Training images: pictures of signs pasted into real frames, made to look as if they were there.

use std::fmt;

use anyhow::Result;
use fastrand::Rng;
use image::RgbImage;
use image::codecs::jpeg::JpegEncoder;

use crate::art::{self, Sprite};
use crate::kinds::{self, Kind};
use crate::locate::PixelBox;
use crate::model::shared;

/// Side of a training image, pixels.
pub const SIDE: usize = 256;
/// Side of the pieces of real frames that signs are pasted into.
pub const BACKGROUND: u32 = 320;
/// How many made-up signs and direction boards to draw.
const INVENTED: usize = 500;

pub struct Background {
    /// As JPEG: thousands of them have to fit into memory.
    jpeg: Vec<u8>,
    /// Things that look like signs: neither right nor wrong to find.
    pub unsure: Vec<PixelBox>,
    /// Real signs in it.
    pub signs: Vec<PixelBox>,
}

impl Background {
    pub fn new(image: &RgbImage, signs: Vec<PixelBox>, unsure: Vec<PixelBox>) -> Self {
        let mut jpeg = Vec::new();
        image.write_with_encoder(JpegEncoder::new_with_quality(&mut jpeg, 95)).expect("no file involved");
        Self { jpeg, unsure, signs }
    }

    fn image(&self) -> RgbImage {
        image::load_from_memory(&self.jpeg).expect("made above").into_rgb8()
    }
}

/// A sign in a training picture, and what it says if we know.
pub struct Placed {
    pub pixels: PixelBox,
    pub kind: Option<Kind>,
}

/// Pieces of real frames by what is in them.
#[derive(Default)]
pub struct Backgrounds {
    pub anywhere: Vec<Background>,
    /// With a real sign.
    pub signs: Vec<Background>,
    /// With something that is easily taken for a sign.
    pub others: Vec<Background>,
}

impl Backgrounds {
    /// The rare ones come up far more often than in the video.
    fn pick(&self, rng: &mut Rng) -> &Background {
        let group = match rng.f32() {
            x if x < 0.2 => &self.signs,
            x if x < 0.5 => &self.others,
            _ => &self.anywhere,
        };
        let group = if group.is_empty() { &self.anywhere } else { group };
        &group[rng.usize(..group.len())]
    }
}

impl fmt::Display for Backgrounds {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (anywhere, signs, others) = (self.anywhere.len(), self.signs.len(), self.others.len());
        write!(f, "{anywhere} backgrounds, {signs} with real signs, {others} with look-alikes")
    }
}

pub struct Scene {
    /// Rows of RGB, 0..=1.
    pub pixels: Vec<[f32; 3]>,
    pub signs: Vec<Placed>,
    pub unsure: Vec<PixelBox>,
}

impl Scene {
    pub fn to_image(&self) -> RgbImage {
        RgbImage::from_fn(SIDE as u32, SIDE as u32, |x, y| {
            image::Rgb(self.pixels[y as usize * SIDE + x as usize].map(|v| (v * 255.0) as u8))
        })
    }

    /// With its signs framed, to look at.
    pub fn framed(&self) -> RgbImage {
        let mut image = self.to_image();
        for [x, y, w, h] in self.signs.iter().map(|s| s.pixels) {
            let (left, top, right, bottom) = (x as u32, y as u32, (x + w) as u32, (y + h) as u32);
            let frame = (left..=right).flat_map(|x| [(x, top), (x, bottom)]);
            for (x, y) in frame.chain((top..=bottom).flat_map(|y| [(left, y), (right, y)])) {
                image.put_pixel(x.min(SIDE as u32 - 1), y.min(SIDE as u32 - 1), image::Rgb([0, 255, 0]));
            }
        }
        image
    }
}

pub struct Painter {
    signs: Vec<(Kind, Vec<Sprite>)>,
    invented: Vec<Sprite>,
    boards: Vec<Sprite>,
    backgrounds: Backgrounds,
    rng: Rng,
}

impl Painter {
    pub fn new(signs: Vec<(Kind, Vec<Sprite>)>, backgrounds: Backgrounds, seed: u64) -> Result<Self> {
        let mut rng = Rng::with_seed(seed);
        let invented = (0..INVENTED).map(|_| art::invented(&mut rng)).collect::<Result<_>>()?;
        let boards = (0..INVENTED).map(|_| art::board(&mut rng)).collect::<Result<_>>()?;
        Ok(Self { signs, invented, boards, backgrounds, rng })
    }

    pub fn scene(&mut self) -> Scene {
        let rng = &mut self.rng;
        let mut scene = cut(self.backgrounds.pick(rng), rng);
        let groups = [0, 1, 1, 1, 2, 2, 3][rng.usize(..7)];
        for _ in 0..groups {
            let is_board = rng.f32() < 0.25;
            let light = Light::random(rng);
            // Small signs are the hard and common case.
            let (low, high): (f32, f32) = if is_board { (16.0, 170.0) } else { (10.0, 130.0) };
            let height = low * (high / low).powf(rng.f32().powf(1.3));
            let x = rng.f32() * SIDE as f32;
            let mut y = rng.f32() * SIDE as f32 * 0.9;
            let shape = Shape::random(rng, height);
            if rng.f32() < 0.7 {
                pole(&mut scene.pixels, rng, x, y, height, &light);
            }
            let stack = if is_board { 1 } else { [1, 1, 1, 2, 2, 3][rng.usize(..6)] };
            for _ in 0..stack {
                // Every kind as often as any other, however many pictures it has.
                let (kind, pool) = match is_board {
                    true => (kinds::find("direction"), &self.boards),
                    false if rng.f32() < 0.3 => (None, &self.invented),
                    false => {
                        let (kind, pool) = &self.signs[rng.usize(..self.signs.len())];
                        (Some(*kind), pool)
                    }
                };
                let sprite = &pool[rng.usize(..pool.len())];
                // The back of a sign, or a blank plate, is no sign.
                let blank = (rng.f32() < 0.08).then(|| 0.2 + 0.4 * rng.f32());
                let found = paste(&mut scene.pixels, sprite, x, y, &shape, &light, blank);
                if let Some(found) = found {
                    // What it covers is no longer there to find.
                    let hidden = |Placed { pixels, .. }: &Placed| shared(pixels, &found) > 0.4 * pixels[2] * pixels[3];
                    let (gone, left): (Vec<_>, Vec<_>) = scene.signs.into_iter().partition(hidden);
                    scene.unsure.extend(gone.iter().map(|sign| sign.pixels));
                    scene.signs = left;
                    if blank.is_none() {
                        scene.signs.push(Placed { pixels: found, kind });
                    }
                }
                y += height * (1.03 + 0.15 * rng.f32());
            }
        }
        develop(&mut scene.pixels, rng);
        scene
    }
}

/// A random piece of a background, half of them mirrored.
fn cut(background: &Background, rng: &mut Rng) -> Scene {
    let room = BACKGROUND as usize - SIDE;
    let (left, top) = (rng.usize(..=room), rng.usize(..=room));
    let mirror = rng.bool();
    let image = background.image();
    let mut pixels = Vec::with_capacity(SIDE * SIDE);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let x = if mirror { SIDE - 1 - x } else { x };
            let p = image.get_pixel((left + x) as u32, (top + y) as u32);
            pixels.push(p.0.map(|v| f32::from(v) / 255.0));
        }
    }
    let shift = |boxes: &[PixelBox]| {
        boxes
            .iter()
            .filter_map(|[x, y, w, h]| {
                let x = if mirror { (left + SIDE) as f64 - x - w } else { x - left as f64 };
                clip([x, y - top as f64, *w, *h])
            })
            .collect::<Vec<_>>()
    };
    let (signs, unsure) = (shift(&background.signs), shift(&background.unsure));
    let signs = signs.into_iter().map(|pixels| Placed { pixels, kind: None }).collect();
    Scene { pixels, signs, unsure }
}

/// The part of a box inside the picture, if that is most of it.
fn clip([x, y, w, h]: PixelBox) -> Option<PixelBox> {
    let side = SIDE as f64;
    let (left, top) = (x.max(0.0), y.max(0.0));
    let (width, height) = ((x + w).min(side) - left, (y + h).min(side) - top);
    (width > 0.0 && height > 0.0 && width * height > 0.6 * w * h).then_some([left, top, width, height])
}

/// How a sign is lit: from sunlit to a dark shape against the sky, more or less in haze.
struct Light {
    gain: [f32; 3],
    haze: f32,
    fade: f32,
}

impl Light {
    fn random(rng: &mut Rng) -> Self {
        let gain = if rng.f32() < 0.3 { 0.12 + 0.3 * rng.f32() } else { 0.4 + 0.6 * rng.f32() };
        Self {
            gain: [0, 1, 2].map(|_| gain * (0.88 + 0.24 * rng.f32())),
            haze: 0.55 * rng.f32().powi(2),
            fade: 0.6 * rng.f32().powi(2),
        }
    }

    fn apply(&self, colour: [f32; 3], behind: [f32; 3]) -> [f32; 3] {
        let grey = colour.iter().sum::<f32>() / 3.0;
        [0, 1, 2].map(|i| {
            let lit = (colour[i] + (grey - colour[i]) * self.fade) * self.gain[i] + 0.03;
            lit + (behind[i] - lit) * self.haze
        })
    }
}

struct Shape {
    height: f32,
    /// Narrowed by looking from the side.
    squeeze: f32,
    /// Sideways per pixel down, and the reverse.
    lean: (f32, f32),
    blur: f32,
}

impl Shape {
    fn random(rng: &mut Rng, height: f32) -> Self {
        let mut around = |by: f32| (rng.f32() - 0.5) * 2.0 * by;
        let lean = (around(0.08), around(0.08));
        let squeeze = 1.0 - 0.45 * rng.f32().powi(2);
        Self { height, squeeze, lean, blur: 1.0 + 1.2 * rng.f32() }
    }
}

/// Draws a sprite around its top centre. Returns its box, if most of it is in the picture.
fn paste(
    pixels: &mut [[f32; 3]],
    sprite: &Sprite,
    x: f32,
    y: f32,
    shape: &Shape,
    light: &Light,
    blank: Option<f32>,
) -> Option<PixelBox> {
    let (height, width) = (shape.height, shape.height * sprite.aspect() * shape.squeeze);
    let (centre, middle) = (x, y + height / 2.0);
    let reach = (width + height) * 0.6 + 2.0;
    let range = |at: f32| ((at - reach).max(0.0) as usize, (at + reach).clamp(0.0, SIDE as f32) as usize);
    let ((x0, x1), (y0, y1)) = (range(centre), range(middle));
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let around = [(x0 + x1) / 2, x0, x1 - 1].map(|x| pixels[(y0 + y1) / 2 * SIDE + x]);
    let behind = [0, 1, 2].map(|i| around.iter().map(|p| p[i]).sum::<f32>() / 3.0);
    for py in y0..y1 {
        for px in x0..x1 {
            // Two by two samples per pixel.
            let mut sum = [0.0; 4];
            for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let (dx, dy) = (px as f32 + dx - centre, py as f32 + dy - middle);
                let u = (dx - dy * shape.lean.0) / width + 0.5;
                let v = (dy - dx * shape.lean.1) / height + 0.5;
                let colour = sprite.sample(u, v, height / shape.blur);
                for (s, c) in sum.iter_mut().zip(colour) {
                    *s += c / 4.0;
                }
            }
            let alpha = sum[3];
            if alpha > 0.004 {
                let colour = blank.map_or([0, 1, 2].map(|i| sum[i] / alpha), |grey| [grey; 3]);
                let lit = light.apply(colour, behind);
                let under = &mut pixels[py * SIDE + px];
                *under = [0, 1, 2].map(|i| under[i] + (lit[i] - under[i]) * alpha);
            }
        }
    }
    let (w, h) = (width + height * shape.lean.0.abs(), height + width * shape.lean.1.abs());
    clip([centre - w / 2.0, middle - h / 2.0, w, h].map(f64::from))
}

fn pole(pixels: &mut [[f32; 3]], rng: &mut Rng, x: f32, y: f32, height: f32, light: &Light) {
    let half = (height * 0.05).max(0.6);
    let grey = 0.3 + 0.4 * rng.f32();
    let end = y + height * (2.0 + 3.0 * rng.f32());
    for py in (y + height * 0.5).max(0.0) as usize..end.clamp(0.0, SIDE as f32) as usize {
        for px in (x - half).max(0.0) as usize..=((x + half).max(0.0) as usize).min(SIDE - 1) {
            let under = &mut pixels[py * SIDE + px];
            *under = light.apply([grey; 3], *under);
        }
    }
}

/// Differences between cameras and weather, for the whole picture.
fn develop(pixels: &mut [[f32; 3]], rng: &mut Rng) {
    let gain = [0, 1, 2].map(|_| 0.92 + 0.16 * rng.f32());
    let (exposure, gamma) = (0.7 + 0.6 * rng.f32(), 0.8 + 0.5 * rng.f32());
    let noise = 0.02 * rng.f32();
    for p in pixels {
        let grain = (rng.f32() + rng.f32() - 1.0) * noise;
        *p = [0, 1, 2].map(|i| ((p[i] * exposure * gain[i]).max(0.0).powf(gamma) + grain).clamp(0.0, 1.0));
    }
}
