//! One camera-local scene. Coordinates are metres right, up from the road, and ahead.

pub mod depth;
pub(crate) mod surfaces;

use std::collections::BTreeMap;

use burn::tensor::Device;
use image::RgbImage;
use serde::Serialize;

use crate::camera::{self, PixelBox};
use crate::ground::{COLUMN, COLUMNS, NEAR, ROW, ROWS, View, place};
use crate::judge::{Crop, Judge, verdict};
use crate::kinds;
use crate::model::{Finder, overlap};
use crate::paint::{COARSE, Paint, Reader};
use crate::roadside::{self, Structure};
use crate::segment::SIGN;

const W: usize = camera::SIZE.0 as usize;
const H: usize = camera::SIZE.1 as usize;

#[derive(Serialize)]
pub struct Scene {
    camera: Camera,
    mask_geometry: bool,
    signs: Vec<Sign>,
    learned_depth: bool,
    // The worker returns both variants to switch instantly. Save only the selected one.
    #[serde(skip_serializing_if = "Option::is_none")]
    learned_signs: Option<Vec<Sign>>,
    structures: Vec<Structure>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    surfaces: surfaces::Ground,
    /// Opposite corners of paint cells [left, far, right, near] on the road.
    markings: BTreeMap<&'static str, Vec<[f64; 4]>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Scene {
    pub fn select_depth(&mut self) {
        if let Some(signs) = self.learned_signs.take() {
            self.signs = signs;
            self.learned_depth = true;
        }
    }
}

#[derive(Serialize)]
struct Camera {
    centre: [f64; 2],
    focal: f64,
    height: f64,
    size: (u32, u32),
}

#[derive(Clone, Serialize)]
struct Sign {
    pixels: PixelBox,
    score: f32,
    kind: Option<&'static str>,
    centre: [f64; 3],
    width: f64,
    height: f64,
    depth_error: f64,
    wall_limited: bool,
    /// Index of the uppermost face among signs on a shared support.
    #[serde(skip_serializing_if = "Option::is_none")]
    stack: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plate: Option<Plate>,
}

/// A supplementary panel has no inferred wording. It shares its parent's depth.
#[derive(Clone, Serialize)]
struct Plate {
    pixels: PixelBox,
    centre: [f64; 3],
    width: f64,
    height: f64,
    depth_error: f64,
}

impl Plate {
    fn new(pixels: PixelBox, depth: f64, depth_error: f64) -> Self {
        let [x, y, w, h] = pixels;
        Self {
            pixels,
            centre: camera::at_depth([x + w / 2., y + h / 2.], depth),
            width: camera::length(w, depth),
            height: camera::length(h, depth),
            depth_error,
        }
    }
}

impl Sign {
    fn new(pixels: PixelBox, score: f32, kind: Option<kinds::Kind>) -> Self {
        let [x, y, w, h] = pixels;
        // Depth from apparent size. The size prior is much less certain for direction boards.
        let (height, noise) = kinds::height(kind);
        let z = camera::FOCAL * height / h;
        let centre = camera::at_depth([x + w / 2.0, y + h / 2.0], z);
        Self {
            pixels,
            score,
            kind: kind.map(|i| kinds::KINDS[i]),
            centre,
            width: camera::length(w, z),
            height,
            depth_error: z * noise.hypot(2.0 / h),
            wall_limited: false,
            stack: None,
            plate: None,
        }
    }

    /// Require agreement between mask and detector at the centre of the face.
    fn anchor(&self, labels: &[u8]) -> Option<(usize, usize)> {
        let [x, y, w, h] = self.pixels;
        let u = (x + w / 2.) as usize;
        let v = (y + h / 2.) as usize;
        (self.score >= 0.8 && w >= 18. && u < W && v < H && labels[v * W + u] == SIGN).then_some((u, v))
    }

    /// Look below the face for a separate, wide and nearly solid sign region.
    fn panel(&self, labels: &[u8]) -> Option<Plate> {
        let (u, v) = self.anchor(labels)?;
        let [_, y, w, h] = self.pixels;
        let gap = (v..H).find(|&j| labels[j * W + u] != SIGN)?;
        if (gap as f64 - y - h).abs() > h * 0.25 {
            return None;
        }
        let top = (gap..H.min(gap + 6)).find(|&j| labels[j * W + u] == SIGN)?;
        let end = (top..H).find(|&j| labels[j * W + u] != SIGN)?;
        let row = (top + end) / 2 * W;
        let left = (0..u).rev().find(|&i| labels[row + i] != SIGN)? + 1;
        let right = (u..W).find(|&i| labels[row + i] != SIGN)?;
        let (width, height) = ((right - left) as f64, (end - top) as f64);
        let cx = left as f64 + width / 2.;
        if height < 4.
            || !(1.6..=6.).contains(&(width / height))
            || !(0.6..=1.3).contains(&(width / w))
            || (cx - u as f64).abs() > w * 0.15
        {
            return None;
        }
        let count: usize =
            (top..end).map(|j| labels[j * W + left..j * W + right].iter().filter(|&&c| c == SIGN).count()).sum();
        if (count as f64) < 0.85 * width * height {
            return None;
        }
        Some(Plate::new([left as f64, top as f64, width, height], self.centre[2], self.depth_error))
    }

    fn immediately_above(&self, lower: &Self) -> bool {
        let [x, y, w, h] = self.pixels;
        let [l, t, width, _] = lower.pixels;
        let bottom = self.plate.as_ref().map_or(y + h, |p| p.pixels[1] + p.pixels[3]);
        let size = w.min(width);
        size >= 0.75 * w.max(width)
            && (x + w / 2. - l - width / 2.).abs() < 0.12 * size
            && (t - bottom).abs() < 0.15 * size
            && (self.centre[2] - lower.centre[2]).abs() <= self.depth_error.min(lower.depth_error)
    }

    fn place_at(&mut self, depth: f64) {
        self.depth_error = self.depth_error.hypot(self.centre[2] - depth);
        self.project_at(depth);
    }

    fn project_at(&mut self, depth: f64) {
        let [x, y, w, h] = self.pixels;
        self.centre = camera::at_depth([x + w / 2., y + h / 2.], depth);
        self.width = camera::length(w, depth);
        self.height = camera::length(h, depth);
        if let Some(plate) = &mut self.plate {
            *plate = Plate::new(plate.pixels, depth, self.depth_error);
        }
    }

    /// A visible board should not sit behind an opaque wall. Intersect rays through
    /// the lower part of its face with each wall, leaving clearance for thickness.
    fn keep_visible(&mut self, structures: &[Structure]) {
        let [x, y, w, h] = self.pixels;
        let prior = self.centre[2];
        let mut depth = prior;
        for wall in structures.iter().filter(|s| s.kind == roadside::Kind::Wall) {
            let [[ax, _, az], [bx, _, bz]] = wall.base;
            for u in [x, x + w / 2., x + w] {
                let slope = (u - camera::CENTRE[0]) / camera::FOCAL;
                let a = ax - slope * az;
                let b = bx - slope * bz;
                let t = a / (a - b);
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let hit = az + t * (bz - az);
                if (0.0..=wall.height).contains(&camera::height(y + 0.75 * h, hit)) {
                    depth = depth.min(hit * 0.94);
                }
            }
        }
        if depth < prior {
            self.wall_limited = true;
            self.place_at(depth);
        }
    }
}

/// Use the nearest compatible depth so no face moves back through a wall.
fn align(signs: &mut [Sign], group: &[usize]) {
    let depth = group.iter().map(|&i| signs[i].centre[2]).fold(f64::INFINITY, f64::min);
    for &i in group {
        signs[i].stack = Some(group[0]);
        signs[i].place_at(depth);
    }
}

/// Identify a shared support once. Changing the depth estimator should
/// move the assembly together, even if the two face sizes disagree.
fn stacks(signs: &mut [Sign], mut learned: Option<&mut [Sign]>, labels: &[u8]) {
    let mut candidates: Vec<_> = (0..signs.len())
        .filter(|&i| !matches!(signs[i].kind, None | Some("direction")) && signs[i].anchor(labels).is_some())
        .collect();
    candidates.sort_by(|&a, &b| signs[b].pixels[1].total_cmp(&signs[a].pixels[1]));
    while let Some(top) = candidates.pop() {
        let mut group = vec![top];
        let mut above = top;
        while let Some(next) = candidates.iter().rposition(|&i| signs[above].immediately_above(&signs[i])) {
            above = candidates.remove(next);
            group.push(above);
        }
        if group.len() > 1 {
            align(signs, &group);
            if let Some(adjusted) = learned.as_deref_mut() {
                align(adjusted, &group);
            }
        }
    }
}

fn painted(cells: &[Paint], x: i32, y: i32) -> bool {
    let Some([right, _, ahead]) = camera::contact([x as f64, y as f64]) else { return false };
    let row = (ROWS as f64 - (ahead - NEAR) / ROW).floor() as i32;
    let col = (right / COLUMN + COLUMNS as f64 / 2.0).floor() as i32;
    (0..ROWS as i32).contains(&row)
        && (0..COLUMNS as i32).contains(&col)
        && cells[row as usize / COARSE * (COLUMNS / COARSE) + col as usize / COARSE] != Paint::Nothing
}

fn faces(image: &RgbImage, finder: &Finder, judge: &Judge) -> Vec<Sign> {
    let device = Device::flex();
    let crops: Vec<_> = finder.find(image, 0.15, &device).iter().map(|(pixels, _)| Crop::new(image, pixels)).collect();
    let mut opinions = judge.look(&crops, &device);
    opinions.sort_by(|a, b| b.score().total_cmp(&a.score()));
    let mut signs: Vec<Sign> = Vec::new();
    for opinion in opinions {
        if opinion.score() >= 0.1 && signs.iter().all(|s| overlap(&s.pixels, &opinion.pixels) < 0.4) {
            signs.push(Sign::new(opinion.pixels, opinion.score(), verdict(&[&opinion]).kind));
        }
    }
    signs
}

fn constrain(signs: &mut [Sign], mut learned: Option<&mut [Sign]>, structures: &[Structure], mask: Option<&[u8]>) {
    for faces in std::iter::once(&mut *signs).chain(learned.as_deref_mut()) {
        for sign in faces.iter_mut() {
            sign.keep_visible(structures);
        }
    }
    if let Some(labels) = mask {
        for i in 0..signs.len() {
            signs[i].plate = signs[i]
                .panel(labels)
                .filter(|p| !signs.iter().any(|s| s.score >= 0.5 && overlap(&p.pixels, &s.pixels) > 0.4));
            if let Some(adjusted) = learned.as_deref_mut() {
                let face = &mut adjusted[i];
                face.plate = signs[i].plate.as_ref().map(|p| Plate::new(p.pixels, face.centre[2], face.depth_error));
            }
        }
        stacks(signs, learned, labels);
    }
}

pub fn extract(
    image: &RgbImage,
    finder: &Finder,
    judge: &Judge,
    reader: &Reader,
    depth: Option<&depth::Depth>,
    mask: Option<&[u8]>,
) -> anyhow::Result<Scene> {
    camera::check_size(image.dimensions())?;
    let mut signs = faces(image, finder, judge);
    let cells = reader.read(&View::new(image), &Device::flex());
    let structures = match mask {
        Some(labels) => roadside::reconstruct(image, labels)?,
        None => roadside::detect(image, |x, y| painted(&cells, x, y)),
    };
    let mut learned_signs = depth.map(|net| {
        let mut adjusted = signs.clone();
        net.apply(&mut adjusted);
        adjusted
    });
    constrain(&mut signs, learned_signs.as_deref_mut(), &structures, mask);
    let mut markings = BTreeMap::new();
    for (i, kind) in cells.into_iter().enumerate() {
        if kind == Paint::Nothing {
            continue;
        }
        let row = i / (COLUMNS / COARSE) * COARSE;
        let col = i % (COLUMNS / COARSE) * COARSE;
        let [left, far] = place(row as f64, col as f64);
        let [right, near] = place((row + COARSE) as f64, (col + COARSE) as f64);
        markings.entry(kind.name()).or_insert_with(Vec::new).push([left, far, right, near]);
    }
    let camera = Camera { centre: camera::CENTRE, focal: camera::FOCAL, height: camera::HEIGHT, size: camera::SIZE };
    let surfaces = mask.map(surfaces::project).unwrap_or_default();
    Ok(Scene {
        camera,
        mask_geometry: mask.is_some(),
        signs,
        structures,
        markings,
        surfaces,
        learned_depth: false,
        learned_signs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_faces_share_depth_across_a_plate_and_keep_their_projection() {
        let mut mask = vec![0; W * H];
        for y in 80..180 {
            if !matches!(y, 120 | 136) {
                mask[y * W + 50..y * W + 90].fill(SIGN);
            }
        }
        let make = |x, y, h| Sign::new([x, y, 40., h], 0.95, kinds::find("yield"));
        let mut faces = [make(50., 137., 43.), make(50., 80., 40.), make(50., 180., 40.)];
        faces[1].plate = faces[1].panel(&mask);
        let prior_error = faces[1].depth_error;
        assert!(!faces[1].immediately_above(&make(65., 137., 43.)));
        assert!(!faces[1].immediately_above(&make(50., 137., 24.)));
        let mut learned = faces.clone();
        learned[0].project_at(50.);
        learned[1].project_at(33.);
        constrain(&mut faces, Some(&mut learned), &[], Some(&mask));
        assert_eq!(learned[0].stack, Some(1));
        assert_eq!(learned[0].centre[2], 33.);
        assert_eq!(learned[1].plate.as_ref().unwrap().centre[2], 33.);
        assert_eq!(faces[0].stack, Some(1));
        assert_eq!(faces[1].stack, Some(1));
        assert!(faces[2].stack.is_none());
        let z = faces[0].centre[2];
        assert_eq!(faces[1].centre[2], z);
        assert!(faces[1].depth_error > prior_error);
        assert!((faces[1].height * camera::FOCAL / z - 40.).abs() < 1e-8);
        let plate = faces[1].plate.as_ref().unwrap();
        assert_eq!(plate.centre[2], z);
        assert_eq!(plate.depth_error, faces[1].depth_error);
        assert!((plate.height * camera::FOCAL / z - 15.).abs() < 1e-8);
    }

    #[test]
    fn additional_panel_needs_a_gap_and_a_wide_face() {
        let w = camera::SIZE.0 as usize;
        let mut mask = vec![0; w * camera::SIZE.1 as usize];
        let sign = Sign::new([50., 80., 40., 40.], 0.9, None);
        for y in 80..136 {
            mask[y * w + 50..y * w + 90].fill(SIGN);
        }
        assert!(sign.panel(&mask).is_none());
        mask[120 * w..121 * w].fill(0);
        let panel = sign.panel(&mask).unwrap();
        assert_eq!(panel.pixels, [50., 121., 40., 15.]);
        assert_eq!(panel.centre[2], sign.centre[2]);
        for y in 136..161 {
            mask[y * w + 50..y * w + 90].fill(SIGN);
        }
        assert!(sign.panel(&mask).is_none());
    }
    #[test]
    fn only_occluding_walls_limit_depth_and_preserve_image_size() {
        let mut sign = Sign::new([945., 438., 40., 40.], 0.9, kinds::find("no_stopping"));
        let mut wall = Structure {
            kind: roadside::Kind::Wall,
            striped: false,
            base: [[4., 0., 50.], [4., 0., 10.]],
            height: 0.8,
            width: 0.2,
            depth_error: [0.; 2],
        };
        sign.keep_visible(std::slice::from_ref(&wall));
        assert!(!sign.wall_limited);
        wall.height = 3.;
        sign.keep_visible(&[wall]);
        assert!(sign.wall_limited && sign.centre[2] < 20.);
        assert!((sign.height * camera::FOCAL / sign.centre[2] - 40.).abs() < 1e-8);
    }
    #[test]
    fn road_and_sign_round_trip_at_the_camera() {
        assert!(camera::contact(camera::CENTRE).is_none());
        let pixel = camera::on_road(-2.0, 20.0);
        let [x, y, z] = camera::contact(pixel).unwrap();
        assert!((x + 2.).abs() < 1e-8 && y == 0.0 && (z - 20.).abs() < 1e-8);
        let sign = Sign::new([300., 200., 60., 80.], 0.9, kinds::find("yield"));
        let [x, y, z] = sign.centre;
        assert!((camera::CENTRE[0] + x * camera::FOCAL / z - 330.).abs() < 1e-8);
        assert!((camera::CENTRE[1] + (camera::HEIGHT - y) * camera::FOCAL / z - 240.).abs() < 1e-8);
        assert!((sign.width * camera::FOCAL / z - 60.).abs() < 1e-8);
        assert!(sign.depth_error > 0.0);
    }
}
