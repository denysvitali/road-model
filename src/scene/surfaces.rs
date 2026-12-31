//! Visible ground polygons. Keep separate rings at holes, occlusions and
//! disconnected patches. Nothing is extrapolated behind a car or wall.
use super::{H, W};
use crate::camera;
use crate::geometry::simplify_ring;
use crate::roadside::depth_error;
use crate::segment::{BOLLARD, MANHOLE, PAINT, PARKING, POLE, ROAD, SIDEWALK, VERGE};

/// Per material, closed rings of [right, ahead, depth sensitivity] in metres.
/// Fill all rings of a material together using the even-odd rule.
pub(super) type Ground = std::collections::BTreeMap<&'static str, Vec<Vec<[f32; 3]>>>;

const STEP: usize = 4;
const COLS: usize = W / STEP;
// Round up to the next cell below the camera's unreliable horizon band.
const TOP: usize = (camera::CENTRE[1] as usize + 30).div_ceil(STEP) * STEP;
const ROWS: usize = (H - TOP) / STEP;
pub(crate) const NAMES: [&str; 4] = ["road", "sidewalk", "verge", "parking"];
const POST: u8 = 5;

fn material(label: u8) -> u8 {
    match label {
        ROAD | PAINT | MANHOLE => 1,
        SIDEWALK => 2,
        VERGE => 3,
        PARKING => 4,
        BOLLARD | POLE => POST,
        _ => 0,
    }
}

fn grid(mask: &[u8]) -> Vec<u8> {
    let mut cells = vec![0; ROWS * COLS];
    for (i, cell) in cells.iter_mut().enumerate() {
        let left = i % COLS * STEP;
        let top = TOP + i / COLS * STEP;
        let mut votes = [0; 6];
        for y in top..top + STEP {
            let start = y * W + left;
            for &v in &mask[start..start + STEP] {
                votes[usize::from(material(v))] += 1;
            }
        }
        *cell = (0..votes.len()).max_by_key(|&j| votes[j]).unwrap() as u8;
    }
    // Uprights project into long gaps on the ground plane. Interpolate only
    // across a narrow post flanked by the same ground material on both sides.
    for (y, row) in cells.as_chunks_mut::<COLS>().0.iter_mut().enumerate() {
        let below = (TOP + y * STEP) as f64 - camera::CENTRE[1];
        let mut x = 0;
        while x < COLS {
            if row[x] != POST {
                x += 1;
                continue;
            }
            let left = x;
            while x < COLS && row[x] == POST {
                x += 1;
            }
            let pixels = (x - left) * STEP;
            if left > 0
                && x < COLS
                && row[x] != 0
                && row[x] == row[left - 1]
                && pixels <= 56
                && pixels as f64 * camera::HEIGHT / below <= 0.75
            {
                let material = row[x];
                row[left..x].fill(material);
            }
        }
    }
    cells
}

/// For every exposed cell side store a directed half-edge in screen order.
/// At a shared corner turn right first, keeping diagonal components separate.
fn contours(cells: &[u8], class: u8) -> Vec<Vec<[f64; 2]>> {
    const STRIDE: usize = COLS + 1;
    let mut edges = vec![0u8; STRIDE * (ROWS + 1)];
    for (i, &material) in cells.iter().enumerate() {
        if material != class {
            continue;
        }
        let (x, y) = (i % COLS, i / COLS);
        let a = y * STRIDE + x;
        if y == 0 || cells[i - COLS] != class {
            edges[a] |= 1;
        }
        if x + 1 == COLS || cells[i + 1] != class {
            edges[a + 1] |= 2;
        }
        if y + 1 == ROWS || cells[i + COLS] != class {
            edges[a + STRIDE + 1] |= 4;
        }
        if x == 0 || cells[i - 1] != class {
            edges[a + STRIDE] |= 8;
        }
    }
    let mut rings = vec![];
    for start in 0..edges.len() {
        while edges[start] != 0 {
            let mut at = start;
            let mut dir = edges[start].trailing_zeros() as usize;
            let mut ring = vec![];
            loop {
                let x = (at % STRIDE) * STEP;
                let y = TOP + at / STRIDE * STEP;
                ring.push([x as f64, y as f64]);
                edges[at] &= !(1 << dir);
                at = match dir {
                    0 => at + 1,
                    1 => at + STRIDE,
                    2 => at - 1,
                    _ => at - STRIDE,
                };
                if at == start {
                    break;
                }
                dir = [(dir + 1) % 4, dir, (dir + 3) % 4]
                    .into_iter()
                    .find(|d| edges[at] & (1 << d) != 0)
                    .expect("closed boundary");
            }
            if ring.len() >= 10 {
                let simple = simplify_ring(&ring, 3.);
                if simple.len() >= 3 {
                    rings.push(simple);
                }
            }
        }
    }
    rings
}

pub(super) fn project(mask: &[u8]) -> Ground {
    let cells = grid(mask);
    let vertex = |pixel| {
        let [x, _, z] = camera::contact(pixel).expect("below horizon band");
        [x, z, depth_error(z)].map(|v| ((v * 100.).round() / 100.) as f32)
    };
    let mut out = Ground::new();
    for (i, name) in NAMES.iter().enumerate() {
        let rings = contours(&cells, i as u8 + 1);
        if !rings.is_empty() {
            out.insert(name, rings.into_iter().map(|r| r.into_iter().map(vertex).collect()).collect());
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn materials(mask: &[u8]) -> Vec<u8> {
    mask[TOP * W..].iter().copied().map(material).collect()
}

/// Rasterize the exported polygons from the original viewpoint. Keep the
/// browser's fill rule, drawing order and coordinate rounding in the score.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn reproject(mask: &[u8]) -> Vec<u8> {
    use resvg::tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Transform};
    let mut image = Pixmap::new(W as u32, (H - TOP) as u32).unwrap();
    for (name, rings) in project(mask) {
        let id = NAMES.iter().position(|&n| n == name).unwrap() + 1;
        let mut path = PathBuilder::new();
        for ring in rings {
            for (i, [x, z, _]) in ring.into_iter().enumerate() {
                let [u, v] = camera::on_road(x.into(), z.into());
                if i == 0 {
                    path.move_to(u as f32, (v - TOP as f64) as f32);
                } else {
                    path.line_to(u as f32, (v - TOP as f64) as f32);
                }
            }
            path.close();
        }
        let mut paint = Paint { anti_alias: false, ..Paint::default() };
        paint.set_color_rgba8(id as u8, 0, 0, 255);
        image.fill_path(&path.finish().unwrap(), &paint, FillRule::EvenOdd, Transform::identity(), None);
    }
    image.pixels().iter().map(|p| p.red()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{VEHICLE, WALL};

    #[test]
    fn only_bridge_thin_posts_between_matching_surfaces() {
        let mut mask = vec![ROAD; W * H];
        for row in mask.as_chunks_mut::<W>().0 {
            row[32..56].fill(BOLLARD);
            row[100..108].fill(POLE);
            row[108..152].fill(VERGE);
            row[200..216].fill(VEHICLE);
            row[300..380].fill(BOLLARD);
        }
        let cells = grid(&mask);
        let at = |x: usize, y: usize| cells[(y - TOP) / STEP * COLS + x / STEP];
        assert_eq!(at(40, 700), 1);
        assert_eq!(at(40, TOP), POST);
        assert_eq!(at(104, 700), POST);
        assert_eq!(at(208, 700), 0);
        assert_eq!(at(320, 700), POST);
    }

    #[test]
    fn holes_and_diagonally_touching_patches_remain_separate() {
        let mut mask = vec![WALL; W * H];
        for y in 600..680 {
            mask[y * W + 100..y * W + 180].fill(ROAD);
            mask[(y + 80) * W + 180..(y + 80) * W + 260].fill(ROAD);
            if (620..660).contains(&y) {
                mask[y * W + 120..y * W + 160].fill(VEHICLE);
            }
        }
        let ground = project(&mask);
        assert_eq!(ground.len(), 1);
        assert_eq!(ground["road"].len(), 3);
        let pixels = reproject(&mask);
        assert_eq!(pixels[(640 - TOP) * W + 105], 1);
        assert_eq!(pixels[(640 - TOP) * W + 140], 0);
        for ring in &ground["road"] {
            assert_eq!(ring.len(), 4);
            assert!(ring.iter().all(|p| p[2] > 0.));
        }
    }

    #[test]
    fn painted_road_keeps_its_surface_and_reprojects_to_the_safe_band() {
        let mut mask = vec![ROAD; W * H];
        for row in mask.as_chunks_mut::<W>().0 {
            row[..40].fill(VERGE);
            row[40..80].fill(SIDEWALK);
            row[600..700].fill(PAINT);
            row[1200..].fill(PARKING);
        }
        let ground = project(&mask);
        assert_eq!(ground.len(), 4);
        assert_eq!(ground["road"].len(), 1);
        assert_eq!(ground["road"][0].len(), 4);
        for &[x, z, _] in &ground["road"][0] {
            let [u, v] = camera::on_road(x as f64, z as f64);
            assert!((u - 80.).abs() < 2.5 || (u - 1200.).abs() < 2.5);
            assert!((v - TOP as f64).abs() < 1. || (v - H as f64).abs() < 1.);
        }
    }
}
