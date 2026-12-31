//! Recover narrow features lost when sampling and smoothing the class grid.
use super::{POLE, SIGN, SKY};
use image::RgbImage;

fn luminance(image: &RgbImage) -> Vec<i32> {
    image
        .as_raw()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let [r, g, b] = p.map(i32::from);
            (r + 2 * g + b) / 4
        })
        .collect()
}

/// A single class can cover several boards on the same support. A gap must
/// span almost the entire stack and be darker than the boards on both sides.
/// Limit this to stacks taller than a single face and a common background.
fn boards(light: &[i32], labels: &mut [u8], w: usize) {
    let h = labels.len() / w;
    let mut gaps = Vec::new();
    for y in 3..h - 3 {
        let mut x = 1;
        while x < w - 1 {
            let start = y * w + x;
            if labels[start] != SIGN || labels[start - 1] == SIGN {
                x += 1;
                continue;
            }
            let left = x;
            while x < w && labels[y * w + x] == SIGN {
                x += 1;
            }
            let width = x - left;
            if width < 18 || x == w || labels[start - 1] != labels[start + width] {
                continue;
            }
            let centre = left + width / 2;
            let above = (0..y).rev().take_while(|v| labels[v * w + centre] == SIGN).count();
            let below = (y + 1..h).take_while(|v| labels[v * w + centre] == SIGN).count();
            if above.min(below) < width / 4 || above + below < width * 5 / 4 {
                continue;
            }
            let mut score = 0;
            for i in start..start + width {
                let a = light[i - 2 * w].max(light[i - 3 * w]);
                let b = light[i + 2 * w].max(light[i + 3 * w]);
                score += (a.min(b) - light[i]).clamp(0, 16);
            }
            if score > width as i32 * 11 {
                gaps.push((score, y, left, x));
            }
        }
    }
    gaps.sort_unstable_by_key(|g| std::cmp::Reverse(g.0));
    for (_, y, left, right) in gaps {
        let centre = (left + right) / 2;
        if (y - 3..=y + 3).all(|v| labels[v * w + centre] == SIGN) {
            let background = labels[y * w + left - 1];
            labels[y * w + left..y * w + right].fill(background);
        }
    }
}

/// Aggregate the pole logit margin along five near-vertical directions.
/// Support must persist for many rows. A single confident cell shouldn't
/// be able to turn an unrelated edge into a shaft.
pub(super) fn align(scores: &mut [f32], w: usize, h: usize) {
    let n = w * h;
    let offset = POLE as usize * n;
    let mut margin = vec![f32::NEG_INFINITY; n];
    for (c, plane) in scores.chunks_exact(n).enumerate() {
        if c != POLE as usize {
            for (v, &score) in margin.iter_mut().zip(plane) {
                *v = v.max(score);
            }
        }
    }
    for (i, m) in margin.iter_mut().enumerate() {
        *m = scores[offset + i] - *m;
    }
    for (i, &m) in margin.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        if m < -8. || x < 3 || x + 3 >= w {
            continue;
        }
        let mut best = 0f32;
        for tilt in -2..=2 {
            let mut vote = 0.;
            for step in -8isize..=8 {
                let row = y.saturating_add_signed(step * 4).min(h - 1);
                let col = x.saturating_add_signed((step * tilt + 4).div_euclid(8));
                let j = row * w + col;
                let support = margin[j].max(margin[j - 1].max(margin[j + 1]) - 0.55);
                vote += (support + 2.).clamp(0., 3.);
            }
            best = best.max(vote / 17.);
        }
        scores[offset + i] += (best - 1.5) * 2.;
    }
}

/// Join two narrow, aligned segments of the same upright through a gap.
/// Both ends must already have support. Never paint over a vehicle or board.
fn bridge(labels: &[u8], w: usize) -> Vec<u8> {
    let h = labels.len() / w;
    let mut result = labels.to_vec();
    let span = |i: usize| {
        let mut l = i;
        let mut r = i;
        while !l.is_multiple_of(w) && labels[l - 1] == POLE {
            l -= 1;
        }
        while r % w + 1 < w && labels[r + 1] == POLE {
            r += 1;
        }
        ((l % w + r % w) / 2, r + 1 - l)
    };
    for i in 6 * w..labels.len().saturating_sub(6 * w) {
        if labels[i] != POLE || labels[i + w] == POLE || labels[i - 6 * w] != POLE {
            continue;
        }
        let (x, a) = span(i);
        if i % w != x || a > 16 || x < 12 || x + 12 >= w {
            continue;
        }
        let y = i / w;
        for step in 2..=130.min(h - 7 - y) {
            let d = 1 + step / 16;
            let j = i + w * step;
            let Some(hit) = (j - d..=j + d).filter(|&k| labels[k] == POLE).min_by_key(|&k| k.abs_diff(j)) else {
                continue;
            };
            let (u, b) = span(hit);
            if b > 16 || x.abs_diff(u) > d + 1 || labels[(y + step + 6) * w + u] != POLE {
                continue;
            }
            for t in 1..step {
                let mid = (x * (step - t) + u * t + step / 2) / step;
                let width = ((a * (step - t) + b * t + step / 2) / step).clamp(2, 7);
                let left = mid.saturating_sub((width - 1) / 2).min(w - width);
                let p = (y + t) * w + left;
                for k in p..p + width {
                    if matches!(labels[k], SKY | 2 | 3 | 4 | 5) {
                        result[k] = POLE;
                    }
                }
            }
            break;
        }
    }
    result
}

pub(super) fn finish(image: &RgbImage, labels: &[u8]) -> Vec<u8> {
    let w = image.width() as usize;
    let mut out = bridge(labels, w);
    boards(&luminance(image), &mut out, w);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{CLASSES, VEHICLE};

    #[test]
    fn split_at_full_width_gaps_but_not_text_or_short_faces() {
        let w = 100;
        let mut labels = vec![SKY; w * 120];
        let mut light = vec![160; w * 120];
        for y in 8..112 {
            labels[y * w + 10..y * w + 42].fill(SIGN);
            if y < 40 {
                labels[y * w + 60..y * w + 92].fill(SIGN);
            }
        }
        for y in [26, 73] {
            light[y * w + 10..y * w + 42].fill(90);
        }
        light[26 * w + 60..26 * w + 92].fill(80);
        light[42 * w + 16..42 * w + 32].fill(50);
        boards(&light, &mut labels, w);
        assert_eq!(labels.iter().filter(|&&v| v == SIGN).count(), 32 * (104 - 2 + 32));
        assert_eq!(labels[26 * w + 10], SKY);
        assert_eq!(labels[73 * w + 41], SKY);
        assert_eq!(labels[42 * w + 20], SIGN);
        assert_eq!(labels[26 * w + 64], SIGN);
    }

    #[test]
    fn bridge_requires_two_anchors_and_respects_occlusion() {
        let w = 96;
        let mut labels = vec![SKY; w * 150];
        for y in 0..30 {
            labels[y * w + 20..y * w + 24].fill(POLE);
            labels[y * w + 61..y * w + 64].fill(POLE);
            labels[(y + 99) * w + 23..(y + 99) * w + 26].fill(POLE);
        }
        labels[70 * w..71 * w].fill(VEHICLE);
        let result = bridge(&labels, w);
        assert_eq!(result[60 * w + 23], POLE);
        assert_eq!(result[60 * w + 62], SKY);
        assert_eq!(result[70 * w + 23], VEHICLE);
    }

    #[test]
    fn a_slanted_run_outvotes_an_isolated_cell() {
        let (w, h) = (64, 96);
        let n = w * h;
        let mut scores = vec![0.; CLASSES * n];
        let index = |x, y| POLE as usize * n + y * w + x;
        scores[POLE as usize * n..(POLE as usize + 1) * n].fill(-6.);
        for y in 0..h {
            scores[index(10 + y / 16, y)] = 2.;
        }
        scores[index(13, 48)] = -0.1;
        scores[index(44, 48)] = 0.1;
        align(&mut scores, w, h);
        assert!(scores[index(13, 48)] > 0.);
        assert!(scores[index(44, 48)] < 0.);
    }
}
