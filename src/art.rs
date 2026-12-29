//! Pictures of signs to paste into training images.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use fastrand::Rng;
use resvg::{tiny_skia, usvg};

use crate::kinds::{self, Kind};

/// Longest side of a sprite, pixels.
const SIDE: u32 = 256;

/// Premultiplied RGBA, in halving sizes.
pub struct Sprite {
    levels: Vec<Level>,
}

struct Level {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
}

impl Sprite {
    fn new(map: &tiny_skia::Pixmap) -> Self {
        let pixels = map.data().as_chunks().0.to_vec();
        let mut levels = vec![Level { width: map.width() as usize, height: map.height() as usize, pixels }];
        while let Some(last) = levels.last().filter(|l| l.width.min(l.height) >= 8) {
            let (width, height) = (last.width / 2, last.height / 2);
            let pixels = (0..width * height)
                .map(|i| {
                    let at = i / width * 2 * last.width + i % width * 2;
                    let four = [0, 1, last.width, last.width + 1];
                    [0, 1, 2, 3]
                        .map(|c| (four.iter().map(|d| u16::from(last.pixels[at + d][c])).sum::<u16>() / 4) as u8)
                })
                .collect();
            levels.push(Level { width, height, pixels });
        }
        Self { levels }
    }

    /// Width over height.
    pub fn aspect(&self) -> f32 {
        self.levels[0].width as f32 / self.levels[0].height as f32
    }

    /// Colour at `u`, `v` in 0..1 when the sprite is drawn `height` pixels high. Clear outside.
    pub fn sample(&self, u: f32, v: f32, height: f32) -> [f32; 4] {
        let level = (self.levels[0].height as f32 / height.max(1.0)).log2().round().max(0.0) as usize;
        let level = &self.levels[level.min(self.levels.len() - 1)];
        let (x, y) = (u * level.width as f32 - 0.5, v * level.height as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let at = |dx: i32, dy: i32| {
            let (x, y) = (x.floor() as i32 + dx, y.floor() as i32 + dy);
            let inside = x >= 0 && y >= 0 && (x as usize) < level.width && (y as usize) < level.height;
            if inside {
                level.pixels[y as usize * level.width + x as usize].map(|v| f32::from(v) / 255.0)
            } else {
                [0.0; 4]
            }
        };
        let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
        [0, 1, 2, 3].map(|i| (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy)
    }
}

fn render(svg: &str) -> Result<Sprite> {
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default(), &usvg::Resolvers::default())?;
    let size = tree.size();
    let scale = SIDE as f32 / size.width().max(size.height());
    let (width, height) = ((size.width() * scale).ceil() as u32, (size.height() * scale).ceil() as u32);
    let mut map = tiny_skia::Pixmap::new(width.max(8), height.max(8)).context("empty picture")?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut map.as_mut());
    Ok(Sprite::new(&map))
}

/// The SVG files of a folder by the kind of sign. `maxspeed.50-2.svg` is the second picture of
/// `maxspeed:50`.
pub fn load(folder: &Path) -> Result<Vec<(Kind, Vec<Sprite>)>> {
    let mut signs: BTreeMap<Kind, Vec<Sprite>> = BTreeMap::new();
    for entry in std::fs::read_dir(folder).with_context(|| format!("read {}", folder.display()))? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "svg") {
            let name = path.file_stem().and_then(|n| n.to_str()).context("odd file name")?;
            let kind = kinds::find(&name.split('-').next().unwrap_or(name).replace('.', ":"));
            let kind = kind.with_context(|| format!("{} is of no known kind", path.display()))?;
            let svg = std::fs::read_to_string(&path)?;
            signs.entry(kind).or_default().push(render(&svg).with_context(|| format!("draw {}", path.display()))?);
        }
    }
    ensure!(!signs.is_empty(), "no SVG files in {}", folder.display());
    Ok(signs.into_iter().collect())
}

/// A sign of one of the usual shapes with a made-up symbol. It teaches what signs look like
/// without tying the model to the ones we have pictures of.
pub fn invented(rng: &mut Rng) -> Result<Sprite> {
    // Outline, its fill, a smaller field, its fill, ink, and room for the symbol.
    const SHAPES: [(&str, &str, &str, &str, &str, f32); 10] = [
        (CIRCLE, "#c1121c", RING, "#fff", "#111", 1.0),
        (CIRCLE, "#c1121c", RING, "#fff", "#111", 1.0),
        (CIRCLE, "#c1121c", RING, "#0a4da2", "#c1121c", 1.2),
        (CIRCLE, "#fff", DISC, "#0a4da2", "#fff", 1.2),
        (TRIANGLE, "#c1121c", INSIDE, "#fff", "#111", 0.7),
        (TRIANGLE, "#c1121c", INSIDE, "#fff", "#111", 0.7),
        (YIELD, "#c1121c", YIELD_INSIDE, "#fff", "#fff", 0.0),
        (DIAMOND, "#fff", DIAMOND_INSIDE, "#f4b400", "#f4b400", 0.0),
        (SQUARE, "#fff", SQUARE_INSIDE, "#0a4da2", "#fff", 1.4),
        (SQUARE, "#111", SQUARE_INSIDE, "#fff", "#111", 1.4),
    ];
    const CIRCLE: &str = "M0 50A50 50 0 1 1 100 50A50 50 0 1 1 0 50Z";
    const RING: &str = "M11 50A39 39 0 1 1 89 50A39 39 0 1 1 11 50Z";
    const DISC: &str = "M3 50A47 47 0 1 1 97 50A47 47 0 1 1 3 50Z";
    const TRIANGLE: &str = "M50 5 98 90Q100 95 95 95H5Q0 95 2 90Z";
    const INSIDE: &str = "M50 25 84 85H16Z";
    const YIELD: &str = "M50 95 2 10Q0 5 5 5H95Q100 5 98 10Z";
    const YIELD_INSIDE: &str = "M50 75 16 15H84Z";
    const DIAMOND: &str = "M50 0 100 50 50 100 0 50Z";
    const DIAMOND_INSIDE: &str = "M50 18 82 50 50 82 18 50Z";
    const SQUARE: &str = "M0 0H100V100H0Z";
    const SQUARE_INSIDE: &str = "M4 4H96V96H4Z";
    let (outline, rim, field, fill, ink, room) = SHAPES[rng.usize(..SHAPES.len())];
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="{outline}" fill="{rim}"/><path d="{field}" fill="{fill}"/>"#
    );
    let (middle, size) = (if room < 1.0 { 64.0 } else { 50.0 }, 45.0 * room);
    if room > 0.0 {
        match rng.usize(..4) {
            0 => {
                let angle = 45 * rng.i32(0..8);
                svg += &format!(
                    r#"<path transform="translate(50 {middle}) rotate({angle}) scale({})" fill="{ink}" d="M0-50 40 0H14V50H-14V0H-40Z"/>"#,
                    size / 100.0
                );
            }
            1 => {
                let count = rng.i32(1..=3);
                for i in 0..count {
                    let x = 50.0 + (i as f32 - count as f32 / 2.0) * size * 0.5;
                    svg += &glyph(rng, x as i32, (middle - size * 0.35) as i32, (size * 0.7) as i32, ink);
                }
            }
            _ => {
                // Silhouettes of cars, people and animals are blobs from afar.
                for _ in 0..rng.i32(2..7) {
                    let mut part = |by: f32| (rng.f32() - 0.5) * by * size;
                    let (x, y) = (50.0 + part(0.8), middle + part(0.7));
                    let (w, h) = (part(1.0).abs() + 5.0, part(0.8).abs() + 5.0);
                    svg += &format!(
                        r#"<rect x="{}" y="{}" width="{w}" height="{h}" rx="2" fill="{ink}"/>"#,
                        x - w / 2.0,
                        y - h / 2.0
                    );
                }
            }
        }
    }
    if room == 1.2 && fill != rim && rng.bool() && rim == "#c1121c" {
        svg += r##"<path d="M22 22 78 78" stroke="#c1121c" stroke-width="10"/>"##;
    }
    render(&(svg + "</svg>"))
}

/// A direction board: coloured panels with lines of made-up writing and arrows.
pub fn board(rng: &mut Rng) -> Result<Sprite> {
    const COLOURS: [(&str, &str); 6] = [
        ("#00704a", "#fff"),
        ("#00704a", "#fff"),
        ("#0a4da2", "#fff"),
        ("#0a4da2", "#fff"),
        ("#fff", "#111"),
        ("#7a4a1e", "#fff"),
    ];
    let (width, height) = (120 + rng.i32(0..260), 80 + rng.i32(0..200));
    let (ground, ink) = COLOURS[rng.usize(..COLOURS.len())];
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><rect width="{width}" height="{height}" rx="8" fill="{ink}"/><rect x="4" y="4" width="{}" height="{}" rx="6" fill="{ground}"/>"#,
        width - 8,
        height - 8
    );
    let lines = rng.i32(1..=(height / 45).clamp(1, 5));
    let line = (height - 20) / lines;
    for i in 0..lines {
        let (top, size) = (10 + i * line, line * 6 / 10);
        let mut left = 14 + rng.i32(0..30);
        let mut ink = ink;
        if rng.f32() < 0.25 {
            let (panel, other) = COLOURS[rng.usize(..COLOURS.len())];
            svg += &format!(
                r#"<rect x="8" y="{top}" width="{}" height="{}" rx="4" fill="{panel}"/>"#,
                width - 16,
                line - 3
            );
            ink = other;
        }
        if rng.f32() < 0.35 {
            let (x, y) = (left + size / 2, top + line / 2);
            let angle = [0, 45, 90, 180, 270][rng.usize(..5)];
            svg += &format!(
                r#"<path transform="translate({x} {y}) rotate({angle}) scale({})" fill="{ink}" d="M0-50 40 0H14V50H-14V0H-40Z"/>"#,
                size as f32 / 100.0
            );
            left += size + 10;
        }
        while left + size < width - 10 && rng.f32() < 0.9 {
            svg += &glyph(rng, left, top + (line - size) / 2, size, ink);
            left += size * 7 / 10;
        }
    }
    render(&(svg + "</svg>"))
}

/// Strokes that look like a capital letter.
fn glyph(rng: &mut Rng, x: i32, y: i32, size: i32, ink: &str) -> String {
    const LETTERS: [&str; 12] = [
        "M0 10 4 0 8 10M2 6H6",
        "M8 1H1V9H8",
        "M0 0V10H7",
        "M0 10V0L4 6 8 0V10",
        "M0 10V0L8 10V0",
        "M0 0H8V10H0Z",
        "M4 0V10",
        "M0 10V0H7V5H0L7 10",
        "M8 0H0V5H8V10H0",
        "M0 0H8M4 0V10",
        "M7 0H0V10H7M0 5H6",
        "M0 0 4 10 8 0",
    ];
    let scale = size as f32 / 10.0;
    let path = LETTERS[rng.usize(..LETTERS.len())];
    format!(
        r#"<path transform="translate({x} {y}) scale({} {scale})" d="{path}" fill="none" stroke="{ink}" stroke-width="1.7"/>"#,
        scale * 0.65
    )
}
