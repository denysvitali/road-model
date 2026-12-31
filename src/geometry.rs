//! Simplify polylines and closed outlines in map or image coordinates.

type Point = [f64; 2];

/// Leaves out points that hardly bend a line (Douglas-Peucker).
pub fn simplify(points: &[Point], tolerance: f64) -> Vec<Point> {
    let (Some(a), Some(b)) = (points.first(), points.last()) else { return Vec::new() };
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let norm = dx.hypot(dy).max(1e-9);
    let off = |p: &Point| ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / norm;
    let farthest = (1..points.len().saturating_sub(1)).max_by(|i, k| off(&points[*i]).total_cmp(&off(&points[*k])));
    match farthest.filter(|i| off(&points[*i]) > tolerance) {
        Some(middle) => {
            let mut left = simplify(&points[..=middle], tolerance);
            left.pop();
            left.extend(simplify(&points[middle..], tolerance));
            left
        }
        None if points.len() > 1 => vec![*a, *b],
        None => vec![*a],
    }
}

/// The same for a closed outline.
pub fn simplify_ring(ring: &[Point], tolerance: f64) -> Vec<Point> {
    let far = |p: &Point| (p[0] - ring[0][0]).hypot(p[1] - ring[0][1]);
    let Some(split) = (0..ring.len()).max_by(|&a, &b| far(&ring[a]).total_cmp(&far(&ring[b]))) else {
        return Vec::new();
    };
    let mut there = simplify(&ring[..=split], tolerance);
    let back: Vec<_> = ring[split..].iter().chain([&ring[0]]).copied().collect();
    there.pop();
    there.extend(simplify(&back, tolerance));
    there.pop();
    there
}
