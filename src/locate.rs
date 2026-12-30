//! Puts an object seen in several frames on the map.
//!
//! Frames are some 20 m apart, so a sign has two or three views. Sight lines alone leave it
//! metres off along the road, and say nothing about one straight ahead. How fast it grows gives
//! its distance as well, so both are fitted together.

use crate::camera;
use crate::track::{LocalFrame, Pose};

/// Noise of a sight line in radians (box, heading and roll of the car), and of the car's position
/// from frame to frame in metres. Together they explain how far hand-labelled sight lines miss
/// each other.
const BEARING_STD: f64 = 0.0055;
const POSITION_STD: f64 = 0.27;
/// How much the road goes up or down on the way to an object, and the car leans, radians.
const PITCH_STD: f64 = 0.008;
/// Objects located worse than this are dropped, metres.
const MAX_STD: f64 = 10.0;
/// How far ahead to look for an object, metres.
const RANGE: (f64, f64) = (3.0, 200.0);

/// Who drew the boxes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    Person,
    Finder,
    /// The finder, and then the judge.
    Judge,
}

impl Source {
    /// Noise of the logarithm of a box's height.
    fn size_std(self, height: f64) -> f64 {
        match self {
            Self::Person => (2.0 / height).hypot(0.04),
            // Measured on the labelled signs, the same for small and large ones.
            Self::Finder => 0.17,
            Self::Judge => (1.5 / height).hypot(0.08),
        }
    }
}

/// Pixel box: left, top, width, height.
pub type PixelBox = [f64; 4];

#[derive(Clone, Copy, Debug)]
pub struct Located {
    pub latitude: f64,
    pub longitude: f64,
    /// Standard deviation along the worst direction, metres. Relative to the car's track, which
    /// can itself be a few metres off.
    pub std: f64,
    /// How badly the views disagree: about 1 is normal, above 2 is likely a wrong box.
    pub misfit: f64,
    /// The same for its height above the road.
    pub sway: f64,
    /// Of the middle of the object above the road, metres.
    pub height: f64,
    /// Width and height of the object itself, metres.
    pub size: [f64; 2],
}

struct View {
    at: [f64; 2],
    /// Sine and cosine of the car's heading.
    heading: (f64, f64),
    /// Sine and cosine of the direction to the object.
    sight: (f64, f64),
    /// Logarithm of the box's height and its noise. `None` if the frame's edge cuts it.
    size: Option<(f64, f64)>,
}

impl View {
    fn new(frame: LocalFrame, pose: &Pose, [left, top, width, height]: PixelBox, source: Source) -> Self {
        let heading = pose.heading_deg.to_radians();
        let cut = top <= 1.0 || top + height >= f64::from(camera::SIZE.1) - 1.0;
        Self {
            at: frame.to_local(pose.latitude, pose.longitude),
            heading: heading.sin_cos(),
            sight: (heading + camera::bearing(left + width / 2.0)).sin_cos(),
            size: (!cut).then(|| (height.ln(), source.size_std(height))),
        }
    }

    fn forward(&self, point: [f64; 2]) -> f64 {
        (point[0] - self.at[0]) * self.heading.0 + (point[1] - self.at[1]) * self.heading.1
    }

    /// Residuals in standard deviations and their derivatives by east, north and log size.
    fn residuals(&self, [east, north, size]: [f64; 3]) -> impl Iterator<Item = (f64, [f64; 3])> {
        let (dx, dy) = (east - self.at[0], north - self.at[1]);
        let (sin, cos) = self.sight;
        let std = POSITION_STD.hypot(BEARING_STD * dx.hypot(dy));
        let sight = ((dx * cos - dy * sin) / std, [cos / std, -sin / std, 0.0]);
        let growth = self.size.map(|(seen, std)| {
            let forward = self.forward([east, north]).max(0.1);
            let (sin, cos) = self.heading;
            ((forward.ln() + seen - size) / std, [sin / forward / std, cos / forward / std, -1.0 / std])
        });
        std::iter::once(sight).chain(growth)
    }
}

/// Height of an object in metres, and the noise of its logarithm.
pub type Height = (f64, f64);

/// `None` if the views don't pin the object down, for example with just one of them and no idea
/// of its `height`.
pub fn locate(views: &[(&Pose, PixelBox)], source: Source, height: Option<Height>) -> Option<Located> {
    fit(views, source, height).filter(|found| found.std <= MAX_STD)
}

/// The best place for an object, however uncertain. `None` if there is none ahead of the car.
pub fn fit(views: &[(&Pose, PixelBox)], source: Source, height: Option<Height>) -> Option<Located> {
    let (nearest, nearest_box) = views.last()?;
    let frame = LocalFrame::new(nearest.latitude, nearest.longitude);
    let seen: Vec<_> = views.iter().map(|(pose, b)| View::new(frame, pose, *b, source)).collect();
    // The third unknown is the logarithm of the height in pixels one metre away.
    let usual = height.map(|(metres, std)| ((metres / camera::length(1.0, 1.0)).ln(), std));
    let cost = |x: [f64; 3]| residuals(&seen, usual, x).map(|(r, _)| r * r).sum::<f64>();

    // Start from the best distance along the last sight line, then refine (Gauss-Newton).
    let last = seen.last()?;
    let start = (0..60).map(|i| {
        let distance = RANGE.0 * (RANGE.1 / RANGE.0).powf(f64::from(i) / 59.0);
        let point = [last.at[0] + distance * last.sight.0, last.at[1] + distance * last.sight.1];
        let (mut sum, mut weights) = usual.map_or((0.0, 0.0), |(size, std)| (size / (std * std), 1.0 / (std * std)));
        for (view, (size, std)) in seen.iter().filter_map(|v| Some((v, v.size?))) {
            sum += (view.forward(point).max(0.1).ln() + size) / (std * std);
            weights += 1.0 / (std * std);
        }
        [point[0], point[1], if weights > 0.0 { sum / weights } else { 0.0 }]
    });
    let mut x = start.min_by(|a, b| cost(*a).total_cmp(&cost(*b)))?;
    for _ in 0..10 {
        let (_, inverse, gradient) = normal_equations(&seen, usual, x)?;
        let step = [0, 1, 2].map(|i| (0..3).map(|k| inverse[i][k] * gradient[k]).sum::<f64>());
        x = [0, 1, 2].map(|i| x[i] - step[i]);
    }

    let (count, covariance, _) = normal_equations(&seen, usual, x)?;
    let [[a, b, _], [_, c, _], _] = covariance;
    let std = ((a + c + (a - c).hypot(2.0 * b)) / 2.0).sqrt();
    let point = [x[0], x[1]];
    let ahead = seen.iter().all(|v| v.forward(point) > 0.0);
    if std.is_nan() || !ahead {
        return None;
    }
    let [_, top, width, height] = nearest_box;
    let forward = last.forward(point);
    // Its height by each view, and how far off that may be.
    let heights: Vec<_> = views
        .iter()
        .zip(&seen)
        .map(|((_, [_, top, _, height]), view)| {
            let forward = view.forward(point);
            (camera::height(top + height / 2.0, forward), (PITCH_STD * forward).hypot(0.1))
        })
        .collect();
    let weights = heights.iter().map(|(_, std)| std.powi(-2)).sum::<f64>();
    let mean = heights.iter().map(|(height, std)| height / (std * std)).sum::<f64>() / weights;
    let off = heights.iter().map(|(height, std)| ((height - mean) / std).powi(2)).sum::<f64>();
    let (latitude, longitude) = frame.to_global(point);
    Some(Located {
        latitude,
        longitude,
        std,
        misfit: (cost(x) / (count as f64 - 3.0).max(1.0)).sqrt(),
        sway: (off / (seen.len() as f64 - 1.0).max(1.0)).sqrt(),
        height: camera::height(top + height / 2.0, forward),
        size: [camera::length(*width, forward), camera::length(*height, forward)],
    })
}

/// Of all views, and of the size from the usual one.
fn residuals(seen: &[View], usual: Option<(f64, f64)>, x: [f64; 3]) -> impl Iterator<Item = (f64, [f64; 3])> {
    let size = usual.map(|(size, std)| ((x[2] - size) / std, [0.0, 0.0, 1.0 / std]));
    seen.iter().flat_map(move |v| v.residuals(x)).chain(size)
}

/// Number of residuals, inverse of the information matrix, and gradient.
fn normal_equations(seen: &[View], usual: Option<(f64, f64)>, x: [f64; 3]) -> Option<(usize, [[f64; 3]; 3], [f64; 3])> {
    // The prior on size (e^±10 around its value) only matters if no box has one.
    let mut m = [[0.0; 3], [0.0; 3], [0.0, 0.0, 0.01]];
    let mut gradient = [0.0; 3];
    let mut count = 0;
    for (r, d) in residuals(seen, usual, x) {
        count += 1;
        for i in 0..3 {
            gradient[i] += d[i] * r;
            for k in 0..3 {
                m[i][k] += d[i] * d[k];
            }
        }
    }
    let minor = |i: usize, k: usize| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (k + 1) % 3, (k + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * minor(0, k)).sum();
    let inverse = [0, 1, 2].map(|i| [0, 1, 2].map(|k| minor(k, i) / det));
    (det > 0.0 && inverse.iter().flatten().all(|v| v.is_finite())).then_some((count, inverse, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;

    /// Boxes of a sign, in views `steps` metres along a drive east.
    fn views(sign: [f64; 2], steps: &[f64]) -> Vec<(Pose, PixelBox)> {
        let frame = LocalFrame::new(46.0, 9.0);
        steps
            .iter()
            .map(|&east| {
                let (latitude, longitude) = frame.to_global([east, 0.0]);
                let telemetry = Telemetry::default();
                let pose = Pose { time: 0.0, unix: None, latitude, longitude, heading_deg: 90.0, telemetry };
                // Invert `bearing` by bisection, so the test doesn't repeat its constants.
                let want = (-sign[1]).atan2(sign[0] - east);
                let (mut low, mut high) = (-20_000.0, 20_000.0);
                for _ in 0..80 {
                    let middle = (low + high) / 2.0;
                    if camera::bearing(middle) < want { low = middle } else { high = middle }
                }
                let size = 960.0 / (sign[0] - east);
                (pose, [low - 10.0, 300.0, 20.0, size])
            })
            .collect()
    }

    fn run(views: &[(Pose, PixelBox)]) -> Option<Located> {
        locate(&views.iter().map(|(pose, b)| (pose, *b)).collect::<Vec<_>>(), Source::Person, None)
    }

    #[test]
    fn finds_a_sign_from_three_views() {
        let found = run(&views([60.0, -6.0], &[0.0, 18.0, 36.0])).unwrap();
        let [east, north] = LocalFrame::new(46.0, 9.0).to_local(found.latitude, found.longitude);
        assert!((east - 60.0).abs() < 0.01 && (north + 6.0).abs() < 0.01, "{east} {north}");
        assert!(found.std > 0.5 && found.std < 4.0, "{}", found.std);
        assert!(found.misfit < 0.01 && found.height > 1.3, "{found:?}");
    }

    #[test]
    fn growth_locates_a_sign_straight_ahead() {
        let mut ahead = views([60.0, 0.0], &[0.0, 18.0, 36.0]);
        let found = run(&ahead).unwrap();
        let [east, _] = LocalFrame::new(46.0, 9.0).to_local(found.latitude, found.longitude);
        assert!((east - 60.0).abs() < 0.01, "{east} {found:?}");
        // Cut by the frame's edge, a box says nothing about size.
        for (_, b) in &mut ahead {
            b[1] = 0.0;
        }
        assert!(run(&ahead).is_none());
    }

    #[test]
    fn a_known_height_places_a_sign_seen_once() {
        // `views` draws signs 960 pixels high at one metre.
        let once = views([15.0, -4.0], &[0.0]);
        let once: Vec<_> = once.iter().map(|(pose, b)| (pose, *b)).collect();
        assert!(locate(&once, Source::Person, None).is_none());
        let metres = camera::length(960.0, 1.0);
        let found = locate(&once, Source::Person, Some((metres, 0.2))).unwrap();
        let [east, north] = LocalFrame::new(46.0, 9.0).to_local(found.latitude, found.longitude);
        assert!((east - 15.0).abs() < 0.1 && (north + 4.0).abs() < 0.1, "{east} {north}");
        assert!(found.std > 2.0, "{}", found.std);
    }

    #[test]
    fn refuses_what_it_cannot_know() {
        assert!(run(&views([60.0, -6.0], &[0.0])).is_none(), "one view");
        assert!(run(&views([900.0, -6.0], &[0.0, 18.0])).is_none(), "far away");
        assert!(run(&[]).is_none());
        // Shrinks on approach: it would have to be behind the car.
        let mut apart = views([60.0, -6.0], &[0.0, 18.0]);
        let (first, second) = (apart[0].1, apart[1].1);
        (apart[0].1, apart[1].1) = (second, first);
        assert!(run(&apart).is_none_or(|found| found.misfit > 3.0), "shrinking");
    }
}
