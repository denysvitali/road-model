//! Follows signs from frame to frame. Boxes belong together if one thing standing still can
//! explain them all, given how the car moved.

use crate::locate::{Located, PixelBox, fit, locate};
use crate::track::Pose;

/// A sign has to start with this score. Fainter boxes only continue one. Low, because the judge
/// sorts out what isn't one.
const START: f32 = 0.2;
/// Views that disagree more than this are of different things.
const MAX_MISFIT: f64 = 1.6;
/// How far the car may go without seeing a sign again, metres and frames.
const MAX_GAP: (f64, usize) = (70.0, 3);
/// Smallest and largest side of a sign, metres.
const SIDES: (f64, f64) = (0.25, 9.0);
/// Lowest and highest middle of a sign above the road, metres. The road isn't flat, and this
/// takes it to be, so there is some room.
const HEIGHTS: (f64, f64) = (-1.5, 12.0);

pub struct Frame<'a> {
    pub pose: &'a Pose,
    pub boxes: Vec<(PixelBox, f32)>,
}

/// One sign: which box of which frame shows it, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Followed(pub Vec<(usize, usize)>);

impl Followed {
    fn views<'a>(&self, frames: &[Frame<'a>]) -> Vec<(&'a Pose, PixelBox)> {
        self.0.iter().map(|&(frame, i)| (frames[frame].pose, frames[frame].boxes[i].0)).collect()
    }

    pub fn locate(&self, frames: &[Frame]) -> Option<Located> {
        locate(&self.views(frames)).filter(plausible)
    }

    /// How badly one more box fits. `None` if it can't be the same sign.
    fn cost(&self, frames: &[Frame], next: (usize, usize)) -> Option<f64> {
        let mut views = self.views(frames);
        let (_, [_, _, w0, h0]) = *views.last()?;
        let (frame, i) = next;
        let pixels = frames[frame].boxes[i].0;
        let stretch = ((pixels[2] / pixels[3]) / (w0 / h0)).ln().abs();
        views.push((frames[frame].pose, pixels));
        let found = fit(&views).filter(plausible)?;
        (found.misfit <= MAX_MISFIT && stretch < 0.5).then_some(found.misfit + stretch)
    }
}

fn plausible(found: &Located) -> bool {
    (HEIGHTS.0..HEIGHTS.1).contains(&found.height) && found.size.iter().all(|s| (SIDES.0..SIDES.1).contains(s))
}

/// All signs, also those seen just once. Boxes are in the order of their score.
pub fn follow(frames: &[Frame]) -> Vec<Followed> {
    let mut done = Vec::new();
    let mut open: Vec<Followed> = Vec::new();
    for (at, frame) in frames.iter().enumerate() {
        let (keep, lost): (Vec<_>, Vec<_>) = open.into_iter().partition(|sign: &Followed| {
            let last = sign.0[sign.0.len() - 1].0;
            let driven: f64 = frames[last..=at]
                .windows(2)
                .map(|w| (w[1].pose.time - w[0].pose.time) * w[1].pose.telemetry.speed_mps)
                .sum();
            at - last <= MAX_GAP.1 && driven <= MAX_GAP.0
        });
        done.extend(lost);
        open = keep;

        let mut pairs = Vec::new();
        for (sign, followed) in open.iter().enumerate() {
            for i in 0..frame.boxes.len() {
                if let Some(cost) = followed.cost(frames, (at, i)) {
                    // Of two that fit, the one with more behind it.
                    pairs.push((cost - 0.1 * followed.0.len() as f64, sign, i));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = vec![false; frame.boxes.len()];
        let mut extended = vec![false; open.len()];
        for (_, sign, i) in pairs {
            if !used[i] && !extended[sign] {
                (used[i], extended[sign]) = (true, true);
                open[sign].0.push((at, i));
            }
        }
        let new = (0..used.len()).filter(|&i| !used[i] && frame.boxes[i].1 >= START);
        open.extend(new.map(|i| Followed(vec![(at, i)])));
    }
    done.extend(open);
    done.sort_by_key(|sign| sign.0[0]);
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::Telemetry;
    use crate::track::LocalFrame;

    /// Where a sign shows in a frame `east` metres along a drive east. `side` is to the right.
    fn view(sign: [f64; 3], east: f64) -> PixelBox {
        const FOCAL: f64 = 1628.0;
        let [ahead, side, up] = [sign[0] - east, sign[1], sign[2]];
        let size = 0.7 * FOCAL / ahead;
        let (x, y) = (645.0 + side / ahead * FOCAL, 488.0 - (up - 1.3) / ahead * FOCAL);
        [x - size / 2.0, y - size / 2.0, size, size]
    }

    #[test]
    fn keeps_neighbours_apart_and_drops_what_moves() {
        let ground = LocalFrame::new(46.0, 9.0);
        let poses: Vec<_> = (0..4)
            .map(|i| {
                let east = 18.0 * f64::from(i);
                let (latitude, longitude) = ground.to_global([east, 0.0]);
                let telemetry = Telemetry { speed_mps: 18.0, ..Default::default() };
                Pose { time: f64::from(i), unix: None, latitude, longitude, heading_deg: 90.0, telemetry }
            })
            .collect();
        // Two on one post, and one on a car in front that stays the same size.
        let signs = [[80.0, 5.0, 2.8], [80.0, 5.0, 2.0]];
        let frames: Vec<_> = poses
            .iter()
            .map(|pose| {
                let east = ground.to_local(pose.latitude, pose.longitude)[0];
                let mut boxes: Vec<_> = signs.iter().map(|s| (view(*s, east), 0.9)).collect();
                boxes.push(([600.0, 500.0, 40.0, 40.0], 0.9));
                Frame { pose, boxes }
            })
            .collect();
        let found = follow(&frames);
        for i in 0..2 {
            assert!(found.contains(&Followed((0..4).map(|frame| (frame, i)).collect())), "{found:?}");
        }
        let long = found.iter().filter(|s| s.0.len() > 1).count();
        assert_eq!(long, 2, "{found:?}");
        let place = found[0].locate(&frames).unwrap();
        assert!((ground.to_local(place.latitude, place.longitude)[0] - 80.0).abs() < 0.1);
    }
}
