//! Follows signs from frame to frame. Boxes belong together if one thing standing still can
//! explain them all, given how the car moved.

use crate::judge::Opinion;
use crate::locate::{Height, Located, PixelBox, Source, fit, locate};
use crate::model::shared;
use crate::track::Pose;

/// A sign has to start with this score. Fainter boxes only continue one. Low, because the judge
/// sorts out what isn't one.
const START: f32 = 0.2;
/// Weight of the finder's doubt about a box against how badly it fits.
const DOUBT: f64 = 1.5;
/// Share of a box inside a surer one from which it is just a part of that.
const PART: f64 = 0.7;
/// Views that disagree more than this are of different things.
const MAX_MISFIT: f64 = 1.6;
/// The same for its height above the road, which hills and bumps disturb. And how much it counts.
const MAX_SWAY: f64 = 2.5;
const SWAY: f64 = 0.5;
/// Two clear views that say different things are of different signs.
const MAX_AGAINST: f32 = 0.7;
/// How far the car may go without seeing a sign again, metres and frames.
const MAX_GAP: (f64, usize) = (70.0, 3);
/// Smallest and largest side of a sign, metres.
const SIDES: (f64, f64) = (0.25, 9.0);
/// Lowest and highest middle of a sign above the road, metres. The road isn't flat, and this
/// takes it to be, so there is some room.
const HEIGHTS: (f64, f64) = (-1.5, 12.0);

pub struct Frame<'a> {
    pub pose: &'a Pose,
    pub boxes: Vec<Seen>,
}

/// Something in a frame that may be a sign.
#[derive(Clone)]
pub struct Seen {
    pub pixels: PixelBox,
    pub score: f32,
    /// Of the judge, if there is one.
    pub opinion: Option<Opinion>,
}

impl<'a> Frame<'a> {
    /// Without boxes that are parts of others. They come best first.
    pub fn new(pose: &'a Pose, all: Vec<Seen>) -> Self {
        let mut boxes: Vec<Seen> = Vec::new();
        for seen in all {
            let b = seen.pixels;
            if boxes.iter().all(|surer| shared(&surer.pixels, &b) < PART * b[2] * b[3]) {
                boxes.push(seen);
            }
        }
        Self { pose, boxes }
    }
}

/// One sign: which box of which frame shows it, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Followed(pub Vec<(usize, usize)>);

impl Followed {
    fn views<'a>(&self, frames: &[Frame<'a>]) -> Vec<(&'a Pose, PixelBox)> {
        self.0.iter().map(|&(frame, i)| (frames[frame].pose, frames[frame].boxes[i].pixels)).collect()
    }

    fn source(&self, frames: &[Frame]) -> Source {
        let judged = |&(frame, i): &(usize, usize)| frames[frame].boxes[i].opinion.is_some();
        if self.0.iter().all(judged) { Source::Judge } else { Source::Finder }
    }

    /// `height` as in [`locate`].
    pub fn locate(&self, frames: &[Frame], height: Height) -> Option<Located> {
        locate(&self.views(frames), self.source(frames), Some(height)).filter(plausible)
    }

    /// How badly one more box fits. `None` if it can't be the same sign.
    fn cost(&self, frames: &[Frame], next: (usize, usize)) -> Option<f64> {
        let mut views = self.views(frames);
        let (_, [_, _, w0, h0]) = *views.last()?;
        let (frame, i) = next;
        let pixels = frames[frame].boxes[i].pixels;
        let stretch = ((pixels[2] / pixels[3]) / (w0 / h0)).ln().abs();
        views.push((frames[frame].pose, pixels));
        let found = fit(&views, self.source(frames), None).filter(plausible)?;
        // It says the same as in the views before, and stays where it is above the road.
        let next = frames[frame].boxes[i].opinion.as_ref();
        let before = self.0.iter().filter_map(|&(frame, i)| frames[frame].boxes[i].opinion.as_ref());
        let against = next.map_or(0.0, |next| before.map(|b| b.against(next)).fold(0.0, f32::max));
        let fits = found.misfit <= MAX_MISFIT && found.sway <= MAX_SWAY && stretch < 0.5 && against <= MAX_AGAINST;
        fits.then_some(found.misfit + SWAY * found.sway + stretch + f64::from(against))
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
            for (i, seen) in frame.boxes.iter().enumerate() {
                if let Some(cost) = followed.cost(frames, (at, i)) {
                    // Of two that fit, the surer box and the sign with more behind it.
                    let doubt = 1.0 - f64::from(seen.score);
                    pairs.push((cost + DOUBT * doubt - 0.1 * followed.0.len() as f64, sign, i));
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
        let new = (0..used.len()).filter(|&i| !used[i] && frame.boxes[i].score >= START);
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
                // Faint junk next to a sign, and a part of one, must not take its place.
                let [x, y, w, h] = boxes[0].0;
                boxes.push(([x + 0.15 * w, y - 0.1 * h, w, h], 0.2));
                boxes.push(([x + 0.2 * w, y + 0.2 * h, 0.5 * w, 0.5 * h], 0.3));
                let seen = |(pixels, score)| Seen { pixels, score, opinion: None };
                Frame::new(pose, boxes.into_iter().map(seen).collect())
            })
            .collect();
        let found = follow(&frames);
        for i in 0..2 {
            assert!(found.contains(&Followed((0..4).map(|frame| (frame, i)).collect())), "{found:?}");
        }
        let long = found.iter().filter(|s| s.0.len() > 1).count();
        assert_eq!(long, 2, "{found:?}");
        let place = found[0].locate(&frames, (0.7, 0.2)).unwrap();
        assert!((ground.to_local(place.latitude, place.longitude)[0] - 80.0).abs() < 0.1);
    }
}
