//! Finds the signs of a whole video.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result, anyhow};
use burn::tensor::Device;
use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::follow::{Followed, Frame, Seen};
use crate::judge::{Crop, Judge, Verdict, verdict};
use crate::kinds::{self, Kind};
use crate::locate::{Located, PixelBox};
use crate::model::{Finder, overlap};
use crate::track::Pose;
use crate::video;

/// Boxes with a lower score are not even considered.
const FAINTEST: f32 = 0.15;
/// Nor are those that the judge gives less than this.
const DOUBTFUL: f32 = 0.1;
/// Least score of a sign that can't be placed.
const CLEAR: f32 = 0.9;
/// Shared area over joint area from which two boxes show one sign.
const SAME: f64 = 0.4;

/// Boxes of each frame, best first, by its milliseconds.
#[derive(Serialize, Deserialize)]
pub struct Boxes(pub BTreeMap<u64, Vec<(PixelBox, f32)>>);

impl Boxes {
    /// Looks at every frame that `wanted` accepts. Rounded, as the files get big.
    pub fn find(path: &Path, model: &Finder, wanted: impl FnMut(f64) -> bool) -> Result<Self> {
        let tidy = |(pixels, score): (PixelBox, f32)| {
            (pixels.map(|v| (v * 10.0).round() / 10.0), (score * 1000.0).round() / 1000.0)
        };
        let find = |_, image: &_| model.find(image, FAINTEST, &Device::flex()).into_iter().map(tidy).collect();
        each_frame(path, usize::MAX, wanted, find).map(Self)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
    }

    /// What the finder alone makes of them.
    pub fn frames<'a>(&self, poses: &'a [Pose]) -> Vec<Frame<'a>> {
        let seen = |(pixels, score): &(PixelBox, f32)| Seen { pixels: *pixels, score: *score, opinion: None };
        let frame = |pose: &'a Pose| {
            let boxes = self.0.get(&video::millis(pose.time))?;
            Some(Frame::new(pose, boxes.iter().map(seen).collect()))
        };
        poses.iter().filter_map(frame).collect()
    }

    /// The same after the judge has looked at each: only what may be a sign, and where exactly it is.
    pub fn judged<'a>(&self, path: &Path, judge: &Judge, poses: &'a [Pose]) -> Result<Vec<Frame<'a>>> {
        let wanted = |time: f64| self.0.contains_key(&video::millis(time));
        let mut opinions = each_frame(path, usize::MAX, wanted, |ms, image| {
            let crops: Vec<_> = self.0[&ms].iter().map(|(pixels, _)| Crop::new(image, pixels)).collect();
            judge.look(&crops, &Device::flex())
        })?;
        let mut frame = |pose: &'a Pose| {
            let mut opinions = opinions.remove(&video::millis(pose.time))?;
            opinions.sort_by(|a, b| b.score().total_cmp(&a.score()));
            let mut boxes: Vec<Seen> = Vec::new();
            for opinion in opinions.into_iter().filter(|opinion| opinion.score() >= DOUBTFUL) {
                // Two finds may turn out to be the same sign.
                if boxes.iter().all(|other| overlap(&other.pixels, &opinion.pixels) < SAME) {
                    boxes.push(Seen { pixels: opinion.pixels, score: opinion.score(), opinion: Some(opinion) });
                }
            }
            Some(Frame::new(pose, boxes))
        };
        Ok(poses.iter().filter_map(&mut frame).collect())
    }
}

/// Does some work on each frame that `wanted` accepts, one frame per thread. By milliseconds.
pub(crate) fn each_frame<T: Send>(
    path: &Path,
    max_threads: usize,
    wanted: impl FnMut(f64) -> bool,
    work: impl Fn(u64, &RgbImage) -> T + Sync,
) -> Result<BTreeMap<u64, T>> {
    let threads = std::thread::available_parallelism()?.get().min(max_threads.max(1));
    let done = Mutex::new(BTreeMap::new());
    let (sender, frames) = sync_channel::<(f64, RgbImage)>(threads);
    let frames = Mutex::new(frames);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = frames.lock().expect("no thread panicked").recv();
                    let Ok((time, image)) = next else { return };
                    let ms = video::millis(time);
                    let result = work(ms, &image);
                    done.lock().expect("no thread panicked").insert(ms, result);
                }
            });
        }
        let result = video::read_frames(path, wanted, |time, image| {
            sender.send((time, image)).map_err(|_| anyhow!("nobody works on the frames"))
        });
        drop(sender);
        result
    })?;
    Ok(done.into_inner().expect("no thread panicked"))
}

/// A sign with how sure we are of it.
pub struct Sign {
    pub time: f64,
    /// `None` if it wasn't seen well enough to tell.
    pub at: Option<Located>,
    pub score: f32,
    pub kind: Option<Kind>,
    /// Milliseconds and box in each frame that shows it.
    pub views: Vec<(u64, PixelBox)>,
}

impl Sign {
    /// Whether to believe it. Without a place, the car's motion doesn't confirm that it is a sign,
    /// so one has to see clearly what it says.
    pub fn is_sure(&self, score: f32) -> bool {
        self.score >= score && (self.at.is_some() || (self.kind.is_some() && self.score >= CLEAR))
    }
}

/// Where they are on the map. What a sign says tells its size, and that its distance.
pub fn place(followed: &[Followed], frames: &[Frame]) -> Vec<Sign> {
    let place = |sign: &Followed| {
        let seen = || sign.0.iter().map(|&(frame, i)| (&frames[frame], &frames[frame].boxes[i]));
        let opinions: Vec<_> = seen().filter_map(|(_, seen)| seen.opinion.as_ref()).collect();
        let Verdict { sign: score, kind } = if opinions.is_empty() {
            Verdict { sign: seen().map(|(_, seen)| seen.score).fold(0.0, f32::max), kind: None }
        } else {
            verdict(&opinions)
        };
        Some(Sign {
            time: seen().next_back()?.0.pose.time,
            at: sign.locate(frames, kinds::height(kind)),
            score,
            kind,
            views: seen().map(|(frame, seen)| (video::millis(frame.pose.time), seen.pixels)).collect(),
        })
    };
    let mut signs: Vec<_> = followed.iter().filter_map(place).collect();
    signs.sort_by(|a, b| a.time.total_cmp(&b.time));
    signs
}
