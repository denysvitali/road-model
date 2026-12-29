//! Finds the signs of a whole video.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result, anyhow};
use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use crate::follow::{Followed, Frame};
use crate::judge::{Crop, Judge, verdict};
use crate::locate::{Located, PixelBox};
use crate::model::Finder;
use crate::track::Pose;
use crate::video;

/// Boxes with a lower score are not even considered.
const FAINTEST: f32 = 0.15;

/// Boxes of each frame, best first, by its milliseconds.
#[derive(Serialize, Deserialize)]
pub struct Boxes(pub BTreeMap<u64, Vec<(PixelBox, f32)>>);

impl Boxes {
    /// Looks at every frame that `wanted` accepts, one frame per thread.
    pub fn find(path: &Path, model: &Finder, wanted: impl FnMut(f64) -> bool) -> Result<Self> {
        let threads = std::thread::available_parallelism()?.get();
        let found = Mutex::new(BTreeMap::new());
        let (sender, frames) = sync_channel(threads);
        let frames = Mutex::new(frames);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let device = Device::flex();
                    loop {
                        let next = frames.lock().expect("no thread panicked").recv();
                        let Ok((time, image)) = next else { return };
                        let boxes = model.find(&image, FAINTEST, &device);
                        found.lock().expect("no thread panicked").insert(video::millis(time), boxes);
                    }
                });
            }
            let result = video::read_frames(path, wanted, |time, image| {
                sender.send((time, image)).map_err(|_| anyhow!("the finder stopped"))
            });
            drop(sender);
            result
        })?;
        Ok(Self(found.into_inner().expect("no thread panicked")))
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
    }

    pub fn frames<'a>(&self, poses: &'a [Pose]) -> Vec<Frame<'a>> {
        let boxes = |pose: &Pose| self.0.get(&video::millis(pose.time)).cloned();
        poses.iter().filter_map(|pose| Some(Frame { pose, boxes: boxes(pose)? })).collect()
    }
}

/// Has the judge look at each view of each sign, and its verdict replace the finder's score.
pub fn judge(path: &Path, judge: &Judge, signs: &mut [Sign]) -> Result<()> {
    let device = Device::flex();
    let mut boxes: BTreeMap<u64, Vec<(usize, PixelBox)>> = BTreeMap::new();
    for (i, sign) in signs.iter().enumerate() {
        for (ms, pixels) in &sign.views {
            boxes.entry(*ms).or_default().push((i, *pixels));
        }
    }
    let mut logits = vec![Vec::new(); signs.len()];
    video::read_frames(
        path,
        |time| boxes.contains_key(&video::millis(time)),
        |time, image| {
            let here = &boxes[&video::millis(time)];
            let crops: Vec<_> = here.iter().map(|(_, pixels)| Crop::new(&image, pixels)).collect();
            for ((sign, _), logit) in here.iter().zip(judge.look(&crops, &device)) {
                logits[*sign].push(logit);
            }
            Ok(())
        },
    )?;
    for (sign, logits) in signs.iter_mut().zip(logits) {
        sign.score = verdict(&logits);
    }
    Ok(())
}

/// A sign on the map with how sure we are of it.
pub struct Sign {
    pub time: f64,
    pub at: Located,
    pub score: f32,
    pub views: Vec<(u64, PixelBox)>,
}

/// Signs with a place on the map.
pub fn signs(followed: &[Followed], frames: &[Frame]) -> Vec<Sign> {
    let mut signs: Vec<_> = followed
        .iter()
        .filter_map(|sign| {
            let scores = sign.0.iter().map(|&(frame, i)| frames[frame].boxes[i].1);
            Some(Sign {
                time: frames[sign.0.last()?.0].pose.time,
                at: sign.locate(frames)?,
                score: scores.fold(0.0, f32::max),
                views: sign
                    .0
                    .iter()
                    .map(|&(frame, i)| (video::millis(frames[frame].pose.time), frames[frame].boxes[i].0))
                    .collect(),
            })
        })
        .collect();
    signs.sort_by(|a, b| a.time.total_cmp(&b.time));
    signs
}
