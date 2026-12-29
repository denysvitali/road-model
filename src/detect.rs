//! Finds the signs of a whole video.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result, anyhow};
use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use crate::follow::{Followed, Frame};
use crate::judge::{Crop, Judge, Verdict, verdict};
use crate::kinds::{self, Kind};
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
        poses.iter().filter_map(|pose| Some(Frame::new(pose, self.0.get(&video::millis(pose.time))?))).collect()
    }
}

/// Something the finder saw, perhaps in several frames.
pub struct Candidate {
    sign: Followed,
    /// How likely it is a sign.
    score: f32,
    kind: Option<Kind>,
    /// Milliseconds and box in each frame that shows it.
    views: Vec<(u64, PixelBox)>,
}

/// With the finder's best score for now.
pub fn candidates(followed: Vec<Followed>, frames: &[Frame]) -> Vec<Candidate> {
    let candidate = |sign: Followed| {
        let boxes = sign.0.iter().map(|&(frame, i)| (frames[frame].pose.time, frames[frame].boxes[i]));
        let score = boxes.clone().map(|(_, (_, score))| score).fold(0.0, f32::max);
        let views = boxes.map(|(time, (pixels, _))| (video::millis(time), pixels)).collect();
        Candidate { sign, score, kind: None, views }
    };
    followed.into_iter().map(candidate).collect()
}

/// Has the judge look at each view of each candidate, and its verdict replace the finder's score.
pub fn judge(path: &Path, judge: &Judge, candidates: &mut [Candidate]) -> Result<()> {
    let device = Device::flex();
    let mut boxes: BTreeMap<u64, Vec<(usize, PixelBox)>> = BTreeMap::new();
    for (i, candidate) in candidates.iter().enumerate() {
        for (ms, pixels) in &candidate.views {
            boxes.entry(*ms).or_default().push((i, *pixels));
        }
    }
    let mut opinions: Vec<Vec<_>> = candidates.iter().map(|_| Vec::new()).collect();
    video::read_frames(
        path,
        |time| boxes.contains_key(&video::millis(time)),
        |time, image| {
            let here = &boxes[&video::millis(time)];
            let crops: Vec<_> = here.iter().map(|(_, pixels)| Crop::new(&image, pixels)).collect();
            for ((candidate, _), opinion) in here.iter().zip(judge.look(&crops, &device)) {
                opinions[*candidate].push(opinion);
            }
            Ok(())
        },
    )?;
    for (candidate, opinions) in candidates.iter_mut().zip(opinions) {
        let Verdict { sign, kind } = verdict(&opinions);
        (candidate.score, candidate.kind) = (sign, kind);
    }
    Ok(())
}

/// A sign on the map with how sure we are of it.
pub struct Sign {
    pub time: f64,
    pub at: Located,
    pub score: f32,
    pub kind: Option<Kind>,
    pub views: Vec<(u64, PixelBox)>,
}

/// Those that can be put on the map. What a sign says tells its size, and that its distance.
pub fn place(candidates: &[Candidate], frames: &[Frame]) -> Vec<Sign> {
    let place = |Candidate { sign, score, kind, views }: &Candidate| {
        Some(Sign {
            time: frames[sign.0.last()?.0].pose.time,
            at: sign.locate(frames, kind.and_then(kinds::height))?,
            score: *score,
            kind: *kind,
            views: views.clone(),
        })
    };
    let mut signs: Vec<_> = candidates.iter().filter_map(place).collect();
    signs.sort_by(|a, b| a.time.total_cmp(&b.time));
    signs
}
