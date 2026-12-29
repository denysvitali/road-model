mod art;
mod camera;
mod detect;
mod evaluate;
mod follow;
mod geojson;
mod labels;
mod locate;
mod model;
mod mp4;
mod score;
mod synth;
mod telemetry;
mod track;
mod train;
mod video;

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use clap::Parser;
use serde_json::Value;

use crate::detect::Boxes;
use crate::labels::{Labels, Sign, View};

/// Finds street signs and road markings in drive videos and puts them on the map.
#[derive(Parser)]
enum Command {
    /// Write the driven track as GeoJSON.
    Track { video: PathBuf, output: PathBuf },
    /// Save video frames as JPEG, named by their time in milliseconds.
    Frames {
        video: PathBuf,
        /// Created if missing.
        output: PathBuf,
        /// First second to save.
        #[arg(long, default_value_t = 0.0)]
        from: f64,
        /// Stop before this second.
        #[arg(long, default_value_t = f64::INFINITY)]
        to: f64,
    },
    /// Put labelled signs on the map, as GeoJSON.
    Locate { video: PathBuf, labels: PathBuf, output: PathBuf },
    /// Compare found signs with the located labels, within the labelled stretches.
    Score { labels: PathBuf, truth: PathBuf, found: PathBuf },
    /// Train the sign finder on a video, except near the labelled stretches.
    Train {
        video: PathBuf,
        labels: PathBuf,
        /// Where to save the model.
        output: PathBuf,
        /// Folder with SVG pictures of signs.
        #[arg(long, default_value = "assets/signs")]
        signs: PathBuf,
        #[arg(long, default_value_t = 60.0)]
        minutes: f64,
        /// Go on from this model.
        #[arg(long)]
        from: Option<PathBuf>,
        /// Reviewed finds of an earlier model, as labels: `sign`, `none` or `unsure`.
        #[arg(long, requires = "boxes")]
        reviewed: Option<PathBuf>,
        /// All that this model saw, from `detect --boxes`.
        #[arg(long, requires = "reviewed")]
        boxes: Option<PathBuf>,
        /// Write some training pictures to this folder instead.
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// Find the signs of a video and put them on the map, as GeoJSON.
    Detect {
        video: PathBuf,
        model: PathBuf,
        output: PathBuf,
        /// Only look at the stretches of this label file.
        #[arg(long)]
        labels: Option<PathBuf>,
        /// Keep what the model saw here, and use it if it exists.
        #[arg(long)]
        boxes: Option<PathBuf>,
    },
    /// Count the labelled signs that a model finds.
    Evaluate { video: PathBuf, labels: PathBuf, model: PathBuf },
}

fn main() -> Result<()> {
    match Command::parse() {
        Command::Track { video, output } => {
            let poses = video::read_track(&video)?;
            write(&output, &geojson::track(&poses))?;
            println!("{} frames with a position", poses.len());
        }
        Command::Frames { video, output, from, to } => {
            std::fs::create_dir_all(&output)?;
            let mut count = 0;
            video::read_frames(
                &video,
                |time| (from..to).contains(&time),
                |time, image| {
                    camera::check_size(image.dimensions())?;
                    let path = output.join(format!("{:08}.jpg", (time * 1000.0).round()));
                    image.save(&path).with_context(|| format!("write {}", path.display()))?;
                    count += 1;
                    Ok(())
                },
            )?;
            ensure!(count > 0, "no frames between {from} and {to} s");
            println!("{count} frames");
        }
        Command::Locate { video, labels, output } => {
            let poses = video::read_track(&video)?;
            let labels = Labels::read(&labels)?;
            let mut signs = Vec::new();
            for Sign { id, class, views } in &labels.signs {
                let mut seen = Vec::with_capacity(views.len());
                for View { ms, pixels } in views {
                    let pose = labels::pose_at(&poses, *ms).with_context(|| format!("{id}: no frame at {ms} ms"))?;
                    seen.push((pose, *pixels));
                }
                let time = seen.iter().map(|(pose, _)| pose.time).fold(0.0, f64::max);
                match locate::locate(&seen) {
                    Some(at) => signs.push(geojson::Sign {
                        id: id.clone(),
                        class,
                        time,
                        at,
                        score: None,
                        views: views.iter().map(|v| (v.ms, v.pixels)).collect(),
                    }),
                    None => eprintln!("{id}: can't be located from {} views", views.len()),
                }
            }
            write(&output, &geojson::signs(&signs))?;
            println!("{} of {} signs located", signs.len(), labels.signs.len());
        }
        Command::Score { labels, truth, found } => {
            let read = |path: &Path| -> Result<_> {
                let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
                score::read_signs(&text).with_context(|| format!("in {}", path.display()))
            };
            println!("{}", score::score(&read(&truth)?, &read(&found)?, &Labels::read(&labels)?.stretches)?);
        }
        Command::Train { video, labels, output, signs, minutes, from, reviewed, boxes, preview } => {
            let labels = Labels::read(&labels)?;
            let known = match (reviewed, boxes) {
                (Some(reviewed), Some(boxes)) => train::Known::new(&Labels::read(&reviewed)?, &Boxes::read(&boxes)?),
                _ => train::Known::default(),
            };
            if let Some(folder) = preview {
                std::fs::create_dir_all(&folder)?;
                let mut painter =
                    synth::Painter::new(art::load(&signs)?, train::backgrounds(&video, &labels, &known, 60)?, 3)?;
                for i in 0..48 {
                    painter.scene().to_image().save(folder.join(format!("{i:02}.jpg")))?;
                }
                return Ok(());
            }
            let backgrounds = train::backgrounds(&video, &labels, &known, 1)?;
            train::train(backgrounds, &signs, from.as_deref(), &output, Duration::from_secs_f64(minutes * 60.0))?;
        }
        Command::Detect { video, model, output, labels, boxes } => {
            let stretches = labels.map(|l| Labels::read(&l)).transpose()?.map(|l| l.stretches);
            let wanted = |time: f64| {
                stretches.as_ref().is_none_or(|s| s.iter().any(|[from, to]| (from - 5.0..*to).contains(&time)))
            };
            let seen = match &boxes {
                Some(path) if path.exists() => Boxes::read(path)?,
                _ => Boxes::find(&video, &train::load(&model, &Device::flex())?, wanted)?,
            };
            if let Some(path) = &boxes {
                std::fs::write(path, serde_json::to_string(&seen)?)?;
            }
            let poses = video::read_track(&video)?;
            let frames = seen.frames(&poses);
            let found = detect::signs(&follow::follow(&frames), &frames);
            let signs: Vec<_> = found
                .iter()
                .enumerate()
                .map(|(i, sign)| geojson::Sign {
                    id: format!("sign-{i}"),
                    class: "sign",
                    time: sign.time,
                    at: sign.at,
                    score: Some(sign.score),
                    views: sign.views.clone(),
                })
                .collect();
            write(&output, &geojson::signs(&signs))?;
            println!("{} signs in {} frames", signs.len(), frames.len());
        }
        Command::Evaluate { video, labels, model } => {
            let model = train::load(&model, &Device::flex())?;
            evaluate::evaluate(&video, &Labels::read(&labels)?, &model, &[0.2, 0.3, 0.4, 0.5, 0.6])?;
        }
    }
    Ok(())
}

fn write(path: &Path, json: &Value) -> Result<()> {
    std::fs::write(path, json.to_string()).with_context(|| format!("write {}", path.display()))
}
