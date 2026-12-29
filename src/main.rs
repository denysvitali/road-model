mod camera;
mod geojson;
mod labels;
mod locate;
mod mp4;
mod score;
mod telemetry;
mod track;
mod video;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::Value;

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
                    Some(at) => signs.push(geojson::Sign { id, class, time, at }),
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
    }
    Ok(())
}

fn write(path: &Path, json: &Value) -> Result<()> {
    std::fs::write(path, json.to_string()).with_context(|| format!("write {}", path.display()))
}
