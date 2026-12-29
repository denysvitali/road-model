mod geojson;
mod mp4;
mod telemetry;
mod track;
mod video;

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;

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
}

fn main() -> Result<()> {
    match Command::parse() {
        Command::Track { video, output } => {
            let poses = video::read_track(&video)?;
            std::fs::write(&output, geojson::track(&poses).to_string())
                .with_context(|| format!("write {}", output.display()))?;
            println!("{} frames with a position", poses.len());
        }
        Command::Frames { video, output, from, to } => {
            std::fs::create_dir_all(&output)?;
            let mut count = 0;
            video::read_frames(
                &video,
                |time| (from..to).contains(&time),
                |time, image| {
                    let path = output.join(format!("{:08}.jpg", (time * 1000.0).round()));
                    image.save(&path).with_context(|| format!("write {}", path.display()))?;
                    count += 1;
                    Ok(())
                },
            )?;
            ensure!(count > 0, "no frames between {from} and {to} s");
            println!("{count} frames");
        }
    }
    Ok(())
}
