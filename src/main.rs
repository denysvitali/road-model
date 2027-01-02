mod art;
mod atlas;
mod attach;
mod camera;
mod compare;
mod detect;
mod evaluate;
mod follow;
mod geojson;
mod geometry;
mod ground;
mod judge;
mod kinds;
mod labels;
mod lane_count;
mod lane_test;
mod lanes;
mod locate;
mod model;
mod mp4;
mod osm;
mod paint;
mod paint_labels;
mod paint_test;
mod roadside;
mod roadwork;
mod route;
mod scene;
mod score;
mod segment;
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
use crate::judge::Judge;
use crate::labels::{Labels, Sign, View};
use crate::locate::Source;
use crate::osm::Roads;
use crate::paint::Reader;
use crate::paint_labels::PaintLabels;
use crate::roadwork::Crew;
use crate::train::Drive;

/// Finds street signs and road markings in drive videos and puts them on the map.
#[derive(Parser)]
enum Command {
    /// Learn single-frame sign depth from motion across reviewed tracks.
    TrainDepth {
        output: PathBuf,
        #[arg(required = true)]
        drives: Vec<PathBuf>,
        #[arg(long, default_value = "data/judge.model")]
        judge: PathBuf,
    },
    /// Check single-frame range by matching the same sign across reserved stretches.
    EvaluateDepth {
        model: PathBuf,
        #[arg(required = true)]
        drives: Vec<PathBuf>,
        #[arg(long, default_value = "data")]
        models: PathBuf,
        /// Include wall visibility and stacked signs from predicted segmentation.
        #[arg(long)]
        mask: bool,
    },
    /// Predict a colour-coded semantic mask for a 1280 x 960 JPEG.
    Segment {
        frame: PathBuf,
        /// Lossless PNG.
        output: PathBuf,
        #[arg(long, default_value = "data/segment.model")]
        model: PathBuf,
    },
    /// First stage: learn segmentation features from crops of the training frames.
    TrainEncoder {
        output: PathBuf,
        /// Repeat for multiple drives. Video-only drives need --include-video.
        #[arg(long, default_value = "data/drive2")]
        drive: Vec<PathBuf>,
        #[arg(long, default_value_t = 18.0)]
        minutes: f64,
        /// A crop network checkpoint or a complete segmentation model.
        #[arg(long)]
        from: Option<PathBuf>,
        #[arg(long, default_value_t = 0.003)]
        learning_rate: f64,
        /// Also decode the labels in segments/extra from the private video.
        #[arg(long)]
        include_video: bool,
    },
    /// Second stage: learn a pixel classifier on full-frame features and bundle both stages.
    TrainSegment {
        encoder: PathBuf,
        output: PathBuf,
        /// Repeat for multiple drives. Video-only drives need --include-video.
        #[arg(long, default_value = "data/drive2")]
        drive: Vec<PathBuf>,
        #[arg(long, default_value_t = 3.0)]
        minutes: f64,
        #[arg(long, default_value_t = 0.002)]
        learning_rate: f64,
        /// Continue training the classifier head from a complete segmentation model.
        #[arg(long)]
        continue_head: bool,
        /// Also decode the labels in segments/extra from the private video.
        #[arg(long)]
        include_video: bool,
    },
    /// Score predictions against masks on held-out stretches.
    EvaluateSegment {
        model: PathBuf,
        #[arg(long, default_value = "data/drive2")]
        drive: PathBuf,
        /// Report fit on training images instead.
        #[arg(long)]
        train: bool,
        /// Read labelled frames without public JPEGs from video.mp4.
        #[arg(long)]
        include_video: bool,
    },
    /// Extract a local 3D scene in metres from a calibrated 1280 x 960 JPEG.
    Scene {
        frame: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "data")]
        models: PathBuf,
        /// Estimate structures and vehicle footprints from semantic segmentation.
        #[arg(long)]
        mask: bool,
        /// Experimental sign depth model. Omit for the usual size priors.
        #[arg(long)]
        depth: Option<PathBuf>,
    },
    /// Write the driven track as GeoJSON.
    Track {
        video: PathBuf,
        output: PathBuf,
        /// Include raw and smoothed lane counts from the whole drive's markings.
        #[arg(long)]
        markings: Option<PathBuf>,
        /// Experimental. Infer extra motorway lanes beyond repeated dashes.
        #[arg(long, requires = "markings")]
        beyond_dashes: bool,
        /// Experimental. Check for pairs of motorway dashes in the video.
        #[arg(long, conflicts_with = "beyond_dashes", requires = "markings")]
        image_dashes: bool,
    },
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
    /// Train the sign finder on drives, except near their test stretches.
    Train {
        /// Where to save the model.
        output: PathBuf,
        /// Folders with a video and its labels, see docs/training.md.
        #[arg(required = true)]
        drives: Vec<PathBuf>,
        /// Folder with SVG pictures of signs.
        #[arg(long, default_value = "assets/signs")]
        signs: PathBuf,
        #[arg(long, default_value_t = 60.0)]
        minutes: f64,
        /// Go on from this model.
        #[arg(long)]
        from: Option<PathBuf>,
        /// Write some training pictures to this folder instead.
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// Train the judge, which decides which finds are signs, on reviewed drives.
    TrainJudge {
        /// Where to save the model.
        output: PathBuf,
        #[arg(required = true)]
        drives: Vec<PathBuf>,
        #[arg(long, default_value = "assets/signs")]
        signs: PathBuf,
        #[arg(long, default_value_t = 20.0)]
        minutes: f64,
        /// Go on from this model.
        #[arg(long)]
        from: Option<PathBuf>,
    },
    /// Train the network that finds road markings.
    TrainPaint {
        /// Where to save the model.
        output: PathBuf,
        #[arg(required = true)]
        drives: Vec<PathBuf>,
        #[arg(long, default_value_t = 45.0)]
        minutes: f64,
        /// Peak learning rate. Use a smaller value for short fine-tuning runs.
        #[arg(long, default_value_t = train::LEARNING_RATE)]
        learning_rate: f64,
        /// Go on from this model.
        #[arg(long)]
        from: Option<PathBuf>,
        /// Also learn from the paint that this model sees where nobody reviewed.
        #[arg(long)]
        teacher: Option<PathBuf>,
        /// Write some training pictures to this folder instead.
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// Find the signs of a video and put them on the map, as GeoJSON.
    Detect {
        video: PathBuf,
        model: PathBuf,
        output: PathBuf,
        /// Let this model decide which finds are signs.
        #[arg(long)]
        judge: Option<PathBuf>,
        /// Leave out signs with a lower score, 0 to 1.
        #[arg(long, default_value_t = 0.5)]
        score: f32,
        /// Only look at the stretches of this label file.
        #[arg(long)]
        labels: Option<PathBuf>,
        /// Keep what the model saw here, and use it if it exists.
        #[arg(long)]
        boxes: Option<PathBuf>,
    },
    /// Find the road markings of a video and put them on the map, as GeoJSON.
    Markings {
        video: PathBuf,
        model: PathBuf,
        output: PathBuf,
        /// First second to look at.
        #[arg(long, default_value_t = 0.0)]
        from: f64,
        /// Stop before this second.
        #[arg(long, default_value_t = f64::INFINITY)]
        to: f64,
    },
    /// Cut the roads near a drive out of OpenStreetMap extracts.
    Roads {
        video: PathBuf,
        output: PathBuf,
        /// Files in the PBF format, for example of a region from Geofabrik.
        #[arg(required = true)]
        extracts: Vec<PathBuf>,
    },
    /// Say for each sign and marking of a drive which road it is on.
    Attach {
        video: PathBuf,
        /// From `roads`.
        roads: PathBuf,
        /// GeoJSON from `detect` or `markings`.
        input: PathBuf,
        output: PathBuf,
    },
    /// List where a drive and OpenStreetMap disagree about zebra crossings, and signs it lacks, to look at.
    Compare {
        video: PathBuf,
        /// From `roads`.
        roads: PathBuf,
        /// GeoJSON from `markings`, after `attach`.
        markings: PathBuf,
        output: PathBuf,
        /// GeoJSON from `detect`: also list stop and give-way signs and speed limits not in OSM.
        #[arg(long)]
        signs: Option<PathBuf>,
    },
    /// Compare the road markings that a model sees with labelled ones.
    EvaluatePaint {
        video: PathBuf,
        labels: PathBuf,
        model: PathBuf,
        /// Draw what it sees to this folder.
        #[arg(long)]
        draw: Option<PathBuf>,
    },
    /// Compare the number of lanes beside the car with OpenStreetMap, at every frame.
    EvaluateLanes {
        video: PathBuf,
        /// From `roads`.
        roads: PathBuf,
        /// GeoJSON from `markings`, of the whole video.
        markings: PathBuf,
        /// Estimate the count with neighbouring frames.
        #[arg(long)]
        smooth: bool,
        /// Experimental. Infer extra motorway lanes beyond repeated dashes.
        #[arg(long, requires = "smooth")]
        beyond_dashes: bool,
        /// Experimental. Check for pairs of motorway dashes in the video.
        #[arg(long, conflicts_with = "beyond_dashes", requires = "smooth")]
        image_dashes: bool,
        /// Score only the reserved stretches in this drive's labels.json.
        #[arg(long)]
        labels: Option<PathBuf>,
    },
    /// Count the labelled signs that a model finds.
    Evaluate { video: PathBuf, labels: PathBuf, model: PathBuf },
}

fn main() -> Result<()> {
    match Command::parse() {
        Command::TrainDepth { output, drives, judge } => scene::depth::train(&drives, &judge, &output)?,
        Command::EvaluateDepth { model, drives, models, mask } => {
            scene::depth::evaluate(&drives, &models, &model, mask)?
        }
        Command::Segment { frame, output, model } => segment::predict(&model, &frame, &output)?,
        Command::TrainEncoder { output, drive, minutes, from, learning_rate, include_video } => {
            let time = Duration::try_from_secs_f64(minutes * 60.0)?;
            segment::train_encoder(&drive, from.as_deref(), &output, time, learning_rate, include_video)?;
        }
        Command::TrainSegment { encoder, output, drive, minutes, learning_rate, continue_head, include_video } => {
            let time = Duration::try_from_secs_f64(minutes * 60.0)?;
            segment::train(&drive, &encoder, &output, time, learning_rate, continue_head, include_video)?;
        }
        Command::EvaluateSegment { drive, model, train, include_video } => {
            segment::evaluate(&model, &drive, train, include_video)?;
        }
        Command::Scene { frame, output, models, mask, depth } => {
            let image = image::open(frame)?.into_rgb8();
            let device = Device::flex();
            let finder = train::load(&models.join("finder.model"), &device)?;
            let judge = Judge::load(&models.join("judge.model"), &device)?;
            let paint = Reader::load(&models.join("paint.model"), &device)?;
            let labels =
                mask.then(|| segment::predict_labels(&models.join("segment.model"), &models, &image)).transpose()?;
            let depth = depth.map(|path| scene::depth::Depth::load(&path, &device)).transpose()?;
            let mut scene = scene::extract(&image, &finder, &judge, &paint, depth.as_ref(), labels.as_deref())?;
            scene.select_depth();
            std::fs::write(output, serde_json::to_vec(&scene)?)?;
        }
        Command::Track { video, output, markings, beyond_dashes, image_dashes } => {
            let poses = video::read_track(&video)?;
            let counts = markings
                .map(|path| {
                    lane_count::estimate(&read(&path)?, &poses, lane_check(&video, beyond_dashes, image_dashes))
                })
                .transpose()?;
            write(&output, &geojson::track(&poses, counts.as_deref()))?;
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
                match locate::locate(&seen, Source::Person, None) {
                    Some(at) => signs.push(geojson::Sign {
                        id: id.clone(),
                        class,
                        time,
                        at: Some(at),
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
            println!("{}", score::score(&read(&truth)?, &read(&found)?, &Labels::read(&labels)?)?);
        }
        Command::Train { output, drives, signs, minutes, from, preview } => {
            let drives = drives.iter().map(|folder| Drive::read(folder)).collect::<Result<Vec<_>>>()?;
            if let Some(folder) = preview {
                std::fs::create_dir_all(&folder)?;
                let mut painter = synth::Painter::new(art::load(&signs)?, train::backgrounds(&drives, 0.03)?, 3)?;
                for i in 0..48 {
                    painter.scene().framed().save(folder.join(format!("{i:02}.jpg")))?;
                }
                return Ok(());
            }
            let backgrounds = train::backgrounds(&drives, 1.0)?;
            train::train(backgrounds, &signs, from.as_deref(), &output, Duration::from_secs_f64(minutes * 60.0))?;
        }
        Command::TrainJudge { output, drives, signs, minutes, from } => {
            let drives = drives.iter().map(|folder| Drive::read(folder)).collect::<Result<Vec<_>>>()?;
            judge::train(&drives, &signs, from.as_deref(), &output, Duration::from_secs_f64(minutes * 60.0))?;
        }
        Command::TrainPaint { output, drives, minutes, learning_rate, from, teacher, preview } => {
            ensure!(learning_rate.is_finite() && learning_rate > 0.0, "expected a positive learning rate");
            let drives = drives.iter().map(|folder| Drive::read(folder)).collect::<Result<Vec<_>>>()?;
            let teacher = teacher.map(|path| Reader::load(&path, &Device::flex())).transpose()?;
            if let Some(folder) = preview {
                std::fs::create_dir_all(&folder)?;
                let mut crew = Crew::new(train::roads(&drives, 0.05)?, teacher.as_ref(), 3)?;
                for i in 0..24 {
                    crew.scene().to_image().save(folder.join(format!("{i:02}.jpg")))?;
                }
                return Ok(());
            }
            let crew = Crew::new(train::roads(&drives, 1.0)?, teacher.as_ref(), 2)?;
            paint::train(crew, from.as_deref(), &output, Duration::from_secs_f64(minutes * 60.0), learning_rate)?;
        }
        Command::Detect { video, model, output, judge, score, labels, boxes } => {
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
            let frames = match judge {
                Some(judge) => seen.judged(&video, &Judge::load(&judge, &Device::flex())?, &poses)?,
                None => seen.frames(&poses),
            };
            let mut found = detect::place(&follow::follow(&frames), &frames);
            found.retain(|sign| sign.is_sure(score));
            let signs: Vec<_> = found
                .iter()
                .enumerate()
                .map(|(i, sign)| geojson::Sign {
                    id: format!("sign-{i}"),
                    class: sign.kind.map_or("sign", |kind| kinds::KINDS[kind]),
                    time: sign.time,
                    at: sign.at,
                    score: Some(sign.score),
                    views: sign.views.clone(),
                })
                .collect();
            write(&output, &geojson::signs(&signs))?;
            let placed = signs.iter().filter(|sign| sign.at.is_some()).count();
            println!("{} signs in {} frames, {placed} with a place on the map", signs.len(), frames.len());
        }
        Command::Markings { video, model, output, from, to } => {
            let reader = Reader::load(&model, &Device::flex())?;
            let poses = video::read_track(&video)?;
            let (found, lanes) = atlas::markings(&video, &reader, &poses, |time| (from..to).contains(&time))?;
            write(&output, &geojson::markings(&found, &lanes))?;
            println!("{} markings and {} lanes", found.len(), lanes.len());
        }
        Command::Roads { video, output, extracts } => {
            let roads = Roads::extract(&extracts, &video::read_track(&video)?)?;
            std::fs::write(&output, serde_json::to_string(&roads)?)?;
            println!("{} roads and {} signs, crossings and the like", roads.ways.len(), roads.points.len());
        }
        Command::Attach { video, roads, input, output } => {
            let mut json = read(&input)?;
            let poses = video::read_track(&video)?;
            let count = attach::attach(&mut json, &Roads::load(&roads)?, &poses)?;
            write(&output, &json)?;
            println!("{count} on a road");
        }
        Command::Compare { video, roads, markings, output, signs } => {
            let signs = signs.map(|path| read(&path)).transpose()?;
            let list = compare::compare(
                &read(&markings)?,
                signs.as_ref(),
                Some(&video),
                &Roads::load(&roads)?,
                &video::read_track(&video)?,
            )?;
            write(&output, &list)?;
            let features = list["features"].as_array().map_or(&[][..], Vec::as_slice);
            let missing = features.iter().filter(|f| f["properties"]["difference"] == "not_in_osm").count();
            println!(
                "{missing} crossings and signs not in OSM, {} crossings in OSM without paint",
                features.len() - missing
            );
        }
        Command::EvaluatePaint { video, labels, model, draw } => {
            if let Some(folder) = &draw {
                std::fs::create_dir_all(folder)?;
            }
            let reader = Reader::load(&model, &Device::flex())?;
            paint_test::evaluate(&video, &PaintLabels::read(&labels)?, &reader, draw.as_deref())?;
        }
        Command::EvaluateLanes { video, roads, markings, smooth, beyond_dashes, image_dashes, labels } => {
            let poses = video::read_track(&video)?;
            let estimates =
                lane_count::estimate(&read(&markings)?, &poses, lane_check(&video, beyond_dashes, image_dashes))?;
            let labels = labels.as_deref().map(Labels::read).transpose()?;
            let lanes = estimates.iter().map(|e| if smooth { e.lanes } else { e.raw });
            println!("{}", lane_test::count(&Roads::load(&roads)?, &poses, lanes, labels.as_ref())?);
        }
        Command::Evaluate { video, labels, model } => {
            let model = train::load(&model, &Device::flex())?;
            evaluate::evaluate(&video, &Labels::read(&labels)?, &model, &[0.2, 0.3, 0.4, 0.5, 0.6])?;
        }
    }
    Ok(())
}

fn read(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
}

fn write(path: &Path, json: &Value) -> Result<()> {
    std::fs::write(path, json.to_string()).with_context(|| format!("write {}", path.display()))
}

fn lane_check(video: &Path, beyond_dashes: bool, image_dashes: bool) -> lane_count::Check<'_> {
    if image_dashes {
        lane_count::Check::Image(video)
    } else if beyond_dashes {
        lane_count::Check::BeyondDashes
    } else {
        lane_count::Check::None
    }
}
