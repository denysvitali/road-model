# road-model

- **Private footage.** Never commit videos, frames, their GPS tracks or the link to them, nor labels and located signs. Keep them in `/data` (ignored). Tests use synthetic data.
- Rust only, training included ([Burn](https://github.com/tracel-ai/burn), `flex` backend). No Python in the repo.
- CPU only, for training and inference. Budget: about 100k parameters trains at 0.6 s per batch of 8 256 px crops on 4 cores.
- Footage has one keyframe every 0.5–1 s (about 18 m). Don't rely on dense video.
- GPS positions are up to 0.1 s old and headings 0.57 s. Use `track::Pose`, not raw telemetry.
- `camera.rs` is calibrated for one car. Other footage needs its own constants.
- Score on road stretches that were never trained on. Every mapped object carries its position error.
- Before pushing: `mise exec -- cargo fmt --check && mise exec -- cargo clippy --all-targets -- -D warnings && mise exec -- cargo test`
