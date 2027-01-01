# road-model

- **Private footage.** This repo is public. Never commit videos, frames, their GPS tracks or the link to them, nor located signs. Keep them in `/data` (ignored). Annotations are never private: commit the labels of every drive as soon as they are made. They hold pixels and times only, no place names or numbers in ids. The few blurred `pictures` of `drive2` and the `signs` cropped from it are public too. Places may be recognisable in those, faces and plates never: look at each enlarged first, and add more only when the user agrees. Tests use synthetic data.
- Rust only, training included ([Burn](https://github.com/tracel-ai/burn), `flex` backend). No Python in the repo. Browser-only UI glue in `web`, inference in `src/web.rs`. Pages publishes the reviewed JPEGs in `data/drive2/pictures`.
- `data/{finder,judge,paint,segment,depth}.model` are public. Train into a new file. Replace a model only when it scores better. New sign kinds need a new judge and depth model in the same commit. [Learned sign depth](docs/depth.md) is experimental and opt-in.
- Segmentation uses `data/driveN/segments` and the frozen `data/dino.safetensors`. Keep the split and palette fixed. Only the approved roundabout annotation goes to Pages. See [training and evaluation](docs/segmentation.md).
- Status and next steps are in `TODO.md`. Keep it short and current.
- CPU only, for training and inference. The sign finder has 0.5 M parameters and trains on some 25 pictures of 256 px a second on 4 cores. Keep memory under 3 GB: more drives mean more pictures, so check at the start of a training.
- Burn runs a convolution on one thread. Split work by pictures instead, with `fork`ed models: plain clones share the gradient graph and deadlock.
- Footage has one keyframe every 0.5–1 s (about 18 m). Don't rely on dense video.
- GPS positions are up to 0.1 s old and headings 0.57 s. Use `track::Pose`, not raw telemetry.
- `camera.rs` is calibrated for one car. Other footage needs its own constants.
- `data/drive8` is only for testing: never train on it, and don't tune rules on it.
- Score on road stretches that were never trained on, and don't tune on their failures. Every mapped object carries its position error.
- Never write to OpenStreetMap, and never ask a map server about places of a drive: use regional extracts.
- Before pushing: `mise exec -- cargo fmt --check && mise exec -- cargo clippy --all-targets -- -D warnings && mise exec -- cargo test`
