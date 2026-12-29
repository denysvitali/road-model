# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). All Rust, including training.

**Now:** reads Tesla dashcam video with its telemetry, puts hand-labelled signs on the map and scores found ones against them. The models come next.

```sh
mise install
mise exec -- cargo run --release -- track drive.mp4 track.geojson   # open in QGIS
mise exec -- cargo run --release -- frames drive.mp4 data/frames --from 60 --to 90
mise exec -- cargo run --release -- locate drive.mp4 data/labels.json data/truth.geojson
mise exec -- cargo run --release -- score data/labels.json data/truth.geojson found.geojson
```

[Labels](docs/labels.md) · [Camera](src/camera.rs)

Videos must be fragmented MP4 with H.264 and [Tesla's telemetry](https://github.com/teslamotors/dashcam).

## Plan

- [x] Read video and telemetry, smooth the track
- [x] Calibrate the camera from the footage
- [x] Locate a sign from its boxes in several frames, with an error estimate
- [x] Scoring tool
- [ ] Hand-checked test stretches: city, main road, motorway, tunnel
- [ ] Sign and paint models, small enough to train on a CPU
- [ ] Follow detections from frame to frame
- [ ] Match to OSM roads, export GeoJSON and import into fsdviz
