# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). All Rust, including training.

**Now:** reads Tesla dashcam video with its telemetry. The models come next.

```sh
mise install
mise exec -- cargo run --release -- track drive.mp4 track.geojson   # open in QGIS
mise exec -- cargo run --release -- frames drive.mp4 data/frames --from 60 --to 90
```

Videos must be fragmented MP4 with H.264 and [Tesla's telemetry](https://github.com/teslamotors/dashcam).

## Plan

- [x] Read video and telemetry, smooth the track
- [ ] Calibrate the camera from the footage
- [ ] Hand-checked test stretches and a scoring tool
- [ ] Sign and paint models, small enough to train on a CPU
- [ ] Track objects over several frames and triangulate them, with an error estimate
- [ ] Match to OSM roads, export GeoJSON and import into fsdviz
