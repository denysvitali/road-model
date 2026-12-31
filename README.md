# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). All Rust, including training.

**Now:** of the signs in Tesla dashcam video it sees 77 %, reads 65 % and puts half on the map, by day and by night. It also maps the paint on the road and the lanes: on motorways their number is mostly right 64 to 72 % of the time and off by at most one 97 %, but one drive has [far less](docs/markings.md#lanes) where there are three. In city streets and into a low sun it still misses most lanes.

```sh
mise install
mise exec -- cargo run --release -- track drive.mp4 track.geojson   # open in QGIS
mise exec -- cargo run --release -- frames drive.mp4 data/frames --from 60 --to 90
mise exec -- cargo run --release -- locate data/drive1/video.mp4 data/drive1/labels.json data/drive1/truth.geojson
mise exec -- cargo run --release -- train data/finder.model data/drive1
mise exec -- cargo run --release -- train-judge data/judge.model data/drive1
mise exec -- cargo run --release -- detect drive.mp4 data/finder.model found.geojson --judge data/judge.model
mise exec -- cargo run --release -- train-paint data/paint.model data/drive1
mise exec -- cargo run --release -- markings drive.mp4 data/paint.model markings.geojson
mise exec -- cargo run --release -- score data/drive1/labels.json data/drive1/truth.geojson found.geojson
```

[Training](docs/training.md) · [Road markings](docs/markings.md) · [OSM roads](docs/osm.md) · [Labels](docs/labels.md) · [Camera](src/camera.rs)

Videos must be fragmented MP4 with H.264 and [Tesla's telemetry](https://github.com/teslamotors/dashcam).

## Plan

- [x] Read video and telemetry, smooth the track
- [x] Calibrate the camera from the footage
- [x] Locate a sign from its boxes in several frames, with an error estimate
- [x] Scoring tool
- [x] Hand-checked test stretches: city, main road, motorway, tunnel, night
- [x] Sign finder, small enough to train on a CPU
- [x] Follow signs from frame to frame, and judge them by all their views
- [x] Tell signs apart
- [x] Lines, zebra crossings and hatched areas
- [x] Lanes, counted from the one the car is in
- [ ] Stop and give-way lines, arrows
- [x] Match to OSM roads
- [ ] Suggest what OSM lacks, for a person to check
- [ ] Import into fsdviz
