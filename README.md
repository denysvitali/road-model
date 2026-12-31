# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). All Rust, including training.

**Now:** of the signs in Tesla dashcam video it sees 77 %, reads 65 % and puts half on the map, by day and by night. It also maps the paint on the road and the lanes: on motorways with two or three, and on main roads at night, their number is mostly right [some 80 % of the time](docs/markings.md#lanes) and off by at most one 97 %. It is worse where a motorway widens for a while, in city streets and into a low sun.

```sh
mise install
mise exec -- cargo run --release -- track drive.mp4 track.geojson   # open in QGIS
mise exec -- cargo run --release -- frames drive.mp4 data/frames --from 60 --to 90
mise exec -- cargo run --release -- locate data/drive1/video.mp4 data/drive1/labels.json data/drive1/truth.geojson
mise exec -- cargo run --release -- train data/finder-new.model data/drive1
mise exec -- cargo run --release -- train-judge data/judge-new.model data/drive1
mise exec -- cargo run --release -- detect drive.mp4 data/finder.model found.geojson --judge data/judge.model
mise exec -- cargo run --release -- train-paint data/paint-new.model data/drive1
mise exec -- cargo run --release -- markings drive.mp4 data/paint.model markings.geojson
mise exec -- cargo run --release -- score data/drive1/labels.json data/drive1/truth.geojson found.geojson
```

[Training](docs/training.md) · [Road markings](docs/markings.md) · [OSM roads](docs/osm.md) · [Labels](docs/labels.md) · [Camera](src/camera.rs)

Videos must be fragmented MP4 with H.264 and [Tesla's telemetry](https://github.com/teslamotors/dashcam).

The trained models are in `data`, so `detect` and `markings` work right away. What is done and what comes next is in [TODO.md](TODO.md).
