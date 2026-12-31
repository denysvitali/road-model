# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). Training and inference are written in Rust.

**Now:** of the signs in Tesla dashcam video it sees 77 %, reads 65 % and puts half on the map, by day and by night. It also maps the paint on the road and the lanes: on motorways with two or three, and on main roads at night, their number is mostly right [some 80 % of the time](docs/markings.md#lanes) and off by at most one 97 %. It is worse where a motorway widens for a while, in city streets and into a low sun.

## [Try the frame explorer ↗](https://denysvitali.github.io/road-model/)

Choose one of 12 frames. Drag the divider in **Split** to compare the original with the detections, toggle layers, or lower the confidence threshold to see less certain signs. Inference runs on your CPU in a WebAssembly worker.

| Source frame | Browser detections at 90% sign confidence |
| --- | --- |
| [![Pedestrian crossing and traffic island](data/drive2/pictures/514326.jpg)](https://denysvitali.github.io/road-model/#514326) | [![Two crossing signs and a keep-right sign above the painted stripes](docs/examples/crossing.jpg)](https://denysvitali.github.io/road-model/#514326) |
| [![Road dividing at a bend](data/drive2/pictures/361876.jpg)](https://denysvitali.github.io/road-model/#361876) | [![Speed limit, overtaking restriction and curve marker with lane lines and hatching](docs/examples/split.jpg)](https://denysvitali.github.io/road-model/#361876) |
| [![Motorway exit with overhead boards](data/drive2/pictures/1238055.jpg)](https://denysvitali.github.io/road-model/#1238055) | [![Two direction boards and lane markings at the exit](docs/examples/exit.jpg)](https://denysvitali.github.io/road-model/#1238055) |

Click a picture to open that frame. Green boxes show signs, cyan shows lines and pink shows crossing stripes. The model can miss paint, including much of the exit arrow in the last frame. These examples include training views. See the [paint evaluation](docs/markings.md#current-paint-model) for results on held-out stretches.

### Segment a frame

Open the [held-out crossing](https://denysvitali.github.io/road-model/#514326/mask), select **Photo / predicted** and drag the divider. **Mask** predicts one of 21 classes for every pixel, including poles, bollards, signs, vehicles, curbs, walls and guardrails. You can also adjust opacity, zoom in, isolate a class or save the complete colour PNG.

| Roundabout · training example | Crossing · held out |
| --- | --- |
| [![Roundabout prediction](docs/examples/roundabout-mask.png)](https://denysvitali.github.io/road-model/#155437/mask) | [![Crossing prediction](docs/examples/crossing-mask.png)](https://denysvitali.github.io/road-model/#514326/mask) |

On the [roundabout](https://denysvitali.github.io/road-model/#155437/mask), **Manual / predicted** shows the [hand-drawn reference](https://denysvitali.github.io/road-model/roundabout.html) on the left and the prediction on the right. The model trained on this image. It still merges the three signs and misses parts of thin poles. **Detections** reads individual signs and **3D** uses its own geometry estimates.

The model now combines features learned from 40 annotated frames with [DINOv2](https://huggingface.co/facebook/dinov2-with-registers-small). On the three public held-out images, mean IoU rose from 25.50% to 42.07% and pixel accuracy from 82.74% to 87.17%. [See results on all ten held-out frames across three drives](docs/segmentation.md#results).

The first time you choose **Mask**, the browser downloads 24.7 MB of additional weights. **Open JPEG** processes a 1280 × 960 frame on your device. Images stay local.

### Compare the photo and the 3D scene

[![A roundabout approach in the camera and the reconstructed view](docs/examples/roundabout.jpg)](https://denysvitali.github.io/road-model/#155437/compare)

[Open the roundabout](https://denysvitali.github.io/road-model/#155437/compare) or [inspect motorway walls](https://denysvitali.github.io/road-model/#2729611/compare). **Compare** keeps the original camera position. Drag the divider or select **Side by side**. In **3D**, raise the camera or move sideways to inspect the spacing. The grid is 2 m. The renderer builds the scene from the extracted geometry and [sign graphics](assets/signs), without the photo.

**Open JPEG** runs locally on a 1280 × 960 frame. The scale assumes [one calibrated camera](src/camera.rs) and flat ground. The [roadside detector](src/roadside.rs) looks for paired edges of poles, bollards, curbs, walls and guardrails. These are estimates. It can join unrelated edges, confuse low walls with guardrails and miss objects whose bases are hidden. Vehicles, vegetation and buildings are outside the simulation. Sign supports and surface styles are illustrative.

**Save full scene JSON** exports all candidates before display filters. The `scene` command produces the same format. Coordinates are metres right, up from the road and ahead. Each structure has two ground endpoints (identical for posts), height and width. Paint cells are rectangles given by left, far, right and near. Sign depth uses typical sign sizes. If an estimated wall would hide the sign, we move it forward along the viewing ray and set `wall_limited`. For signs, `depth_error` includes size and pixel uncertainty and any such adjustment. For roadside structures, it estimates how much depth changes for a 12 px contact error. Neither is a measured accuracy guarantee. A good visual match from the original viewpoint alone cannot verify depth.

## Command line

```sh
mise install
mise exec -- cargo run --release -- segment data/drive2/pictures/155437.jpg data/mask.png
mise exec -- cargo run --release -- scene data/drive2/pictures/155437.jpg data/scene.json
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
