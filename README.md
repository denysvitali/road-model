# road-model

Finds street signs and road markings in drive videos and puts them on the map, to enrich
[fsdviz](https://github.com/denysvitali/fsdviz). Training and inference are written in Rust.

It sees 77 % of the signs in Tesla dashcam video, reads 65 % and puts half on the map, by day and by night. It also maps [road markings and lanes](docs/markings.md#lanes).

Across seven development drives, the mapped lanes give the exact count on 71.8 % of 10,908 frames with a reference. [Using nearby frames](docs/markings.md#counts-from-nearby-frames) raises that to **80.4 %**. The optional [image check for motorway dashes](docs/markings.md#dashes-in-the-original-image) reaches **82.4 %** overall and ties the default at 70.5 % on reserved stretches. The older `--beyond-dashes` gets 83.4 % overall and 63.2 % on reserved stretches. On [two other drives](docs/markings.md#on-a-new-drive) the image check scored 50.2 % and 81.7 %.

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

On the [roundabout](https://denysvitali.github.io/road-model/#155437/mask), **Manual / predicted** shows the [hand-drawn reference](https://denysvitali.github.io/road-model/roundabout.html) alongside the prediction. Zoom in on the two triangles and the small panel between them. The model trained on this frame. A final pass uses dark gaps in the photo to separate adjacent sign faces.

The model combines [DINOv2](https://huggingface.co/facebook/dinov2-with-registers-small) with local features learned from 51 annotated frames. Averaging each drive equally, mean intersection over union (IoU) rose from 42.2% to 44.8% across 15 held-out frames. The largest gain came on wet roads. On the three public test frames, pole IoU improved from 12.7% to 31.3%, while signs and bollards lost ground. [See all four drives and 21 classes](docs/segmentation.md#results).

**Open JPEG** processes a 1280 × 960 frame on your device. The first use of segmentation downloads 24.7 MB of additional weights. Images stay local.

### Compare the photo and the 3D scene

[![Roundabout photo beside the scene reconstructed from the predicted mask, signs and road markings](docs/examples/roundabout.jpg)](https://denysvitali.github.io/road-model/#155437/compare/mask)

[Compare the roundabout](https://denysvitali.github.io/road-model/#155437/compare/mask) or choose **Compare in 3D** from any mask. Drag the divider or select **Side by side**. The [movable 3D view](https://denysvitali.github.io/road-model/#155437/world/mask) lets you raise the camera or shift sideways. Grid lines are 2 m apart. The renderer uses the scene geometry and [sign graphics](assets/signs). It has no access to the source photo.

**Use mask geometry** traces curved walls, curbs and guardrails and places vehicles, poles and bollards at their estimated ground contacts. Raise the camera and toggle **Ground surfaces** to see the road, sidewalk, verge and parking areas. The dark grid shows where the model has no surface estimate. Uncheck **Use mask geometry** for the faster [edge detector](https://denysvitali.github.io/road-model/#2729611/compare), which skips segmentation and vehicles.

The sign and paint models supply individual sign faces and road markings. Closely aligned signs with compatible depth estimates can share one post. A blank panel under a sign indicates a possible supplementary plate with unknown text.

When projected back into the photo, the reconstructed road reached 89.8–93.1% overlap with hand-drawn labels across four held-out sets. Sidewalks and verges were less consistent. Parking stayed below 1% where measurable. [See the surface results](docs/segmentation.md#do-the-surfaces-line-up-with-the-photo)

The reconstruction assumes flat ground and [one calibrated camera](src/camera.rs). Hidden or clipped objects can disappear, including the parked cars on the right. Vehicle length is estimated at 2.2 times visible width, with all vehicles aligned to the camera. Sign supports and surface styles are illustrative. Buildings and vegetation are only shown in the mask.

**Save full scene JSON** exports all candidates before display filters, using the selected sign depth method. The `scene` command produces the same format. Coordinates are metres right, up from the road and ahead. Each structure has two endpoints (identical for posts, far and near for vehicles), height and width. Paint cells are rectangles given by left, far, right and near. The `surfaces` polygons use vertices of the form `[right, ahead, depth_error]` in metres.

Sign depth defaults to typical sign sizes. Toggle **Learned sign depth** to try a correction learned from 501 sign tracks. On 60 matched pairs from held-out roads with mask geometry, the pooled median gap between two estimates of the same sign fell from 6.33 to 5.61 m, the mean from 8.21 to 7.24 m and the 90th percentile from 16.43 to 13.92 m (38 of 60 pairs improved). It remains opt-in. [Training and results](docs/depth.md)

If an estimated wall would hide a sign, we move it forward along the viewing ray and set `wall_limited`. For signs, `depth_error` includes size and pixel uncertainty and any such adjustment. For roadside structures and ground vertices, it estimates how much depth changes for a 12 px contact error. A close visual match can still be metres off in depth. [Geometry and limitations](docs/segmentation.md#reconstruct-a-scene)

## Command line

```sh
mise install
mise exec -- cargo run --release -- segment data/drive2/pictures/155437.jpg data/mask.png
mise exec -- cargo run --release -- scene data/drive2/pictures/155437.jpg data/scene.json --mask
mise exec -- cargo run --release -- track drive.mp4 track.geojson   # open in QGIS
mise exec -- cargo run --release -- frames drive.mp4 data/frames --from 60 --to 90
mise exec -- cargo run --release -- locate data/drive1/video.mp4 data/drive1/labels.json data/drive1/truth.geojson
mise exec -- cargo run --release -- train data/finder-new.model data/drive1
mise exec -- cargo run --release -- train-judge data/judge-new.model data/drive1
mise exec -- cargo run --release -- detect drive.mp4 data/finder.model found.geojson --judge data/judge.model
mise exec -- cargo run --release -- train-paint data/paint-new.model data/drive1
mise exec -- cargo run --release -- markings drive.mp4 data/paint.model markings.geojson
mise exec -- cargo run --release -- track drive.mp4 track.geojson --markings markings.geojson
mise exec -- cargo run --release -- score data/drive1/labels.json data/drive1/truth.geojson found.geojson
```

[Training](docs/training.md) · [Road markings](docs/markings.md) · [OSM roads](docs/osm.md) · [Labels](docs/labels.md) · [Camera](src/camera.rs)

Videos must be fragmented MP4 with H.264 and [Tesla's telemetry](https://github.com/teslamotors/dashcam).

The trained models are in `data`, so `detect` and `markings` work right away. What is done and what comes next is in [TODO.md](TODO.md).
