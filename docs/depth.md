# Single-frame sign depth

[Open the roundabout in 3D](https://denysvitali.github.io/road-model/#155437/world/mask), raise the camera and toggle **Learned sign depth**. Check the metres under each sign. From the original viewpoint the face projects to the same pixels at either depth. Moving sideways makes the difference visible.

## Where the scale comes from

The default estimate multiplies the [usual sign height](../src/kinds.rs) by the camera focal length and divides by the detected height in pixels. A real sign can be smaller or larger than usual. The [optional model](../src/scene/depth.rs) learns a correction from repeated views of the same sign.

1. Use reviewed tracks from drives 1–5, excluding reserved stretches and a 15 s margin on each side. Re-run the sign judge on the reviewed crops to get its predicted classes and boxes.
2. Use [camera motion](../src/track.rs), bearing and apparent growth to [fit a position](../src/locate.rs) without a sign size prior. Reject poor fits. Convert the fitted range in each view to a physical height. These training targets inherit camera and pose errors.
3. Fit a regularized linear model to the log ratio of inferred and usual heights. Use the predicted kind, proportions, position relative to the camera centre and apparent size. A robust loss reduces the influence of outliers. Long tracks and less precise fits get lower weights.
4. At inference the 92 parameters need just the predicted box and kind. The correction is limited to a factor of 0.64–1.57. Skip direction boards, boxes touching the image edge, boxes smaller than 12 × 14 px and scores below 80%. Apply the wall and shared support constraints afterwards. A sign and its supplementary plate move together.

The feature set was chosen on 32 matched development pairs, excluded with a time margin from that fit. Training the published model on all eligible training views used **1,453 observations of 501 tracks**. The fit takes 120 full-batch AdamW steps on the CPU. The browser embeds the 772-byte model. Neither the model nor the exported scene needs a track or a location to run.

## How repeatable are the estimates?

Choose the first and last usable view of each labelled sign on reserved road stretches, before looking at detections. Require a box at least 16 × 22 px clear of the frame edge, poses 3–60 m apart and a usable label. Skip ambiguous labels, direction boards and city entrance signs. This gives 87 pairs in 99 distinct frames. Use the highest-overlap detection at each endpoint with score ≥90% and box IoU ≥0.30. **60 pairs matched at both ends.** The other 27 count against coverage. Neither estimator gets to choose easier endpoints.

Use the change in position and heading from `track::Pose` to express both sign centres in the first camera's ground frame. Report their horizontal separation in metres. A smaller gap means better repeatability. Two estimates can agree and both be wrong. Pose error and box jitter also affect this metric.

| Held-out drive | Matched / eligible | Median, usual size | Median, learned | Median, learned with mask | Improved with mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 26 / 38 | 6.23 | 5.04 | 5.38 | 16 |
| 2 | 8 / 12 | 4.60 | 7.36 | 7.36 | 4 |
| 3 | 5 / 7 | 6.95 | 10.77 | 10.77 | 2 |
| 4 | 12 / 15 | 6.46 | 5.20 | 5.20 | 9 |
| 5 | 9 / 15 | 7.63 | 13.35 | 13.35 | 4 |
| **Pooled** | **60 / 87** | **6.33** | **5.93** | **6.17** | **35** |

The usual-size medians were the same with or without mask constraints. The unconstrained comparison isolates sign size. With `--mask`, the evaluation uses the same predicted walls, supplementary plates and shared supports as the 3D viewer.

| Pooled gap in metres | Median | Mean | 90th percentile |
| --- | ---: | ---: | ---: |
| Usual size | 6.33 | 8.21 | 16.43 |
| Learned | 5.93 | 8.24 | 19.35 |
| Usual size with mask | 6.33 | 8.21 | 16.43 |
| Learned with mask | 6.17 | 8.27 | 19.35 |

The largest errors increased and the median got worse on three drives. **Usual sizes remain the default.** The JSON flag `learned_depth` records which method was selected. The reported `depth_error` propagates the existing uncertainty through the adjustment. It is a sensitivity estimate, with no calibrated coverage guarantee.

These results measure sign faces. The [4.2 m discrepancy for a signpost](segmentation.md#reconstruct-a-scene) concerns its detected ground contact. A visible sign often has a hidden or undetected base. We still need paired ground-contact labels to evaluate posts independently.

## Run it

The first command works with the public model and reviewed JPEG. Training and evaluation need the private videos alongside the published labels.

```sh
mise exec -- cargo build --release
target/release/road-model scene data/drive2/pictures/155437.jpg data/scene.json --mask --depth data/depth.model
target/release/road-model train-depth data/depth-new.model data/drive{1,2,3,4,5}
target/release/road-model evaluate-depth data/depth.model data/drive{1,2,3,4,5}
target/release/road-model evaluate-depth data/depth.model data/drive{1,2,3,4,5} --mask
```
