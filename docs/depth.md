# Single-frame sign depth

[Open the roundabout in 3D](https://denysvitali.github.io/road-model/#155437/world/mask), raise the camera and toggle **Learned sign depth**. Check the metres under each sign. From the original viewpoint the face projects to the same pixels at either depth. Moving sideways makes the difference visible.

## Where the scale comes from

The default estimate multiplies the [usual sign height](../src/kinds.rs) by the camera focal length and divides by the detected height in pixels. A real sign can be smaller or larger than usual. The [optional model](../src/scene/depth.rs) learns a correction from repeated views of the same sign.

1. Use reviewed tracks from drives 1–5, excluding reserved stretches and a 15 s margin on each side. Re-run the sign judge on the reviewed crops to get its predicted classes and boxes.
2. Use [camera motion](../src/track.rs), bearing and apparent growth to [fit a position](../src/locate.rs) without a sign size prior. Reject poor fits. Convert the fitted range in each view to a physical height. These training targets inherit camera and pose errors.
3. Fit a regularized linear model to the log ratio of inferred and usual heights. Use the predicted kind, lateral offset, above-camera mounting ratio (`max(0, (up - 1.5) / 1.5)` so low-mounted signs on bollards or tripods never extrapolate upward), and aspect ratio only for variable-shape signs (not fixed circles, triangles, octagons, or square crossings where `w < h` reflects oblique viewing). Drop apparent pixel scale so far and near views stay consistent. Optimize a pseudo-Huber loss on signed relative metre error (`exp(pred - y) - 1`), which penalizes depth overestimation more than underestimation, with L2 regularization on both weights and bias. Balance fast (`>= 22 m/s`) and slow (`< 22 m/s`) training tracks equally and use track-level fit uncertainty (`found.std / max_z`) so close urban views are not drowned out by motorway tracks.
4. At inference the 89 parameters need just the predicted box and kind. The correction is limited to a factor of 0.70–1.42. Skip direction boards, boxes touching the image edge, boxes smaller than 12 × 14 px and scores below 80%. Apply the wall and shared support constraints afterwards. A sign and its supplementary plate move together.

The feature set, loss and balancing were selected on 5-fold leave-one-drive-out (LODO) cross-validation over 557 development pairs across drives 1–5 (outside reserved stretches, lowering equal-drive average median from 5.01 to 3.91 m and equal-drive average 90th percentile from 12.84 to 12.05 m, improving drive 3 from 3.38 to 2.62 m and cutting drive 5 p90 from 10.92 to 4.49 m vs the previous recipe). Training the published model on all eligible training views used **1,453 observations of 501 tracks**. The fit takes 200 full-batch AdamW steps on the CPU. The browser embeds the 772-byte model. Neither the model nor the exported scene needs a track or a location to run.

## How repeatable are the estimates?

Choose the first and last usable view of each labelled sign on reserved road stretches, before looking at detections. Require a box at least 16 × 22 px clear of the frame edge, poses 3–60 m apart and a usable label. Skip ambiguous labels, direction boards and city entrance signs. This gives 87 pairs in 99 distinct frames. Use the highest-overlap detection at each endpoint with score ≥90% and box IoU ≥0.30. **60 pairs matched at both ends.** The other 27 count against coverage. Neither estimator gets to choose easier endpoints.

Use the change in position and heading from `track::Pose` to express both sign centres in the first camera's ground frame. Report their horizontal separation in metres. A smaller gap means better repeatability. Two estimates can agree and both be wrong. Pose error and box jitter also affect this metric.

| Held-out drive | Matched / eligible | Median, usual size | Median, learned | Median, learned with mask | Improved with mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 26 / 38 | 6.23 | 5.33 | 5.33 | 16 |
| 2 | 8 / 12 | 4.60 | 4.96 | 4.96 | 5 |
| 3 | 5 / 7 | 6.95 | 7.57 | 7.57 | 2 |
| 4 | 12 / 15 | 6.46 | 4.35 | 4.35 | 11 |
| 5 | 9 / 15 | 7.63 | 9.80 | 9.80 | 4 |
| **Pooled** | **60 / 87** | **6.33** | **5.61** | **5.61** | **38** |

The usual-size medians were the same with or without mask constraints. The unconstrained comparison isolates sign size. With `--mask`, the evaluation uses the same predicted walls, supplementary plates and shared supports as the 3D viewer.

| Pooled gap in metres | Median | Mean | 90th percentile |
| --- | ---: | ---: | ---: |
| Usual size | 6.33 | 8.21 | 16.43 |
| Previous learned | 5.93 | 8.24 | 19.35 |
| **Learned** | **5.61** | **7.23** | **13.92** |
| Usual size with mask | 6.33 | 8.21 | 16.43 |
| Previous learned with mask | 6.17 | 8.27 | 19.35 |
| **Learned with mask** | **5.61** | **7.24** | **13.92** |

Pooled median, mean and 90th percentile all beat usual sizes (and the previous model's 19.35 m 90th percentile fell by 5.43 m to 13.92 m), and mean error improved on four of five drives (drive 3 mean 9.97 → 7.91 m; drive 4 p90 16.43 → 8.19 m; drive 5 mean 9.61 → 9.24 m, p90 23.72 → 16.95 m). Because per-drive medians on drives 2, 3 and 5 still slightly trail usual sizes on their small samples (5–9 pairs), **usual sizes remain the default** and learned sign depth stays opt-in. The JSON flag `learned_depth` records which method was selected. The reported `depth_error` propagates the existing uncertainty through the adjustment. It is a sensitivity estimate, with no calibrated coverage guarantee.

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
