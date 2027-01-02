# Semantic segmentation

[Try the roundabout](https://denysvitali.github.io/road-model/#155437/mask) · [Review the annotation](https://denysvitali.github.io/road-model/roundabout.html)

The Rust model assigns one of 21 classes to each pixel in a 1280 × 960 front-camera JPEG. It uses the image and pixel coordinates. The frame name, time, GPS, and manual mask are never inputs. The Pages worker runs the same model on the CPU. The manual comparison loads the SVG separately for display.

The output is a colour PNG. Colours are the exact RGB values in [the palette](../src/segment.rs), also used by the SVG annotations. The image retains its original dimensions. A class is a visible surface or object category. A group of adjacent signs can form one region. For sign identities and bounding boxes use the existing sign detector.

## Evaluate

```sh
mise exec -- cargo run --release -- segment data/drive2/pictures/155437.jpg data/mask.png
mise exec -- cargo run --release -- evaluate-segment data/segment.model
mise exec -- cargo run --release -- evaluate-segment data/segment.model --train
```

Run from the repository root. The first evaluation scores the public crossing, village road and motorway. The second measures fit on the nine public training images. Drives 1, 3 and 7 have public annotations as well. To score those, place the corresponding videos in `data/driveN/video.mp4` and run the commands below.

```sh
mise exec -- cargo run --release -- evaluate-segment data/segment.model --drive data/drive1 --include-video
mise exec -- cargo run --release -- evaluate-segment data/segment.model --drive data/drive3 --include-video
mise exec -- cargo run --release -- evaluate-segment data/segment.model --drive data/drive7 --include-video
```

## Results

The [previous model](https://github.com/denysvitali/road-model/tree/f61dd52) trained on 40 frames. The current model trained on 51, adding 11 wet-road views from drive 6. Both ran on the same 15 held-out frames, including a new test set from drive 7. Mean IoU averaged equally over the four drives rose from **42.2% to 44.8%**. Treating absent classes as zero, it rose from 38.2% to 40.0%. Pixel accuracy across all frames rose from 86.6% to 87.4%, improving on nine of the 15.

| Held-out set | Pixel accuracy | Mean IoU | Classes scored | IoU with fixed divisor of 21 |
| --- | ---: | ---: | ---: | ---: |
| Drive 2 · 3 public frames | 87.17% → 87.20% | 42.07% → 42.09% | 19 → 19 | 38.1% → 38.1% |
| Drive 1 · 3 frames | 80.09% → 80.91% | 39.79% → 39.17% | 19 → 19 | 36.0% → 35.4% |
| Drive 3 · 4 city frames | 89.77% → 90.14% | 41.26% → 43.06% | 18 → 18 | 35.4% → 36.9% |
| Drive 7 · 5 wet-road frames | 87.62% → 89.10% | 45.50% → 54.75% | 20 → 19 | 43.3% → 49.5% |

**Pixel accuracy** counts every pixel equally, so road and sky dominate. **Intersection over union (IoU)** divides correctly predicted pixels of a class by all pixels labelled or predicted as that class, pooled within each drive. Mean IoU averages the class scores. The evaluator skips a class only when absent from both predictions and annotations. The last column uses the same denominator for both models, treating skipped classes as zero.

The largest gain came on drive 7, where pixel accuracy improved on all five images. Drive 1 lost 0.62 percentage points of mean IoU. On drive 2, pole IoU improved by 18.6 points, but signs and bollards lost 5.3 and 5.4 points. Thin objects remain difficult in city scenes. These sets are small and two public examples come from the same village stretch.

Try **Photo / predicted** on the [crossing](https://denysvitali.github.io/road-model/#514326/mask) (80.55% → 80.22% pixel accuracy), [village road](https://denysvitali.github.io/road-model/#541325/mask) (86.82% → 87.36%) or [motorway](https://denysvitali.github.io/road-model/#2218736/mask) (94.14% → 94.02%).

**Training fit** on the nine public images went from 95.79% to 95.86% accuracy and from 75.23% to 74.91% mean IoU. On the [roundabout](https://denysvitali.github.io/road-model/#155437/mask) alone, pixel accuracy went from 94.46% to 94.68% and pole IoU from 38.0% to 42.7%. The prediction now separates the two triangular signs and the plate between them. **Manual / predicted** shows where poles are still incomplete.

### New labels for drives 6 and 7

The private annotations for drives 6 and 7 behind the numbers above are lost, so those rows can't be reproduced. We drew new ones, now public: 11 [training views](../data/drive6/segments/extra) and three [development views](../data/drive6/segments/test) of drive 6, and five [test views](../data/drive7/segments/test) of drive 7. The test views are spaced evenly along the drive, at least 150 m from any training view and from drive 6, and were chosen before looking at predictions. Six more public training views of drives 2 and 4 show parking, sidewalks and parked cars.

A model trained on these 57 frames, with a fine-tuned encoder, was the better of two on the development views. We scored it once on the test sets and **did not publish it**, because mean IoU fell and signs and bollards got worse:

| Held-out set | Pixel accuracy | Mean IoU | Sidewalk, reprojected | Parking, reprojected |
| --- | ---: | ---: | ---: | ---: |
| Drive 2 | 87.20% → 88.44% | 42.09% → 41.58% | 15.4% → 25.8% | 0.0% → 0.0% |
| Drive 1 | 80.91% → 82.98% | 39.17% → 37.83% | 16.4% → 31.9% | 0.0% → 5.8% |
| Drive 3 | 90.14% → 90.00% | 43.06% → 42.92% | 42.0% → 51.0% | 0.4% → 26.2% |
| Drive 7, new views | 86.25% → 86.80% | 45.19% → 43.07% | 42.3% → 35.5% | 0.0% → 0.0% |
| **Mean** | **86.12% → 87.05%** | **42.38% → 41.35%** | | |

Compare later models with the first number of each pair.

#### Why the 57-view run regressed on signs and bollards

Because the three development views in `data/drive6/segments/test` contain no bollards and no parking, we ran a controlled ablation on an 11-view internal development split across drives 2, 4 and 6 (4+4+3 views, keeping all four test sets untouched):

- **Fine-tuning the local encoder hurt every development drive:** keeping the published frozen encoder on 49 views scored **49.75%** average mean IoU across the three development drives (`+2.16` points over the 43-view split without the six new views, improving sidewalks, parking, poles and drive 4 bollards). Fine-tuning the encoder on the same 49 views dropped average mean IoU to **48.28%** (`-1.47` points), hurting drive 2 bollards (`-3.7`), drive 6 signs (`-7.6`), drive 6 sidewalks (`-12.1`) and drive 2 parking (`-7.6`).
- **Four training mask errors** were found by inspecting the new and recreated training views: `data/drive6/segments/extra/156974.svg` labelled a concrete highway overpass as `Building` instead of `Low wall`, `data/drive6/segments/extra/626863.svg` labelled an overhead street banner as `Signs` instead of `Fixtures`, and `data/drive4/segments/extra/{751714,1095194}.svg` missed visible triangular road signs. Fixing those four masks raised drive 4 internal development mean IoU from `48.70%` to `51.05%` (`Signs` from `48.2%` to `51.7%`).
- **Continuing the head from `data/segment.model`** (`train-segment --continue-head --learning-rate 0.0003` for 60 s / 3,830 steps on all 57 views with the frozen encoder) raised `drive6` development accuracy from `89.22%` to `90.40%` and mean IoU from `51.44%` to `53.83%` (19 classes, zero bollard false positives).

Scored once on the four held-out test sets, that frozen-encoder `--continue-head` model improved fixed-divisor (`/21`) mean IoU on every drive (`37.83%` → `38.93%` mean: drive 2 `38.1%` → `39.5%`, drive 1 `35.4%` → `36.2%`, drive 3 `36.9%` → `38.4%`, drive 7 `40.9%` → `41.6%`), lifted `Signs` (`50.0%` → `53.6%` mean, drive 2 `52.0%` → `67.6%`), and lifted drive 3 sidewalks (`41.7%` → `50.8%`) and parking (`0.4%` → `22.9%`). However, sparse false positives on absent classes (`Pylon`, `Manhole`, `Guardrail`) and slight drops in bollards and `drive1` pixel accuracy (`80.91%` → `77.91%`) reduced variable-divisor mean IoU from `42.38%` to `40.89%`, so `data/segment.model` remains the published model.

### Held-out IoU by class

Each cell shows the previous model followed by the current one. FP means the model predicted a class absent from the labels, scoring zero. A dash means both were empty.

| Class | Drive 2 | Drive 1 | Drive 3 | Drive 7 |
| --- | ---: | ---: | ---: | ---: |
| Road | 84.3% → 84.7% | 87.2% → 87.0% | 85.9% → 86.1% | 89.1% → 90.6% |
| Sky | 97.4% → 97.5% | 86.8% → 87.7% | 92.8% → 93.5% | 91.7% → 92.1% |
| Trees | 51.6% → 50.0% | 57.1% → 55.7% | 73.8% → 74.9% | 75.9% → 77.7% |
| Verge | 39.0% → 44.9% | 21.1% → 23.7% | 0.0% → 0.0% | 42.9% → 50.4% |
| Building | 65.1% → 62.4% | 53.4% → 62.1% | 88.9% → 88.9% | 72.2% → 78.2% |
| Fence | 22.7% → 18.6% | 26.5% → 25.2% | FP → FP | 5.9% → 0.5% |
| Low wall | FP → FP | 14.8% → 18.5% | 33.0% → 37.7% | 74.7% → 75.5% |
| Sidewalk | 20.7% → 16.3% | 24.7% → 15.7% | 43.9% → 41.7% | 40.2% → 43.9% |
| Curb | 25.3% → 24.2% | 8.4% → 12.2% | 35.1% → 29.0% | 23.8% → 25.4% |
| Parking area | FP → FP | 2.6% → 0.0% | 1.9% → 0.4% | FP → — |
| Road paint | 43.4% → 44.6% | 19.7% → 12.5% | 50.3% → 53.8% | 41.2% → 50.5% |
| Poles | 12.7% → 31.3% | 8.6% → 14.2% | 5.4% → 3.2% | 29.7% → 39.5% |
| Fixtures | 6.7% → 6.2% | 8.2% → 0.6% | 0.9% → 14.9% | 13.2% → 17.9% |
| Sign backs | 29.5% → 28.8% | 64.7% → 45.8% | 0.9% → 0.0% | 36.1% → 74.3% |
| Signs | 57.3% → 52.0% | 60.4% → 37.1% | 31.1% → 38.9% | 45.2% → 47.4% |
| Vehicles | 57.9% → 57.0% | 52.8% → 66.9% | 80.8% → 82.3% | 81.5% → 83.9% |
| Bollards | 37.7% → 32.3% | 19.5% → 37.4% | 22.1% → 33.6% | 28.8% → 44.6% |
| Manhole | — → — | — → — | — → — | 14.0% → 18.9% |
| Pylon | — → — | — → — | — → — | — → — |
| Camera car | 87.2% → 86.5% | 87.7% → 89.4% | 95.9% → 96.2% | 88.9% → 91.0% |
| Guardrail | 61.1% → 62.5% | 51.5% → 52.3% | — → — | 14.9% → 37.9% |

## Labels and split

Each mask is a manually annotated SVG named by milliseconds. The new masks use a half-size drawing grid, with approximate outlines and repeated shapes for cars and posts. Draw from back to front, cover every pixel, and use opaque palette fills. The last shape at a pixel wins. The rasterizer disables antialiasing to keep the class colours distinct. A smaller viewBox is fine with a 1280 × 960 viewport.

- Training uses [nine public JPEGs and masks](../data/drive2/segments/train) plus the annotations for 19 private frames of [drive 2](../data/drive2/segments/extra), 18 of [drive 4](../data/drive4/segments/extra) and 11 of drive 6. The published model used 18, 13 and 11, the last from the lost set. The footage stays private.
- The original test set contains [three public frames](../data/drive2/segments/test). The extra tests use [three frames of drive 1](../data/drive1/segments/test), [four of drive 3](../data/drive3/segments/test) and five of drive 7. None of these three drives supplied training data for segmentation. The loader checks a 15-second margin around each drive’s test timestamps and the reserved stretches in its `labels.json`.
- Three separate development views in the `test` folder of drive 6 help compare checkpoints. Don't report them as test results. The published model used four others, now lost. They are excluded from training and all reported test results.

Shadows on the road count as road. White and yellow markings share one class. Curbs, sidewalks, walls and guardrails have separate labels. Boundaries of foliage, fences, distant objects and very narrow poles are approximate. There is no pedestrian class.

## How it works

1. A convolutional encoder learns from 96 × 80 crops on a grid of 2 × 2 source pixels per cell. Training varies scale, brightness, tint and orientation. Sampling and cross-entropy weights favour sparse labels. Each cell gets supervision from all four pixels.
2. A frozen [DINOv2 ViT-S/14 with registers](https://huggingface.co/facebook/dinov2-with-registers-small) sees the entire view at 560 × 420. The [Rust implementation](../src/segment/dino.rs) resizes the position grid by bilinear interpolation and takes patch features from transformer blocks 8 and 12. It discards the class token and four registers, normalises each set and concatenates them into 40 × 30 descriptors of 768 values each.
3. Freeze both encoders. Cache the patch descriptors and five resolutions of convolutional features. The classifier combines these with colour, camera position and local contrast, including bright and dark contrast on both sides of a post across 11 rows spanning 128 source pixels. For 15% of sampled pixels, the classifier learns from local features alone. This helps it resolve details within a single patch. During training, the cache stores local features in bfloat16, with f32 arithmetic. It holds at most 72 views, adding horizontal flips when there is room.
4. At inference, apply the linear projection to each patch before interpolating to the fine grid. This saves a factor of 256 on that projection. Combine with the local features in strips. Check the pole score along five near-vertical directions. Interpolate class scores to the original size and choose the highest score. A small class correction compensates for oversampling. A colour-weighted vote aligns boundaries with the source pixels. Within sky regions a vertical line can extend a nearby predicted pole or lamp, with a 7 × 7 vote to remove speckles.
5. [Post-processing](../src/segment/thin.rs) bridges gaps up to 130 px between aligned pole fragments across background classes. It separates stacked signs at dark horizontal gaps that span most of the predicted face. These are image-based rules and can miss low-contrast boundaries.

## Train on a CPU

From the repository root with the nine public training pictures, start a new classifier on top of the published encoder.

```sh
mise exec -- cargo run --release -- train-segment data/segment.model data/public-new.model --minutes 3
```

For a full run with the three training videos and their annotations, fine-tune the local encoder first. Both commands accept a standalone encoder or a complete road segmentation checkpoint. Use new output filenames.

```sh
mise exec -- cargo run --release -- train-encoder data/local-new.model --from data/segment.model \
    --drive data/drive2 --drive data/drive4 --drive data/drive6 --include-video --minutes 5 --learning-rate 0.0006
mise exec -- cargo run --release -- train-segment data/local-new.model data/segment-new.model \
    --drive data/drive2 --drive data/drive4 --drive data/drive6 --include-video --minutes 5
```

The published run started with the encoder from [f61dd52](https://github.com/denysvitali/road-model/tree/f61dd52) and fine-tuned it for 1,493 steps. The classifier run ended early at 220 seconds of a 300-second schedule. The saved 9,375-step checkpoint scored 56.70% mean IoU on the four development frames, compared with 56.11% at 6,691 steps and 50.67% for the previous model. The classifier peaked at 1.72 GiB resident memory. Timed training varies with CPU speed. To evaluate a previous checkpoint, use its matching code revision because the classifier input dimensions changed.

## Reconstruct a scene

[Compare the roundabout](https://denysvitali.github.io/road-model/#155437/compare/mask) or add `--mask` to the CLI. Both use the predicted labels for geometry. A manual overlay only changes what the viewer displays.

```sh
mise exec -- cargo run --release -- scene data/drive2/pictures/155437.jpg data/scene.json --mask
```

- [Roadside reconstruction](../src/roadside/mask.rs) takes four-connected regions for poles, bollards and vehicles. It measures width across the middle, projects the bottom onto the road and rejects clipped or implausibly sized regions. Red bands with supporting bollard pixels help separate touching posts.
- It samples the visible lower edge of each wall, curb and guardrail every four columns. Gaps and depth jumps split the trace. Short sections share endpoints to follow bends. The viewer counts sections, so a single curved wall can contribute several.
- [Ground surfaces](../src/scene/surfaces.rs) turn the visible road, sidewalk, verge and parking areas into polygons. Road includes paint and manhole covers. Each 4 × 4 px cell takes the most common material from row 520 down. An upright can leave a long gap when projected onto the road. Fill only across pole or bollard cells with the same material on either side, up to 56 px and 0.75 m wide. Large occlusions stay open.
- The contours follow exposed cell edges. Diagonal patches stay separate. We discard loops shorter than ten edges and simplify the rest with a 3 px tolerance. Each vertex in `surfaces` stores `[right, ahead, depth_error]` in metres, rounded to the nearest centimetre. Close each ring, then fill all rings of one material with the even-odd rule to preserve holes.
- [Scene extraction](../src/scene.rs) also runs the existing sign and paint models. A high-confidence sign can carry an extra blank `plate` when a separate wide region is visible directly underneath. It shares the parent sign’s depth and uncertainty. Its text is unknown.
- Closely aligned, high-confidence signs with compatible depth estimates and mask support share a post. Their JSON `stack` field gives the index of the uppermost sign in the unfiltered `signs` array. The group uses the nearest member’s depth to keep all faces in front of any occluding wall. Each face keeps its projected size and the depth adjustment contributes to its uncertainty. [Learned sign depth](depth.md) keeps the same groups.
- The roundabout reconstruction includes two vehicles, eight bollards, two poles, nine wall sections and five curb sections. The parked cars at the right edge are missing. The renderer assumes a vehicle length of 2.2 times visible width and aligns each vehicle with the camera.

These are single-view estimates on flat ground. A 12 px change in a contact point can move a distant object several metres. In one check on a training stretch, two estimates for the same signpost were 4.2 m apart after correcting for camera motion with `track::Pose`. This is one consistency check. It does not measure absolute position accuracy. The JSON includes `depth_error` to make this sensitivity visible.

### Do the surfaces line up with the photo?

`evaluate-segment` projects the exported ground polygons back into the original camera view and rasterizes them without antialiasing. Each cell below gives **IoU against hand-drawn labels** followed by IoU against the model's own mask, over rows 520–959. The first measures agreement with visible ground. The second isolates how much detail survives conversion to polygons. Both use the same four material groups. Neither checks the geometry from a new camera position.

| Held-out set | Road | Sidewalk | Verge | Parking |
| --- | ---: | ---: | ---: | ---: |
| Drive 2 · 3 public frames | **89.76%** / 99.08% | **15.39%** / 83.72% | **47.52%** / 93.52% | **0.00%** / 84.60% |
| Drive 1 · 3 frames | **93.07%** / 99.38% | **16.40%** / 87.35% | **28.30%** / 84.83% | **0.01%** / 76.00% |
| Drive 3 · 4 city frames | **90.93%** / 99.02% | **41.96%** / 92.25% | **0.00%** / 68.85% | **0.41%** / 69.47% |
| Drive 7 · 5 wet-road frames | **92.98%** / 99.09% | **44.98%** / 92.84% | **52.93%** / 94.52% | — |

Road polygons follow the labelled road most closely. Sidewalks and verges vary by drive. Parking is unreliable even where the polygons reproduce the predicted mask well. Drive 7 had no labelled or predicted parking in the evaluated area.

## Pretrained weights

The repository includes the packed weights so the CLI runs offline. The browser downloads them from the same Pages site on first use of **Mask** or **Use mask geometry**. No frame goes to a model service.

The [original weights](https://huggingface.co/facebook/dinov2-with-registers-small/tree/0d9846e56b43a21fa46d7f3f5070f0506a5795a9) are from Meta’s [DINOv2](https://github.com/facebookresearch/dinov2), released under the [Apache License 2.0](DINOv2-LICENSE). The distributed copy changes the linear weights to signed 8-bit values with a floating-point scale per output unit and removes the unused mask token. It retains floating-point patch embeddings, positions, normalization and biases. The loader expands weights to f32 for Burn Flex on the CPU.

To reproduce the packed file from the pinned checkpoint, run the following from the repository root.

```sh
curl -fL https://huggingface.co/facebook/dinov2-with-registers-small/resolve/0d9846e56b43a21fa46d7f3f5070f0506a5795a9/model.safetensors -o data/original.safetensors
echo '78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7  data/original.safetensors' | sha256sum -c -
mise exec -- cargo run --release --example pack_dino -- data/original.safetensors data/repacked.safetensors
cmp data/dino.safetensors data/repacked.safetensors
```
