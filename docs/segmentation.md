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

Run from the repository root. The first evaluation scores the public crossing, village road and motorway. The second measures fit on the nine public training images. To check the other two drives, place the corresponding videos in `data/driveN/video.mp4` and run these commands.

```sh
mise exec -- cargo run --release -- evaluate-segment data/segment.model --drive data/drive1 --include-video
mise exec -- cargo run --release -- evaluate-segment data/segment.model --drive data/drive3 --include-video
```

## Results

The [first model](https://github.com/denysvitali/road-model/tree/23f3ef2) learned from 16 frames of drive 2. The new model combines local features with DINOv2 and trained on 40 frames from drives 2 and 4. Both were scored on the same ten held-out images. Pixel accuracy improved on all ten. Two of the three drive 2 images come from the same village stretch. These small samples give limited evidence about other routes, lighting or cameras.

| Held-out set | Pixel accuracy, first → current | Mean IoU, first → current | Classes scored | IoU with fixed divisor of 21 |
| --- | ---: | ---: | ---: | ---: |
| Drive 2 · 3 public frames | 82.74% → 87.17% | 25.50% → **42.07%** | 21 → 19 | 25.5% → 38.1% |
| Drive 1 · 3 frames | 75.30% → 80.09% | 23.18% → **39.79%** | 21 → 19 | 23.2% → 36.0% |
| Drive 3 · 4 city frames | 58.59% → 89.77% | 16.69% → **41.26%** | 19 → 18 | 15.1% → 35.4% |

**Pixel accuracy** counts every pixel equally, so road and sky dominate. **Intersection over union (IoU)** divides correctly predicted pixels of a class by all pixels labelled or predicted as that class, pooled across each set. Mean IoU averages the class scores. The evaluator skips a class only when absent from both the predictions and the annotations. The last column gives a second comparison with the same denominator for both models, treating skipped classes as zero.

Try **Photo / predicted** on the [crossing](https://denysvitali.github.io/road-model/#514326/mask) (72.31% → 80.55% pixel accuracy), [village road](https://denysvitali.github.io/road-model/#541325/mask) (83.41% → 86.82%) or [motorway](https://denysvitali.github.io/road-model/#2218736/mask) (92.50% → 94.14%). The model still misses some crossing stripes and thin poles. Fixture IoU fell on drives 2 and 3.

**Training fit** on the nine public images went from 95.88% to 95.79% accuracy and from 76.89% to 75.23% mean IoU. On the roundabout alone, pixel accuracy went from 94.34% to 94.46%. The model still joins three signs and leaves gaps in the poles. Use **Manual / predicted** there to see the difference.

### Held-out IoU by class

Each cell shows the first model followed by the current one. FP means the model predicted a class absent from the labels, scoring zero. A dash means both were empty.

| Class | Drive 2 | Drive 1 | Drive 3 |
| --- | ---: | ---: | ---: |
| Road | 83.3% → 84.3% | 81.7% → 87.2% | 72.1% → 85.9% |
| Sky | 97.4% → 97.4% | 85.6% → 86.8% | 68.4% → 92.8% |
| Trees | 40.9% → 51.6% | 40.0% → 57.1% | 8.6% → 73.8% |
| Verge | 34.5% → 39.0% | 23.7% → 21.1% | 0.0% → 0.0% |
| Building | 24.3% → 65.1% | 56.9% → 53.4% | 36.8% → 88.9% |
| Fence | 13.6% → 22.7% | 16.0% → 26.5% | FP → FP |
| Low wall | FP → FP | 0.2% → 14.8% | 0.0% → 33.0% |
| Sidewalk | 3.6% → 20.7% | 15.3% → 24.7% | 3.0% → 43.9% |
| Curb | 7.4% → 25.3% | 5.0% → 8.4% | 2.6% → 35.1% |
| Parking area | FP → FP | 0.3% → 2.6% | 0.0% → 1.9% |
| Road paint | 36.6% → 43.4% | 7.9% → 19.7% | 13.2% → 50.3% |
| Poles | 11.3% → 12.7% | 2.2% → 8.6% | 1.7% → 5.4% |
| Fixtures | 7.8% → 6.7% | 2.2% → 8.2% | 1.0% → 0.9% |
| Sign backs | 1.8% → 29.5% | 0.0% → 64.7% | 0.0% → 0.9% |
| Signs | 23.6% → 57.3% | 4.2% → 60.4% | 2.5% → 31.1% |
| Vehicles | 22.2% → 57.9% | 19.4% → 52.8% | 23.7% → 80.8% |
| Bollards | 0.2% → 37.7% | 3.9% → 19.5% | 1.1% → 22.1% |
| Manhole | FP → — | FP → — | — → — |
| Pylon | FP → — | FP → — | — → — |
| Camera car | 85.7% → 87.2% | 84.8% → 87.7% | 82.4% → 95.9% |
| Guardrail | 41.4% → 61.1% | 37.6% → 51.5% | FP → — |

## Labels and split

Each mask is a manually annotated SVG named by milliseconds. The new masks use a half-size drawing grid, with approximate outlines and repeated shapes for cars and posts. Draw from back to front, cover every pixel, and use opaque palette fills. The last shape at a pixel wins. The rasterizer disables antialiasing to keep the class colours distinct. A smaller viewBox is fine with a 1280 × 960 viewport.

- Training uses [nine public JPEGs and masks](../data/drive2/segments/train) plus the annotations for 18 private frames of [drive 2](../data/drive2/segments/extra) and 13 of [drive 4](../data/drive4/segments/extra). Only pixel labels and times are in Git for the private frames.
- The original test set contains [three public frames](../data/drive2/segments/test). The extra tests use [three frames of drive 1](../data/drive1/segments/test) and [four of drive 3](../data/drive3/segments/test). Neither drive supplied training data for segmentation. The loader checks a 15-second margin around each drive’s test timestamps and the reserved stretches in its `labels.json`.
- Three separate development views from drives 2 and 4 helped compare checkpoints. They are excluded from training and all reported test results.

Shadows on the road count as road. White and yellow markings share one class. Curbs, sidewalks, walls and guardrails have separate labels. Boundaries of foliage, fences, distant objects and very narrow poles are approximate. There is no pedestrian class.

## How it works

1. A convolutional encoder learns from 96 × 80 crops on a grid of 2 × 2 source pixels per cell. Training varies scale, brightness, tint and orientation. Sampling and cross-entropy weights favour sparse labels. Each cell gets supervision from all four pixels.
2. A frozen [DINOv2 ViT-S/14 with registers](https://huggingface.co/facebook/dinov2-with-registers-small) sees the entire view at 560 × 420. The [Rust implementation](../src/segment/dino.rs) resizes the position grid by bilinear interpolation and drops the class token and four registers after the final transformer block. This leaves 40 × 30 patch descriptors with 384 values each.
3. Freeze both encoders. Cache the patch descriptors and five resolutions of convolutional features. The classifier combines these with colour, camera position and local contrast, including edge measurements across several rows for posts. For 15% of sampled pixels, the classifier learns from local features alone. This helps it resolve details within a single patch. The cache holds at most 40 views, adding horizontal flips when there is room.
4. At inference, apply the linear projection to each patch before interpolating to the fine grid. This saves a factor of 256 on that projection. Combine with the local features in strips, interpolate class scores to the original size, and choose the highest score. A small class correction compensates for oversampling. A colour-weighted vote aligns boundaries with the source pixels. Within sky regions a vertical line can extend a nearby predicted pole or lamp, with a final 7 × 7 vote to remove speckles.

## Train on a CPU

From the repository root with the nine public training pictures, start a new classifier on top of the published encoder.

```sh
mise exec -- cargo run --release -- train-segment data/segment.model data/public-new.model --minutes 3
```

For a full run with both private videos in `data/driveN/video.mp4`, fine-tune the local encoder first. Both commands accept a standalone encoder or a complete road segmentation checkpoint. Use new output filenames.

```sh
mise exec -- cargo run --release -- train-encoder data/local-new.model --from data/segment.model \
    --drive data/drive2 --drive data/drive4 --include-video --minutes 7 --learning-rate 0.001
mise exec -- cargo run --release -- train-segment data/local-new.model data/segment-new.model \
    --drive data/drive2 --drive data/drive4 --include-video --minutes 4
```

The published run started with the first model’s local encoder. It used the 1,084-step checkpoint of a drive 2 run, then 2,879 updates on drives 2 and 4 and 16,058 updates for the classifier. Step counts vary with CPU speed. The classifier run peaked at 2.1 GiB of resident memory.

## Pretrained weights

The repository includes the packed weights so the CLI runs offline. The browser downloads them from the same Pages site on first use of **Mask**. No frame goes to a model service.

The [original weights](https://huggingface.co/facebook/dinov2-with-registers-small/tree/0d9846e56b43a21fa46d7f3f5070f0506a5795a9) are from Meta’s [DINOv2](https://github.com/facebookresearch/dinov2), released under the [Apache License 2.0](DINOv2-LICENSE). The distributed copy changes the linear weights to signed 8-bit values with a floating-point scale per output unit and removes the unused mask token. It retains floating-point patch embeddings, positions, normalization and biases. The loader expands weights to f32 for Burn Flex on the CPU.

To reproduce the packed file from the pinned checkpoint, run the following from the repository root.

```sh
curl -fL https://huggingface.co/facebook/dinov2-with-registers-small/resolve/0d9846e56b43a21fa46d7f3f5070f0506a5795a9/model.safetensors -o data/original.safetensors
echo '78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7  data/original.safetensors' | sha256sum -c -
mise exec -- cargo run --release --example pack_dino -- data/original.safetensors data/repacked.safetensors
cmp data/dino.safetensors data/repacked.safetensors
```
