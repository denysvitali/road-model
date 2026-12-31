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

The first evaluation pools pixels from three [reserved frames](../data/drive2/segments/test). Two are on the same village stretch and one is on a separate motorway stretch. The second evaluation measures fit on the nine public training pictures, including the roundabout. All are daytime views from one drive. The small test set cannot establish performance on other drives, cameras or at night.

**Pixel accuracy** gives the same weight to every pixel, so road and sky dominate. **Intersection over union (IoU)** for a class divides correct pixels by the number labelled or predicted as that class. Mean IoU weights each class equally and skips a class only when absent from both prediction and annotation. A false positive for a class missing from all test labels scores zero for that class.

### First model

| Images | Pixel accuracy | Mean IoU |
| --- | ---: | ---: |
| 9 public training frames | 95.88% | 76.89% |
| 3 held-out frames | 82.74% | 25.50% |

The model overfits. It agrees with 94.34% of pixels on the training roundabout. Even there, it joins the three signs and breaks up some thin poles. On the [crossing](https://denysvitali.github.io/road-model/#514326/mask) it scores 72.31% and misses much of the zebra paint. Accuracy reaches 83.41% on the [village road](https://denysvitali.github.io/road-model/#541325/mask) and 92.50% on the [motorway](https://denysvitali.github.io/road-model/#2218736/mask).

| Class | Training IoU | Held-out IoU |
| --- | ---: | ---: |
| Road | 95.4% | 83.3% |
| Sky | 97.2% | 97.4% |
| Trees | 85.7% | 40.9% |
| Verge | 82.1% | 34.5% |
| Building | 75.3% | 24.3% |
| Fence | 76.6% | 13.6% |
| Low wall | 89.2% | 0%* |
| Sidewalk | 74.5% | 3.6% |
| Curb | 65.5% | 7.4% |
| Parking area | 84.2% | 0%* |
| Road paint | 68.8% | 36.6% |
| Poles | 42.3% | 11.3% |
| Fixtures | 66.4% | 7.8% |
| Sign backs | 81.0% | 1.8% |
| Signs | 83.0% | 23.6% |
| Vehicles | 83.4% | 22.2% |
| Bollards | 62.5% | 0.2% |
| Manhole | 76.6% | 0%* |
| Pylon | 45.7% | 0%* |
| Camera car | 94.3% | 85.7% |
| Guardrail | 85.1% | 41.4% |

\* The model predicted this class on the test frames but the annotations contained no examples. These scores measure false positives only.

## Training data

The [masks](../data/drive2/segments) are hand-traced SVGs named by milliseconds. Draw from back to front. Cover every pixel and use opaque palette fills. The last shape at a pixel wins. The rasterizer disables antialiasing to keep the class colours distinct. A smaller viewBox is fine with a 1280 × 960 viewport.

- `train` pairs nine masks with reviewed JPEGs. The roundabout supplied the original 20 classes. A separate guardrail class covers barriers visible on the other roads.
- `extra` contains seven more annotations paired with keyframes only available in the private video. Only the pixel labels are in Git.
- `test` pairs three masks with reviewed JPEGs. Keep these out of training. The loader checks a 15-second margin around test timestamps and the reserved stretches in `labels.json`.

Shadows on the road count as road. White and yellow road markings share one class. The curb is distinct from the sidewalk, a wall and a metal guardrail. Foliage, the pylon and fences follow approximate silhouettes. Distant objects, obscured surfaces and very narrow poles have uncertain boundaries. There is no pedestrian class.

## Train on a CPU

```sh
mise exec -- cargo run --release -- train-encoder data/base.model --minutes 14
mise exec -- cargo run --release -- train-encoder data/urban.model --from data/base.model --minutes 5 --learning-rate 0.001 --include-video
mise exec -- cargo run --release -- train-segment data/urban.model data/segment-new.model --minutes 3 --include-video
```

Use new filenames. With only the public pictures, omit both `--include-video` flags. The flags require `data/drive2/video.mp4` and decode only the seven requested keyframes. The training schedule uses elapsed time, so step counts vary by machine. The published run used the 2,783-step checkpoint at 848 seconds of an 18-minute schedule, then 1,373 steps of fine-tuning and 31,099 steps for the pixel classifier.

1. The encoder learns from 96 × 80 crops on a grid with two source pixels per axis per cell. Training varies scale, brightness, tint and orientation. Both sampling and the cross-entropy loss favour sparse labels. Each cell gets supervision from all four pixels.
2. Freeze the encoder and cache five resolutions of features for whole frames. Sample pixels across classes, oversampling rare categories. A small neural network combines the features with local contrast, colour and camera position. The final file bundles both stages. The cache holds up to 32 views including augmented copies to stay within the memory budget.
3. At inference, process strips of the feature maps and interpolate class scores to the original size before choosing the highest score. A 7 × 7 vote removes speckles, with less weight given to neighbours of a different colour.
