# Progress

## 2 January 2027 — Require a near divider in `--beyond-dashes`

In [lane_count.rs](src/lane_count.rs), required at least one divider within 2.7 m of the car before `beyond_dashes()` pairs distant stripes up to 6.5 m away (matching `lane_count/dashes.rs`). This removed 37 false 5-lane overcounts on a two-lane motorway stretch of drive 1, lifting `--beyond-dashes` from 9,063 to **9,100 (83.4%, +37)** exact and **10,566 (96.9%, +37)** within one (drive 1 two-lane motorway `77% → 89%` exact, `89% → 100%` within one; errors `1,845 → 1,808`) with zero regressions on reserved stretches (`234/370`), drive 8 (`113/225`), or drive 9 (`187/229`).

## 2 January 2027 — Synthetic speed-bump teeth & slowing bars in `roadwork.rs`, and paint hard-negative experiment

Added synthetic speed-bump teeth (short blocks and forward-pointing triangles) and double/triple transverse slowing bars labelled `Paint::Other` to [roadwork.rs](src/roadwork.rs). Also tested 15-minute fine-tuning from `data/paint.model` with upweighted bright/faint pixels inside reviewed `nothing` polygons (`2.5×`, peak memory 2.04 GiB): on the 41 test views it lifted `drive4` precision (`75.2 → 78.5%`) and recall (`95.0 → 96.1%`), `line` F1 (`88.87 → 89.46%`), `zebra` F1 (`70.53 → 73.37%`), `stop` F1 (`18.37 → 25.94%`), and `other` F1 (`29.45 → 40.87%`), and lifted held-out lane counts on reserved stretches (`261 → 268/370`), drive 8 (`113 → 145/225`), and drive 9 (`187 → 190/229`). Because upweighting `nothing` polygons hurt night recall on drive 5 (`89.3 → 81.7%`, lanes `210 → 174`) and glare lanes on drive 1 (`80.4 → 78.4%` across drives 1–7, `any` F1 `89.35 → 89.16%`), `data/paint.model` stays published and only the synthetic speed-bump teeth and slowing bars are kept.

## 2 January 2027 — Long-lane fallback for broken left motorway edges

In [lane_count.rs](src/lane_count.rs), allowed a 100 m+ motorway lane with `left: solid` and a local motorway dashed divider on its inside to bound the left carriageway edge even when a brief marking glitch (e.g. a metal guardrail splitting the solid white line) breaks the edge marking, provided no dashed divider or yellow roadworks line is present there. Kept the right edge on local `Stripe::Edge` only so right-hand auxiliary and climbing lanes are never clipped.

Across drives 1–7, raw exact matches rose from 7,748 to **7,830 (71.8%, +82)**, smoothed default from 8,732 to **8,766 (80.4%, +34)** (errors `2,176 → 2,142`; drive 4 reached **90.0%** exact: motorway 2 `94% → 95%`, motorway 3 `78% → 79%`), `--image-dashes` from 8,955 to **8,989 (82.4%, +34)**, and `--beyond-dashes` from 9,029 to **9,063 (83.1%, +34)**, with zero regressions on any drive, reserved stretches (`261/370`), drive 8 (`113/225`), or drive 9 (`187/229`).

## 2 January 2027 — Reduce learned sign depth outliers

Investigated why the previous `data/depth.model` blew up held-out 90th-percentile depth gaps (`16.43 → 19.35 m`) and degraded village/city/rural drives using 5-fold leave-one-drive-out (LODO) CV over 557 development pairs across drives 1–5 (outside reserved stretches). Found four root causes: (1) unregularized bias drifted to `+0.10` because motorway tracks made up ~90% of observations and `found.std / z` downweighted close urban views; (2) linear `(up - 1.5)` extrapolated upward on low-mounted signs (bollards, roadworks tripods); (3) aspect ratio inflated oblique views of fixed-shape signs (circles, triangles, octagons, square crossings) and pixel `scale` broke far-vs-near consistency; and (4) symmetric log-space loss under-penalized depth overestimation compared to underestimation in metres.

Updated [depth.rs](src/scene/depth.rs), [training.rs](src/scene/depth/training.rs) and [kinds.rs](src/kinds.rs) (`is_fixed_shape`): dropped pixel scale, hinged `up` above `1.5`, restricted `aspect` to variable-shape signs, clamped scale to `0.70–1.42`, switched to pseudo-Huber loss on signed relative metre error (`exp(pred - y) - 1`) with regularized bias, balanced fast (`>= 22 m/s`) vs slow (`< 22 m/s`) training tracks, and used track-level `found.std / max_z` reliability. On 5-fold LODO dev CV, equal-drive average median fell from `5.01` (prior) / `4.41` (old) to **3.91 m** and equal-drive average p90 from `12.84` / `13.21` to **12.05 m**.

Scored once on the 60 matched held-out pairs (`evaluate-depth`, plain and `--mask`), the retrained [depth.model](data/depth.model) replaced the previous model:

| Held-out pooled gap (60 / 87 pairs) | Median | Mean | 90th percentile | Improved |
| --- | ---: | ---: | ---: | ---: |
| Usual size (prior) | 6.33 m | 8.21 m | 16.43 m | — |
| Previous `data/depth.model` (`--mask`) | 6.17 m | 8.27 m | 19.35 m | 35 / 60 |
| **New `data/depth.model` (`--mask`)** | **5.61 m** | **7.24 m** | **13.92 m** | **38 / 60** |

Mean error beat usual sizes on four of five drives (drive 3: `9.97 → 7.91 m`, drive 4 p90: `16.43 → 8.19 m`, drive 5 p90: `23.72 → 16.95 m`). Learned sign depth stays opt-in.

## 2 January 2027 — Recover motorway glare dropouts via `FAR` fallback

In [lane_count.rs](src/lane_count.rs), allowed motorway frames (`>= 22 m/s`) with fewer than three non-zero `LOCAL` votes to fall back to an agreed `FAR` stretch (`>= 2/3` agreement). Recovered 17 glare-dropout predictions (`miss`: 100 → 83), lifting drives 1–7 smoothed default from 8,726 to **8,732 (80.1%)** and `--image-dashes` from 8,949 to **8,955 (82.1%)** with zero regressions on reserved stretches (261/370), drive 8 (113/225), or drive 9 (187/229). Also tested filtering low-speed (`< 22 m/s`) votes by heading difference (`< 45°`): it gained 10 frames on drives 1–7 and 3 on reserved stretches (264/370), but lost 3 frames on city turns in drive 8 (113 → 110) and was not kept.

## 2 January 2027 — Filter non-signs and distance-plate advance signs in `compare --signs`

Added three checks to [compare.rs](src/compare.rs):
- Plausibility filter on judge `score` (`>= 0.8`), `height_m` (`0.5–6.5 m`), and physical face size (`0.38–1.60 m` wide, `0.40–1.55 m` tall) to reject wheels, lorry stickers, small marker plates, overhead gantries, and tall shop logos.
- Warning-stack check to skip `stop`/`yield` signs mounted directly above or below a `warning:*` sign.
- Image check on the best unclipped video frame to skip `stop`/`yield` signs with a neutral-white rectangular distance plate directly below (distinguishing white plates from blue mandatory signs and uniform bright sky).

Across drives 3, 5, 6 and 7, suggestions dropped from 13 to 12 (removing the false shop-logo stop sign while keeping all 10 real signs). Across drives 1, 2 and 4, suggestions dropped from 76 to 61, removing 11 non-sign false positives and 4 advance-warning signs with distance plates with zero real junction signs lost.

## 2 January 2027 — Fix tight-bend tilt estimation in `lanes.rs`

Stopped `tilt()` in [lanes.rs](src/lanes.rs) from clamping out-of-range lateral paint (`|aside| >= 13 m`) into the edge histogram bins. Previously, maximizing `sum(b^2)` rewarded pushing curved-road paint past `-13 m` into bin `0`, pegging `pitch` to `-0.006` (the wrong sign) and creating multi-metre lateral sawtooth drift that broke lines in tight bends.

| Exact lane counts | Before | After |
| --- | ---: | ---: |
| Drive 4 hairpins (797–845 s, 29 frames) | 28% raw / 41% sm | **66% raw / 100% sm (29/29)** |
| Drives 1–7 raw, 10,908 scored frames | 70.7% (7,716) | **71.0%** (7,748, +32) |
| Drives 1–7 smoothed, 10,908 scored frames | 79.6% (8,685) | **80.0%** (8,726, +41) |
| Drives 1–7 with `--image-dashes` | 81.8% (8,924) | **82.0%** (8,949, +25) |
| Reserved stretches, 370 frames | 70.3% (260) | **70.5%** (261, +1) |
| Drive 8, 225 frames | 36.0% raw / 50.2% sm | **37.3% raw** (84) / 50.2% sm (113) |
| Drive 9, 229 frames | 73.8% raw / 81.7% sm | **74.2% raw** (170) / 81.7% sm (187) |

Default errors fell from 2,223 to **2,182**.

## 1 January 2027 — Segmentation 57-view regression investigation and training mask fixes

Investigated why the 57-view segmentation run regressed on signs and bollards using an 11-view internal development split across drives 2, 4 and 6 (since `data/drive6/segments/test` has no bollards or parking), without peeking at test sets:

- **Fine-tuning the encoder was the main regression:** keeping the frozen encoder from `data/segment.model` gained **+2.16%** average dev mIoU (`47.59%` → `49.75%`) when adding the 6 new views, whereas fine-tuning the encoder dropped every dev drive (`49.75%` → `48.28%`, hurting bollards `-3.7%`, drive 6 signs `-7.6%`, drive 6 sidewalks `-12.1%`).
- **Fixed four training SVG errors** ([156974.svg](data/drive6/segments/extra/156974.svg) overpass `Building` → `Low wall`, [626863.svg](data/drive6/segments/extra/626863.svg) banner `Signs` → `Fixtures`, and missed triangular signs in [751714.svg](data/drive4/segments/extra/751714.svg) and [1095194.svg](data/drive4/segments/extra/1095194.svg)).
- **Added `--continue-head` and `--learning-rate`** to `train-segment`. A 60 s frozen-encoder `--continue-head` run jumped `drive6` dev from `51.44%` to **53.83%** mIoU (`89.22%` → `90.40%` accuracy). Scored once on the four held-out test sets, it beat `data/segment.model` on fixed-divisor (`/21`) mIoU across all four drives (`37.83%` → `38.93%`), `Signs` (`50.0%` → `53.6%`), and drive 3 sidewalks/parking, but sparse false positives on absent rare classes (`Pylon`, `Manhole`, `Guardrail`) and slight bollard/`drive1` drops lowered variable-divisor mIoU (`42.38%` → `40.89%`), so `data/segment.model` stays published.

## 1 January 2027 — Motorway carriageway edge bounds

Bounded raw motorway lane counts (`>= 22 m/s`) in [lane_count.rs](src/lane_count.rs) by local carriageway edge lanes: a lane with a long (100 m+) solid white marking on the outside and a dashed divider (1.5–8 m dashes, matching [lanes.rs](src/lanes.rs)) on the inside excludes oncoming carriageways across the median and hard shoulders outside the carriageway edge. Kept `--beyond-dashes` on the tighter 1.5–6 m divider filter so 6–8 m dividers do not trigger false wide counts on two-lane motorways.

| Exact lane counts | Before | After |
| --- | ---: | ---: |
| Drives 1–7 raw, 10,908 scored frames | 69.0% (7,522) | **70.7%** (7,716, +194) |
| Drives 1–7 smoothed, 10,908 scored frames | 79.5% (8,667) | **79.6%** (8,685, +18) |
| Drives 1–7 with `--image-dashes` | 81.6% (8,906) | **81.8%** (8,924, +18) |
| Drives 1–7 with `--beyond-dashes` | 82.9% (9,042) | **83.1%** (9,060, +18) |
| Drive 4, two-lane motorway (2,383 frames) | 81% raw / 93% sm | **87% raw / 94% sm** |
| Reserved stretches, 370 frames | 70.3% (260) | 70.3% (260) |
| Drive 8, 225 frames | 50.2% (113) | 50.2% (113) |
| Drive 9, 229 frames | 81.7% (187) | 81.7% (187) |

Default errors fell from 2,241 to **2,223** (85 missing predictions unchanged).

## 1 January 2027 — Overlapping motorway lanes and short third-lane widenings

Deduplicated overlapping lane centrelines within 1.8 m at motorway speeds (`>= 22 m/s`) and stopped the 600 m `FAR` window in [lane_count.rs](src/lane_count.rs) from lowering a local count, so short three-lane widenings are preserved instead of erased.

| Exact lane counts | Before | After |
| --- | ---: | ---: |
| Drives 1–7 raw, 10,908 scored frames | 68.4% (7,461) | **69.0%** (7,522, +61) |
| Drives 1–7 smoothed, 10,908 scored frames | 79.1% (8,624) | **79.5%** (8,667, +43) |
| Drives 1–7 with `--image-dashes` | 81.3% (8,865) | **81.6%** (8,906, +41) |
| Drives 1–7 with `--beyond-dashes` | 82.5% (8,995) | **82.9%** (9,042, +47) |
| Drive 4, three-lane motorway (565 frames) | 68% | **79%** |
| Reserved stretches, 370 frames | 70.3% (260) | 70.3% (260) |
| Drive 8, 225 frames | 50.2% (113) | 50.2% (113) |
| Drive 9, 229 frames | 81.7% (187) | 81.7% (187) |

Also tested tracking `Paint::Hatch` in [lanes.rs](src/lanes.rs) for the drive 4 hairpins (797–845 s). Excluding hatched bands fixed the 801–804 s overcounts (3 → 2), but lines still drop out in the tight bends (807–813 s, 818–828 s) and inferring an oncoming lane beyond left hatching overcounted junction splits on drive 2 (358–382 s), so that experiment was not kept. Applying the 1.8 m lane merge below 22 m/s hurt narrow city streets on drive 8 (-44 frames), so it stays motorway-only.

Default errors fell from 2,284 to **2,241** (85 missing predictions unchanged).

## 1 January 2027 — Faint motorway dashes

[493dfda](https://github.com/denysvitali/road-model/commit/493dfda) added an optional matched filter that looks for pairs of dashes in the original video. It corrected 249 lane counts and lost eight previously correct ones on drives 1–7, a net gain of **241 frames**.

| Exact lane counts | Default | With `--image-dashes` |
| --- | ---: | ---: |
| Drives 1–7, 10,908 scored frames | 79.1% | **81.3%** |
| Drive 1, two-lane motorway | 53% | **71%** |
| Drive 1, three-lane motorway | 69% | **82%** |
| Drive 1, four-lane motorway | 7% | 8% |
| Drive 1, five-lane motorway | 9% | 9% |
| Reserved stretches, 370 frames | 70.3% | 70.3% |
| Drive 8, 225 frames | 50.2% | 50.2% |
| Drive 9, 229 frames | 81.7% | 81.7% |

The filter stays opt-in. It needs another video pass and showed no gain on reserved stretches or drives 8 and 9. At the third divider, nearby asphalt scored as highly as paint, so the filter checks only the first two dividers on each side.

The goal is **99.9% exact counts on all frames**. That allows ten errors on the 10,908 scored frames. The filter made 2,043 errors, including 85 missing predictions. Another 500 positioned frames lacked a usable reference.

Paint F1 held at 89.35%. Formatting, Clippy, all 98 tests and [CI](https://github.com/denysvitali/road-model/actions/runs/53158398626) passed.

Next, test whether tracking lanes behind vehicles and distinguishing exits from lane changes can reduce errors. See the [experiment results](docs/markings.md#dashes-in-the-original-image), [research plan](docs/lane-research.md) and [open tasks](TODO.md).
