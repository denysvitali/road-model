# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 25.6 m wide and from 5.2 m, where the bonnet ends, to 40.4 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map, and [lanes.rs](../src/lanes.rs) follows lines along the car's way.

The car leans and the road rises, which spreads lines far to the side. So each view is turned and tipped by the little that makes its lines sharpest along the car's way.

The output has three layers, told apart by `kind`:

- `paint`: every piece of paint seen, with its exact outline. Only specks under 0.06 m² are left out.
- `marking`: what the paint amounts to. Lines, solid or dashed with their spacing, whole crossings and hatched areas. Classes have the names of `Marking` in fsdviz.
- `lane`: the middle of each lane. `place` is 0 for the car's own lane, -1 for the next one to the left and 1 to the right. It has `width_m`, the pattern of the lines to its `left` and `right`, and `hidden_m`, the length over which a line was out of sight, mostly behind a lorry. Where `left` or `right` is null no line was seen, only the other one: the lane may end at a kerb. Then its width is a guess.
- `shoulder`: the same for what is beyond the edge line of the road, up to a guard rail, say.

The network learns from [made-up markings](../src/roadwork.rs) on real roads, half of them with made-up strips of light and shadow. Real paint is there already, so what is bright counts as unknown, except:

- What is smeared away from the camera stands upright and can't be paint.
- `paint-reviewed.json` of a [drive](training.md) says what is paint and what isn't in some views.
- `--teacher MODEL` adds what an earlier model sees in all others. Review first: a teacher passes on its mistakes.

`paint.json` has hand-labelled views from the test stretches. Both files are in metres to the right and ahead of the camera, see [paint_labels.rs](../src/paint_labels.rs). `evaluate-paint` compares, and `--draw` helps to find views worth a review.

For short runs from a trained model, `train-paint --learning-rate` sets the peak rate before the schedule reduces it. The default is 0.002. Save to a new file and compare both models on the same labels. Across drives, sum the counts for each fraction before dividing. A missing or repeated test time makes the evaluation fail.

When a new drive repeats an earlier test route, keep that part out of training too. The 15 s margin in the trainer applies only to stretches listed for that drive.

## Results

### Current paint model

Against a low sun dashes are just 3 to 10 % brighter than the road. Until now whatever was less than some 13 % brighter was taught as no paint in views without a review, so the network learned to overlook them. Two changes in training:

- In a washed-out view what is faint counts as unknown, and as paint within a reviewed line. A view is washed out if even the clearest hundredth of it stands out by less than 20 %. Elsewhere paint is clear, and what is faint are cracks and seams.
- 30 % of the pictures get a veil of light, which fades paint and cracks alike.

15 minutes from the previous model on drives 1 to 5, with that as teacher and `--learning-rate 0.0005`. The same run without the changes is the control. On the 41 public test views, paint of any kind:

| | Recall | Precision | F1 | Lanes right, drives 1, 3, 5, 6 and 7 |
| --- | --- | --- | --- | --- |
| Previous | 90.91 % | 87.22 % | 89.03 % | 31.3 % |
| Control | 91.49 % | 87.47 % | 89.44 % | 33.6 % |
| Faint paint on any road | 95.07 % | 82.29 % | 88.22 % | 40.2 % |
| **Current** | 92.76 % | 86.18 % | 89.35 % | **43.1 %** |

So the gain is in [lanes](#lanes), not in F1. Precision on the long drive fell from 83.0 to 75.2 %. The third row was a first try that took cracks for paint. The current model was made after seeing its scores, so they may flatter a little. Drives 6 and 7 were not trained on in this run.

We also tested adding synthetic speed-bump teeth and double/triple slowing bars as `Paint::Other` in [roadwork.rs](../src/roadwork.rs) together with upweighting bright/faint pixels inside reviewed `nothing` polygons (`2.5×`, 15 min from `data/paint.model`, `--learning-rate 0.0005`, peak memory 2.04 GiB). On the 41 test views, `drive4` improved on both precision (`75.2 → 78.5 %`) and recall (`95.0 → 96.1 %`), `line` F1 rose `88.87 → 89.46 %`, `zebra` F1 `70.53 → 73.37 %`, `stop` F1 `18.37 → 25.94 %`, and `other` F1 `29.45 → 40.87 %` (cutting false stop/zebra pixels on drive 5 by 24–42 %). On held-out lane counts it rose on reserved stretches (`261 → 268/370`), drive 8 (`113 → 145/225`, `64.4 %`), and drive 9 (`187 → 190/229`). However, upweighting `nothing` polygons reduced night recall on drive 5 (`89.3 → 81.7 %`, lane counts `210 → 174`) and glare recall on drive 1 (`80.4 → 78.4 %` across drives 1–7, `any` F1 `89.35 → 89.16 %`), so `data/paint.model` remains published and hard-negative upweighting was reverted while keeping synthetic speed-bump teeth and slowing bars in [roadwork.rs](../src/roadwork.rs).

#### Contrast at inference

The view from above averages eight samples per pixel. Training varies exposure, gamma, shadows and glare. At inference the network sees RGB with fixed normalization. The local brightness checks for faint paint above are used to prepare training examples.

On a low-sun development stretch of drive 1 (1,140–1,415 s), the same weights and the default [lane estimator](#counts-from-nearby-frames) got 156 of 365 counts exactly right. Adjusting contrast across each washed-out view gave 147, boosting contrast against the nearby road gave 132 and brightening narrow strips gave 121. Seams and barriers stood out too. We kept the original input and weights.

### Previous paint model

We fine-tuned the one before it on drives 1, 3, 5, 6 and 7, using it as teacher on unreviewed views. Drives 6 and 7 added 31 reviewed views. The run took 99 steps in three minutes after preparation, with `--learning-rate 0.00015`. The labels of the two new drives were never published and are lost.

We kept two stretches of drive 6 for testing, and excluded the part of drive 7 that revisits an earlier test route. The ten new views test lines only. We pooled the counts of painted and labelled places, then took the harmonic mean of precision and recall (F1).

| Test views | Recall | Precision | F1 |
| --- | --- | --- | --- |
| Any paint, original 41 | 89.82 → 90.91 % | 87.73 → 87.22 % | 88.76 → 89.03 % |
| Any paint, new 10 | 79.95 → 84.94 % | 86.68 → 86.21 % | 83.18 → 85.57 % |
| Any paint, all 51 | 88.12 → 89.88 % | 87.56 → 87.06 % | 87.84 → 88.45 % |
| Lines, all 51 | 87.18 → 89.27 % | 88.04 → 87.07 % | 87.61 → 88.15 % |

Recall for any paint improved on every drive tested. Precision fell most at night, from 93.2 to 91.3 %. Lane counts did not improve.

Across the two full new drives the mapped length of the car’s lane went from 11.71 to 11.75 km. The portion with both edges reported fell from 10.92 to 10.66 km, almost entirely on drive 6. These lengths include training stretches and do not measure lane-count accuracy.

### Earlier paint models

On the first two drives 19 views with 98 markings, sides of the road included. Paint counts as found within 15 cm. "Any" is paint of whatever class. Before and after 60 min of training with 102 reviewed views of three new drives:

| | First drive, found | right | Village on the second drive, found | right |
| --- | --- | --- | --- | --- |
| Any | 92 → 94 % | 89 → 89 % | 88 → 88 % | 90 → 85 % |
| Lines | 92 → 92 % | 87 → 88 % | 86 → 87 % | 92 → 90 % |
| Zebra | 100 → 100 % | 70 → 64 % | 94 → 93 % | 81 → 81 % |
| Hatched areas | 100 → 100 % | 96 → 97 % | 91 → 71 % | 90 → 92 % |
| Stop | 38 → 93 % | 100 → 47 % | | |

And 22 views from the test stretches of the new drives:

| "Any" | Found | Right |
| --- | --- | --- |
| City | 100 → 99 % | 82 → 88 % |
| Long drive | 94 → 92 % | 78 → 85 % |
| Night | 100 → 85 % | 69 → 93 % |

These were labelled on top of what the older model saw, adding what it missed. So "found" flatters that model, while "right" is fair. At night it took streaks of light on the road for lines, and that is mostly gone.

How "any" got there, with a view half as wide:

| | First drive, found | right | Village, found | right |
| --- | --- | --- | --- | --- |
| Made-up paint, with its own finds as teacher | 95 % | 83 % | 92 % | 71 % |
| + 132 reviewed views, no teacher, 40 min | 92 % | 89 % | 92 % | 83 % |
| + 63 reviewed views from towns, then as its own teacher, 50 min | 94 % | 89 % | 93 % | 88 % |

Hatched areas are mostly labelled as boxes, which count as found once a tenth is painted. Their numbers flatter.

Independent check: dashes on Italian motorways are 12.00 m apart. Of 735 dashed motorway lines over 60 m, 79 % measure 11 to 13 m, with a median of 11.75 m over all.

### Lanes

The number of lanes beside the car, against `lanes` in OpenStreetMap, at every frame. Lanes of both directions count, shoulders don't. Roads without a number, or tagged as unpainted, are left out. `roads.json` comes from [`roads`](osm.md), and the markings have to be of the whole video:

```sh
mise exec -- cargo run --release -- evaluate-lanes drive.mp4 roads.json markings.geojson
```

Before and after the current paint network and the rules for [a lone solid line](#a-lone-solid-line) and [cycle lanes](#between-cycle-lanes). Kinds of road with fewer than 100 frames in a drive are left out, except three:

| | Frames | Right | Off by one at most |
| --- | --- | --- | --- |
| Second drive, motorway with 3 | 3826 | 82 → 85 % | 97 → 99 % |
| Second drive, main road with 2 | 332 | 60 → 65 % | 85 → 93 % |
| Long drive, motorway with 2 | 2383 | 82 → 81 % | 99 → 99 % |
| Long drive, motorway with 3 | 565 | 37 → 46 % | 96 → 96 % |
| Long drive, main road with 2 | 310 | 83 → 74 % | 97 → 98 % |
| Night, main road with 2 | 157 | 72 → 76 % | 97 → 97 % |
| Night, small road with 2 | 45 | 64 → 89 % | 98 → 98 % |
| Drive 7, main road with 2 | 154 | 70 → 82 % | 98 → 99 % |
| Drive 7, small road with 2 | 44 | 61 → 57 % | 93 → 95 % |
| City, main road with 2 | 44 | 27 → 23 % | 32 → 45 % |
| First drive, into a low sun, motorway with 2 | 332 | 36 → 44 % | 70 → 80 % |
| First drive, into a low sun, motorway with 3 | 1120 | 29 → 55 % | 75 → 87 % |
| First drive, into a low sun, motorway with 4 | 406 | 3 → 8 % | 20 → 24 % |
| First drive, into a low sun, motorway with 5 | 145 | 8 → 7 % | 12 → 13 % |
| First drive, ramp with 2 | 113 | 47 → 68 % | 93 → 94 % |
| All seven drives, all roads | 10908 | 63.4 → 68.4 % | 90.3 % |

The cycle lane rule left all seven drives unchanged, with 7,461 frames right and 9,847 off by one at most. The earlier 68.3 % comes from weighting the rounded percentages by frame count. The new totals count individual frames.

Main roads on the long drive got worse. A third of the frames lost there are in hairpins where a hatched area divides the directions.

#### A lone solid line

Small roads often have a single line in the middle and none at the edges. A solid line of at least 100 m to the left of the car is taken for the middle if there is an edge line or dashes between lanes to the right over less than a tenth of it. Then there is another lane beyond. With the network alone the share on small roads was 38 and 34 %, and 68.0 % over all.

Against the sun the dashes of a motorway can be overlooked over the whole length. Then the rule adds a lane beyond the barrier, as it does for 16 frames of the first drive.

These are whole drives, and the rules were chosen on them, so expect less elsewhere. A right number may also hide two mistakes that cancel out.

#### Between cycle lanes

Where the nearest lines on either side of the car stay 5 to 7 m apart for at least 20 m, split the road halfway **if at least one edge has short dashes**. Both lanes share an unpainted boundary. With just the usual guess of 3.25 m for the car's lane, a 6 m street already gave two unequal lanes, but a 5.2 m street left only 1.95 m for the other lane and it was dropped.

Width alone is ambiguous. A one-lane ramp on drive 6 measured 5.0 to 5.2 m. On drive 1, into the sun, gaps between lines on the motorway were often about 7.4 m, sometimes under 7 m. On drive 7 a missed centre line left 5.9 m between the other lines for 34 m.

The street with a red cycle strip on drive 7 has a painted centre line. Gaps in the edge paint measured just 0.5 to 0.75 m, small enough for the wear filter to close. So measure before that filter, with at least four complete dashes and four complete gaps. The median dash must be 0.5 to 2 m and the median gap at least 0.5 m and under 1.5 m.

That alone cost two correct frames on a ramp on drive 1. Glare can break ordinary dashes into short pieces. If either side shows ordinary lane dashes after the wear filter, skip the split. Colour and OpenStreetMap play no part in the decision.

I found no clear long example without a centre line on drives 3, 6 or 7. The tests in [lanes.rs](../src/lanes.rs) cover both widths on a bend. Where only one edge is seen the rule cannot help.

#### Counts from nearby frames

To include the raw count (`lanes_raw`) and the estimate from nearby frames (`lanes`) on each point of the track, use the whole video's markings. Zero means no count. This works offline, including frames ahead of the car in time. Only evaluation uses OpenStreetMap.

```sh
mise exec -- cargo run --release -- track drive.mp4 track.geojson --markings markings.geojson
mise exec -- cargo run --release -- evaluate-lanes drive.mp4 roads.json markings.geojson --smooth
```

At 22 m/s or faster, ignore lanes outside the local carriageway: a lane bounded locally by a long (100 m+) solid white line on the outside and a dashed divider (1.5–8 m dashes, 5–60 m gaps, period at least 10 m) on the inside marks the carriageway edge, so oncoming carriageways across the median and hard shoulders beyond the outer edge are not counted. On the left carriageway edge, a 100 m+ lane with `left: solid` and a local motorway dashed divider on its inside also bounds the carriageway when a brief marking break (such as a metal guardrail glare reflection) splits the solid edge marking, provided no dashed divider or yellow roadworks line is present there. Merge overlapping lane centrelines within 1.8 m so duplicate lanes from roadworks or bridged pieces count once, and check the width between lines at least 40 m long on opposite sides of the car. Round the width to the nearest number of 3.75 m lanes. Require at least two lanes averaging 3.4–4.05 m each. Take the narrowest such span between solid lines as the road. Without a solid pair, a span only sets a lower bound since lanes can continue beyond the dashes. Applying the 1.8 m merge below 22 m/s hurt narrow city streets where an unpainted lane was guessed at 3.25 m (losing 44 frames on drive 8), so it stays motorway-only.

**Experimental lanes beyond dashes**

Add `--beyond-dashes` to either command above to try this. At the same speed, a divider beside the car suggests at least two lanes. Two parallel dividers 3.75 m apart imply at least three, even on the same side of the car. At 7.5 m apart they imply four. Only pair dividers in the same frame. Combining opposite sides from different frames can count a lane twice when the car changes lanes.

- Look for lines at least 40 m long with 1.5–6 m dashes, gaps of 5–60 m and a dash plus gap of at least 10 m. Glare can hide several dashes in a row.
- Skip frames with a line within 0.8 m of the car's centre for this check. Require a divider within 2.7 m of the car before pairing distant dividers up to 6.5 m either side. A solid line on the same side must leave at least 2 m beyond the divider.
- Before taking the median, raise the count only if at least two frames within 32 frames, 600 m and 20 s support that many lanes. A narrower pair of solid edges anywhere in that window vetoes the increase, including a single lane between solids.

All versions of the [estimator](../src/lane_count.rs) take the median of visible counts up to 12 frames and 200 m either side. They need at least three votes. At 22 m/s or faster, if fewer than three local votes are visible or fewer than two thirds agree, look up to 32 frames and 600 m either side. Use the wider vote only when at least two thirds agree and it raises the local count, so it recovers lost distant lanes and long glare dropouts without erasing short three- or four-lane widenings. Both windows stop at 20 s or a break in the drive. The mapped lane geometry stays unchanged.

The last column follows the order of the three estimates, starting with the default.

| Frames | Raw exact | Smoothed exact | `--beyond-dashes` exact | [`--image-dashes`](#dashes-in-the-original-image) exact | Within one, default / beyond / image |
| --- | --- | --- | --- | --- | --- |
| Drives 1–7, all 10,908 | 71.8 % | 80.4 % | 83.4 % | 82.4 % | 93.1 / 96.9 / 94.9 % |
| Of those, 370 on reserved stretches | 61.9 % | **70.5 %** | 63.2 % | **70.5 %** | 94.6 / 96.8 / 94.6 % |
| Drive 1, motorway with 2 | 47 % | 63 % | 89 % | 71 % | 99 / 100 / 99 % |
| Drive 1, motorway with 3 | 56 % | 70 % | 87 % | 82 % | 93 / 100 / 100 % |
| Drive 1, motorway with 4 | 8 % | 7 % | 15 % | 8 % | 24 / 83 / 44 % |
| Drive 1, motorway with 5 | 7 % | 9 % | 9 % | 9 % | 12 / 78 / 38 % |
| Drive 2, motorway with 3 | 87 % | 95 % | 96 % | 95 % | 100 / 100 / 100 % |
| Drive 4, motorway with 2 | 87 % | 95 % | 95 % | 95 % | 100 / 100 / 100 % |
| Drive 4, motorway with 3 | 57 % | 79 % | 79 % | 79 % | 100 / 100 / 100 % |
| Drive 5, main road with 2 | 76 % | 98 % | 98 % | 98 % | 100 / 100 / 100 % |
| Drive 7, main road with 2 | 83 % | 94 % | 94 % | 94 % | 100 / 100 / 100 % |

**Why the checks stay opt-in.** The seven drives include roads used to develop the rules. On the reserved stretches `--beyond-dashes` fell from 260 to 233 exact matches out of 370, even though the number within one rose from 350 to 358. The image check tied the default on both measures and needs another video pass. These stretches were set aside for signs and paint. Lane references come from OpenStreetMap.

To reproduce the reserved score, pass the drive's `labels.json` to `evaluate-lanes`. The route and predictions still use the whole drive. Only the score is restricted to the listed time intervals, including the start and excluding the end.

```sh
mise exec -- cargo run --release -- evaluate-lanes drive.mp4 roads.json markings.geojson --smooth --labels labels.json
mise exec -- cargo run --release -- evaluate-lanes drive.mp4 roads.json markings.geojson --smooth --labels labels.json --beyond-dashes
```

Skipping out-of-range lateral bins in `tilt()` ([lanes.rs](../src/lanes.rs)) instead of clamping them into the edge bins stopped tight bends and wide roads from biasing pitch to the wrong sign. On drive 4 hairpins (797–845 s) exact matches jumped from 28 to 66 % raw (8 → 19 of 29) and from 41 to 100 % smoothed (12 → 29 of 29). Across drives 1–7, raw exact matches rose from 7,716 to 7,748 (+32), smoothed default from 8,685 to 8,726 (+41, reaching 80.0 %: drive 1 +33, drive 4 +17, drive 5 +12, drive 3 +2, drive 7 +1, drive 2 -21, drive 6 -3), `--image-dashes` from 8,924 to 8,949 (+25), and reserved stretches from 260 to 261/370 (70.5 %). Raw matches also rose on drive 8 (81 → 84/225, smoothed 113/225) and drive 9 (169 → 170/229, smoothed 187/229).

Percentages by road are rounded. Smoothing can erase short changes. On drive 4 it missed all 21 frames on single-lane motorway ramps, down from four right with the raw counts. On drive 6 three-lane motorways scored 44 % (12/27) smoothed.

Allowing motorway frames (`>= 22 m/s`) with fewer than three local votes to fall back to an agreed `FAR` stretch recovered 17 glare-dropout predictions (`miss` 100 → 83), raising drives 1–7 smoothed default from 8,726 to 8,732 (80.1 %, within-one 10,137 → 10,154) and `--image-dashes` from 8,949 to 8,955 (82.1 %) with zero regressions on reserved stretches (261/370), drive 8 (113/225), or drive 9 (187/229). Filtering slow-road (`< 22 m/s`) votes by heading difference (`< 45°`) gained 10 frames on drives 1–7 and 3 on reserved stretches (264/370), but lost 3 frames on city turns in drive 8 (113 → 110) and was not kept.

Across drives 1–7, 500 of 11,408 positioned frames lack a usable reference. Of the remaining 10,908 frames the default estimate got 2,142 wrong including 83 missing predictions. The image check got 1,919 wrong including 83 missing. With `--beyond-dashes` 1,808 were wrong including 81 missing. The last two lines of `evaluate-lanes` report both totals.

On drive 4 at 797–845 s, we also tested tracking `Paint::Hatch` in [lanes.rs](../src/lanes.rs) to exclude hatched medians from being counted as lanes and infer an oncoming lane beyond them. That fixed the 801–804 s overcounts (3 → 2) and raised drive 4 raw matches by 11, but did not keep the oncoming lane through the tight bends at 807–813 s and 818–828 s where the car's left line drops out, and guessing beyond left hatching overcounted junction splits on drive 2 (358–382 s). It was not kept.

On 1,586 frames all four counts were wrong. Even picking the best of the four for each frame would give 85.5 % exact. See [where the misses are and which lines fall outside the paint grid](lane-research.md).

#### Dashes in the original image

Use `--image-dashes` with the usual whole-drive markings. Choose one dash check per run. The [matched filter](../src/lane_count/dashes.rs) changes only the estimated count. It leaves the paint model, raw counts and geometry alone.

```sh
mise exec -- cargo run --release -- track drive.mp4 track.geojson --markings markings.geojson --image-dashes
mise exec -- cargo run --release -- evaluate-lanes drive.mp4 roads.json markings.geojson --smooth --image-dashes
```

At 22 m/s or faster, search along rays from the vanishing point for the first two dividers on each side. At each image column compare the stripe with the road on both sides. Average the differences over half-metre sections from 7 to 55 m ahead. Score two 3 m pieces 12 m apart by the weaker of the two, subtracting 1.5 times the contrast in the middle 5 m of the gap. Skip incomplete patterns. The score must exceed 3 on a 0–255 scale and beat the best continuous line nearby.

Dividers in the same image must fit 3.75 m lanes within 0.55 m. A solid edge must leave at least 2 m beyond each divider. To infer more than two lanes, at least one divider must agree with a fitted dashed line. After smoothing, raise the count only if three keyframes in the local window support it and no narrower pair of solid lines contradicts it.

We tried the filter on drive 1 at 300–450, 700–850 and 1,140–1,415 s, drive 2 at 1,200–1,600 s and drive 4 at 2,250–2,450 s. For a check on false matches, search within 30 cm of each fitted line, then repeat 1.4 m away, towards the middle of a lane. These are proxy targets from the existing detector. A long line contributes at several poses.

| Distance from car's path | Matched at fitted divider | Matched at shifted position | Solid line mistaken for dashes |
| --- | ---: | ---: | ---: |
| 1 to under 3.75 m | 1,160 / 1,353 | 53 / 1,353 | 11 / 1,175 |
| 3.75 to under 7.5 m | 272 / 469 | 38 / 469 | 10 / 720 |
| 7.5 to 10 m | 0 / 35 | 3 / 35 | 5 / 134 |

At the third divider the shifted positions did as well or better. We therefore stopped at the second. The [far edge outside the grid](lane-research.md#what-the-camera-can-see) is still unresolved.

Of 664 changed counts, 249 became exact and eight stopped being exact. That takes the total from 8,624 to 8,865. Drive 1 gained 221 net and drive 2 gained 20. On the five-lane motorway 121 counts changed but none became exact. Outside the selected development intervals, exact matches rose from 7,365 to 7,521 of 9,254. Those frames share drives, fitted lines and smoothing windows with development frames, so this is no independent test.

With three drives running in parallel, `evaluate-lanes --smooth --image-dashes` took 43, 87 and 65 seconds on drives 1, 2 and 4 respectively. The largest sampled resident memory per process was about 362 MiB.

#### On a new drive

Drive 8 is only for testing. It covers 5 km through a city, with 225 frames on roads with a known number of lanes.

| | Right | Off by one at most |
| --- | --- | --- |
| Before the changes for low sun and lone solid lines | 37 % | 79 % |
| With low sun and lone solid lines | 37 % | 86 % |
| With the cycle lane rule as well | 36 % (81/225) | 86 % (193/225) |
| Same geometry, counts from nearby frames before the width check | **50.2 %** (113/225) | **94.7 %** (213/225) |
| With the width check and `--image-dashes` | **50.2 %** (113/225) | **94.7 %** (213/225) |

The cycle lane rule did worse here. The idea came from seeing the earlier results on drive 8, so any gain there would have been a little optimistic. The separate smoothing step gained 32 correct frames overall. Each change was fixed on drives 1 to 7 before scoring once on drive 8.

Before the rule, 34 of 68 frames on streets with cycle lanes showed one lane instead of two and 24 were right. Often only the edges of the cycle lanes are painted. Elsewhere turning lanes and lanes beyond a central reservation are missed.

The first seven drives are mostly motorway. About a fifth of the scored frames on drive 8 are on roads that drives 4 or 5 took as well. Leaving those out gave the same 37 % before the cycle lane rule. Frames in a car park at the end count as wrong, 11 at most.

**Drive 9** had 229 scored frames out of 288 positioned. The raw count was right on 169 (73.8 %) and the estimate on 187 (81.7 %) both with and without `--image-dashes`. All 229 estimates were within one. The car stayed below 22 m/s, so the motorway checks made no difference. Two lanes alone would have been right on 204 frames (89.1 %). The estimate still struggles with changes in the number of lanes.

What the rules in [lanes.rs](../src/lanes.rs) take for granted: traffic keeps to the right, the car is in a lane if there is a line beside it, and there is another lane beyond dashes that may be crossed. A long solid white line on the right is the edge of the road. A lane that really is beyond one, for buses say, becomes a `shoulder`.

Motorways with 3 lanes on the long drive are mostly short parts where one begins or ends. Into the low sun the paint can hardly be told from the glare, and the network has to see more of it first.

Known flaws:

- Plants on traffic islands still pass for paint now and then, mostly next to a crossing.
- The test has just one stop line and one arrow, and no give-way lines, so nobody knows how good these are. Double bars that slow drivers down pass for stop lines, and the teeth of a speed bump for a zebra crossing.
- Worn crossings are missed: of 19 mapped ones with stripes in the photos, `marking` has [16](osm.md). Some of them are in reviewed views.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
