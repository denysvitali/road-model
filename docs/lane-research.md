# Where exact lane counts go wrong

**First experiment completed.** [Matching pairs of dashes in the original image](markings.md#dashes-in-the-original-image) corrected 249 counts and lost eight on drives 1–7 with the paint model fixed. Of those corrections, 24 were frames that all three earlier outputs missed. Even a perfect choice among all four would give 9,322 of 10,908 exact (85.5 %).

The comparison below uses the three outputs at [dc9cd33](https://github.com/denysvitali/road-model/tree/dc9cd33). Experiments 1 and 2 led to the image check. We tried a fixed 12 m period. Estimating it from nearby paint and the remaining experiments are still open.

## How far could we get by choosing among the first three outputs?

On drives 1–7 the default gets **8,624 of 10,908** reference frames right. Its 2,284 errors include 1,670 low counts, 529 high counts and 85 missing predictions. At 99.9% exact we could afford **10 errors**. Another 500 positioned frames have no usable reference, so we can't certify an all-frame score.

We matched the raw, default and optional `--beyond-dashes` predictions for the same frames. Even if we knew which one to pick every time, we could get **9,298 right (85.2%)**. This limit applies only to choosing among those three answers per frame on these development drives. A new sequence model can produce other answers.

| Reference group | Frames | Exact by default | Exact with any of the three | All three missed |
| --- | ---: | ---: | ---: | ---: |
| Motorway, 2 lanes | 2,715 | 2,424 | 2,572 | 143 |
| Motorway, 3 lanes | 5,538 | 4,790 | 5,157 | 381 |
| Motorway, 4 or more | 713 | 97 | 153 | 560 |
| Motorway link | 291 | 229 | 243 | 48 |
| All other roads | 1,651 | 1,084 | 1,173 | 478 |
| **Total** | **10,908** | **8,624** | **9,298** | **1,610** |

On the 560 wide motorway frames that all three missed, each output was too low or absent. Even solving that entire road group would leave 1,050 frames where none of the three works. Across all groups they agree on the same wrong answer 1,005 times, including 82 where all are missing.

To reproduce, use the same whole-drive markings for both calls to [`lane_count::estimate`](../src/lane_count.rs), with `Check::None` and `Check::BeyondDashes`. Join by pose index before the reference filter in [`lane_test::count`](../src/lane_test.rs). For each eligible pose, check whether `[default.raw, default.lanes, experimental.lanes].contains(&mapped)`. Count each pose once. The three separate totals must match [`evaluate-lanes`](markings.md#counts-from-nearby-frames) at 7,461, 8,624 and 8,995. We used saved per-frame reference rows matched by drive and time, checked every raw value, and matched all three totals for each drive. To include the later image check, add the estimate with `Check::Image(video)` to the choices.

## What the camera can see

Take the car in the leftmost lane, centred, on a straight level road with 3.75 m lanes. Look right. For a point `x` metres sideways and `z` metres ahead, [the calibration](../src/camera.rs) gives

```text
u = 645 + (2116 / 1.30) × x / z
v = 488 + 2116 / z
```

At the right edge of the image, `u = 1280`. The [paint grid](../src/ground.rs) covers ±12.8 m and 5.2–40.4 m ahead. These are ideal limits before interpolation, occlusion, tilt and glare.

| Boundary to the right | Offset | Enters image at | Length inside grid and image per frame |
| --- | ---: | ---: | ---: |
| First | 1.875 m | 4.8 m | 35.2 m |
| Second | 5.625 m | 14.4 m | 26.0 m |
| Third | 9.375 m | 24.0 m | 16.4 m |
| Fourth | 13.125 m | 33.6 m | 0 m |
| Fifth | 16.875 m | 43.3 m | 0 m |

With 18 m between frames, even the third line can have gaps in coverage. The fourth is the far edge of four lanes or the last divider of five. A bend or a different position of the car changes the geometry. Widening the input alone also runs into ±13 m in [the road strip](../src/lanes.rs) and ±15 m in [the count](../src/lane_count.rs).

At 40 m the fourth line passes near pixel (1179, 541). A 15 cm stripe spans 6.1 pixels **horizontally**. Along the projected line, `du/dv = x / 1.30`. Divide that horizontal span by `sqrt(1 + (x / 1.30)²)` to get its local thickness perpendicular to the line, **0.60 pixels**. A 4.5 m dash starting there projects to **54 pixels along the line**. At the fifth boundary at 50 m the same figures are 0.38 and 45 pixels. These are geometric projections. Blur and compression determine how much contrast survives.

## Experiments in order

### 1. Measure faint paint along a predicted path

[3D-LaneNet](https://arxiv.org/abs/1811.10203) combines camera and top views. [Perspective-aware filters](https://www.mdpi.com/2076-3417/11/18/8558) adapt their size and orientation to projected paint. An idea from [faint streak detection in astronomy](https://arxiv.org/abs/1806.04204) is to integrate the signal along a line with the expected blur. The road has much more structured clutter than the sky, so we need controls for false matches.

1. Use reliable nearby lines, their spacing, the estimated tilt and the car's path to project a few possible continuations into the original image. Try small shifts for pitch error. Keep this separate from the network input. [Three contrast boosts](markings.md#contrast-at-inference) all lost exact matches.
2. Compare brightness along each projected stripe with parallel strips on both sides. Weight source pixels by how much of the blurred stripe they cover. Avoid counting many ground samples of the same pixel as separate evidence. Try the same search at offsets between candidate lines as a control.
3. First measure separation between real dividers and controls inside the current crop on fresh development roads. Then test beyond it. Include seams, barrier reflections, wet roads and crests. If the controls score as highly as real dividers, stop before changing any counts.

### 2. Check the spacing of dashes through gaps

[Homm et al.](https://archive.air.cit.tum.de/2018/Main/Publications/homm2011a.pdf) analysed periodicity along paths measured in metres using laser and camera data. We already have a strip sampled every 0.25 m. [`rhythm`](../src/lanes.rs) needs complete runs of paint and gaps. We can test a partial pattern too.

Estimate the period and painted fraction from a reliable neighbour. A 12 m period spans 48 rows. Allow each line its own starting offset. On observed rows, compare mean stripe response where paint is expected with the mean in the expected gaps. Require coverage of both. Choose the offset on one stretch and test it unchanged on the next. Try false periods and shifted paths too. Regular gaps in camera coverage or barrier posts can mimic dashes.

Inside the crop, compare the image response with the line score minus the best other class score before [`Reader::read`](../src/paint.rs) picks a winner. The difference is evidence whose reliability needs measuring. Keep only the samples along candidates to bound memory.

### 3. Track which observations support each line

The optional [`repeated`](../src/lane_count.rs) check can see the same fitted pair at two poses. In [the synthetic long-gap test](../src/lane_test.rs), one pair of 50 m paths raises the estimate from one to three at 400 m, although both paths end at 145 m. This is intentional gap filling. The paths alone cannot tell us how many independent sightings support it. We haven't established how many real errors this explains.

[Monocular spline mapping](https://arxiv.org/abs/2307.11653) uses lateral order and pose uncertainty to associate lines. [Work on fusion overconfidence](https://arxiv.org/abs/2311.10018) shows how repeated observations can mislead a map. Keep compact ranges of source frames and painted intervals per fitted line. Test a single observation projected repeatedly against several spatially distinct painted pieces with the same fitted geometry.

[`View::seen`](../src/ground.rs) checks image bounds. A lorry can still cover that pixel and add weight against paint. Following [OMR](https://arxiv.org/abs/2408.07486), try treating likely occluded samples as unknown. Start with the existing [vehicle masks](segmentation.md) on a small development sample. Compare with genuine ends of lanes and measure the CPU cost before running segmentation everywhere.

### 4. Separate changing lanes from changing roads

[Song et al.](https://arxiv.org/abs/2404.12770) estimate the car's lane from both edges. [Liu et al.](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Understanding_Road_Layout_From_Videos_as_a_Whole_CVPR_2020_paper.html) combine motion, context and a whole video. [Can et al.](https://openaccess.thecvf.com/content/CVPR2022/html/Can_Topology_Preserving_Local_Road_Network_Estimation_From_Single_Onboard_Camera_CVPR_2022_paper.html) model how lane curves connect.

Try a small dynamic program over distance with three unknowns at each pose. Track the number of lanes to the left, the number to the right and which branch the car follows. Add one for the car's own lane. Use the existing geometry first so this can be tested without rerunning the networks.

- Crossing a divider transfers one lane between sides. The total stays fixed.
- Diverging lines around a painted wedge can signal an exit. Stop carrying votes from the other branch. Smoothing currently misses [all 21 single-lane ramp frames on drive 4](markings.md#counts-from-nearby-frames).
- Parallel lines around central hatching can belong to the same two-way road. Exclude the painted area itself. Check whether lanes continue beyond it. A raised median or guardrail suggests separate carriageways. [The atlas](../src/atlas.rs) already finds hatching. [Huang et al.](https://april.eecs.umich.edu/media/pdfs/huang2008rss.pdf) combine curbs, obstacles and paint using multiple sensors. Treat our camera-only boundaries as uncertain.
- On unmarked streets, compare one wide lane with two narrow ones. Look for traffic moving the other way and short cycle-lane dashes. Exclude parked cars and test on wide one-way ramps. [Width alone is ambiguous](markings.md#between-cycle-lanes).

## What would count as a win?

The target is the [OSM lane total](https://wiki.openstreetmap.org/wiki/Key:lanes) on the matched way, including both directions on a shared road and excluding cycle-only lanes. The evaluator skips missing counts and `lane_markings=no`. OSM stays out of prediction. Audit a random sample against independent human counts, including agreements, to estimate reference and road-matching errors. Keep the original benchmark intact.

None of the studies reviewed demonstrated 99.9% on this task. [RoadSceneBench](https://arxiv.org/html/2511.22466v1) asks for visible lanes. [YoJo](https://arxiv.org/html/2612.13112v1) bins lanes per direction and groups four and above. [Seff and Xiao](https://arxiv.org/pdf/1611.08583) restrict lane-count training to one-way roads and report mean absolute error. Each can score well while missing our target.

1. Compare one change at a time with the default. Record exact gains and losses, missing predictions, unscored frames, CPU time and peak memory. Check paint F1 for any paint change. Report the exact count on every eligible frame, including uncertain ones. Count missing predictions as errors.
2. Freeze the choice on development roads. Score on unseen routes with no shared geometry or smoothing across splits. [Geographic overlap can inflate map scores](https://openaccess.thecvf.com/content/CVPR2024/html/Lilja_Localization_Is_All_You_Evaluate_Data_Leakage_in_Online_Mapping_CVPR_2024_paper.html). Our `--labels` filter restricts scoring only. Estimate uncertainty by resampling whole stretches together. Keep drives 8 and 9 out of development.
3. Keep the current default unless exact counts improve on separate roads and the [existing road groups](markings.md#counts-from-nearby-frames) hold up. The optional dash check gained 371 matches overall yet lost 27 on the 370 reserved frames. A gain in the fraction within one lane doesn't settle this.
