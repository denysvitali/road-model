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

We fine-tuned the previous model on drives 1, 3, 5, 6 and 7, using it as teacher on unreviewed views. Drives 6 and 7 added 31 reviewed views. The run took 99 steps in three minutes after preparation, with `--learning-rate 0.00015`. The two new drives and their labels stay private.

We kept two stretches of drive 6 for testing, and excluded the part of drive 7 that revisits an earlier test route. The ten new views test lines only. We pooled the counts of painted and labelled places, then took the harmonic mean of precision and recall (F1).

| Test views | Recall | Precision | F1 |
| --- | --- | --- | --- |
| Any paint, original 41 | 89.82 → 90.91 % | 87.73 → 87.22 % | 88.76 → 89.03 % |
| Any paint, new 10 | 79.95 → 84.94 % | 86.68 → 86.21 % | 83.18 → 85.57 % |
| Any paint, all 51 | 88.12 → 89.88 % | 87.56 → 87.06 % | 87.84 → 88.45 % |
| Lines, all 51 | 87.18 → 89.27 % | 88.04 → 87.07 % | 87.61 → 88.15 % |

Recall for any paint improved on every drive tested. Precision fell most at night, from 93.2 to 91.3 %. The lane counts below were measured with the previous network.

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

The numbers below are from an earlier script and have not been measured again with this command. Before and after the rules on lanes without a second line, shoulders, and faint lines beside clear ones, with the same network:

| | Frames | Right | Off by one at most |
| --- | --- | --- | --- |
| Second drive, motorway with 3 | 3830 | 72 → 85 % | 97 → 99 % |
| Second drive, main road with 2 | 323 | 55 → 64 % | 86 → 93 % |
| Long drive, motorway with 2 | 2382 | 64 → 84 % | 98 → 99 % |
| Long drive, motorway with 3 | 560 | 27 → 39 % | 73 → 97 % |
| Long drive, main road with 2 | 283 | 74 → 81 % | 95 → 98 % |
| Night, main road with 2 | 158 | 34 → 78 % | 94 → 97 % |
| Night, small road with 2 | 44 | 0 → 48 % | 50 → 100 % |
| First drive, motorway with 3, into a low sun | 1111 | 14 → 25 % | 36 → 71 % |

These are whole drives, and the rules were chosen on them, so expect less elsewhere. A right number may also hide two mistakes that cancel out.

What the rules in [lanes.rs](../src/lanes.rs) take for granted: traffic keeps to the right, the car is in a lane if there is a line beside it, and there is another lane beyond dashes that may be crossed. A long solid white line on the right is the edge of the road. A lane that really is beyond one, for buses say, becomes a `shoulder`.

Motorways with 3 lanes on the long drive are mostly short parts where one begins or ends. Into the low sun the paint can hardly be told from the glare, and the network has to see more of it first.

Known flaws:

- Plants on traffic islands still pass for paint now and then, mostly next to a crossing.
- The test has just one stop line and one arrow, and no give-way lines, so nobody knows how good these are. Double bars that slow drivers down pass for stop lines, and the teeth of a speed bump for a zebra crossing.
- Worn crossings are missed: of 19 mapped ones with stripes in the photos, `marking` has [16](osm.md). Some of them are in reviewed views.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
