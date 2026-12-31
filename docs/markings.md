# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 25.6 m wide and from 5.2 m, where the bonnet ends, to 40.4 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map, and [lanes.rs](../src/lanes.rs) follows lines along the car's way.

The car leans and the road rises, which spreads lines far to the side. So each view is turned and tipped by the little that makes its lines sharpest along the car's way.

The output has three layers, told apart by `kind`:

- `paint`: every piece of paint seen, with its exact outline. Only specks under 0.06 m² are left out.
- `marking`: what the paint amounts to. Lines, solid or dashed with their spacing, whole crossings and hatched areas. Classes have the names of `Marking` in fsdviz.
- `lane`: the middle of each lane between two lines. `place` is 0 for the car's own lane, -1 for the next one to the left and 1 to the right. It has `width_m`, the pattern of the lines to its `left` and `right`, and `hidden_m`, the length over which a line was out of sight, mostly behind a lorry.

The network learns from [made-up markings](../src/roadwork.rs) on real roads, half of them with made-up strips of light and shadow. Real paint is there already, so what is bright counts as unknown, except:

- What is smeared away from the camera stands upright and can't be paint.
- `paint-reviewed.json` of a [drive](training.md) says what is paint and what isn't in some views.
- `--teacher MODEL` adds what an earlier model sees in all others. Review first: a teacher passes on its mistakes.

`paint.json` has hand-labelled views from the test stretches. Both files are in metres to the right and ahead of the camera, see [paint_labels.rs](../src/paint_labels.rs). `evaluate-paint` compares, and `--draw` helps to find views worth a review.

## Results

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

The number of lanes beside the car, against `lanes` in OpenStreetMap, at every frame. Before and after the training with the new drives:

| | Frames | Right | Off by one at most |
| --- | --- | --- | --- |
| Second drive, motorway with 3 | 3830 | 67 → 72 % | 97 → 97 % |
| Second drive, main road with 2 | 323 | 43 → 55 % | 80 → 86 % |
| Long drive, motorway with 2 | 2384 | 62 → 64 % | 97 → 98 % |
| Long drive, motorway with 3 | 559 | 26 → 27 % | 71 → 74 % |
| Long drive, main road with 2 | 283 | 68 → 74 % | 91 → 94 % |
| Night, main road with 2 | 158 | 45 → 34 % | 91 → 94 % |
| First drive, motorway with 3, into a low sun | 1111 | 8 → 14 % | 36 → 36 % |

These are whole drives, so most of the frames are near ones used in training. The older model had never seen the long drive and the night.

At night the edge of the road is often missing now. In the city there are too few frames to tell, and mostly no lanes at all. Into the low sun the paint can hardly be told from the glare. [lanes.rs](../src/lanes.rs) looks again for bits of paint in a row where it has few clear lines, but the network has to see more of it first. The rules for lanes were tried out on the first two drives.

Known flaws:

- Plants on traffic islands still pass for paint now and then, mostly next to a crossing.
- The test has just one stop line and one arrow, and no give-way lines, so nobody knows how good these are. Double bars that slow drivers down pass for stop lines, and the teeth of a speed bump for a zebra crossing.
- Worn crossings are missed: of 19 mapped ones with stripes in the photos, `marking` has [16](osm.md). Some of them are in reviewed views.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
