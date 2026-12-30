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

19 views with 98 markings, sides of the road included. Paint counts as found within 15 cm. "Any" is paint of whatever class.

| | First drive, found | right | Village on the second drive, found | right |
| --- | --- | --- | --- | --- |
| Any | 92 % | 89 % | 88 % | 90 % |
| Lines | 92 % | 87 % | 86 % | 92 % |
| Zebra | 100 % | 70 % | 94 % | 81 % |
| Hatched areas | 100 % | 96 % | 91 % | 90 % |
| Stop | 38 % | 100 % | | |

How "any" got there, with a view half as wide:

| | First drive, found | right | Village, found | right |
| --- | --- | --- | --- | --- |
| Made-up paint, with its own finds as teacher | 95 % | 83 % | 92 % | 71 % |
| + 132 reviewed views, no teacher, 40 min | 92 % | 89 % | 92 % | 83 % |
| + 63 reviewed views from towns, then as its own teacher, 50 min | 94 % | 89 % | 93 % | 88 % |

Hatched areas are mostly labelled as boxes, which count as found once a tenth is painted. Their numbers flatter.

Independent check: dashes on Italian motorways are 12.00 m apart. Of 735 dashed motorway lines over 60 m, 79 % measure 11 to 13 m, with a median of 11.75 m over all.

### Lanes

The number of lanes beside the car, against `lanes` in OpenStreetMap, at every frame on motorways with three:

| | Frames | Right | Off by one at most |
| --- | --- | --- | --- |
| Second drive | 3830 | 67 % | 97 % |
| First drive, into a low sun | 1111 | 8 % | 36 % |

Most mistakes on the second drive are one lane too many. On the first one the paint can hardly be told from the glare. [lanes.rs](../src/lanes.rs) looks again for bits of paint in a row where it has few clear lines, which took "off by one" there from 22 % to 36 %, but the network has to see more of it first. Another 50 min of training on the wide view found more paint, but also more that isn't, and fewer right lanes on the second drive (59 %), so that model was dropped. The rules for lanes were tried out on these drives.

Known flaws:

- Plants on traffic islands still pass for paint now and then, mostly next to a crossing.
- The test has just two pieces of one stop line, and no arrows or give-way lines, so nobody knows how good these are.
- Worn crossings are missed: of 19 mapped ones with stripes in the photos, `marking` has [16](osm.md). Some of them are in reviewed views.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
