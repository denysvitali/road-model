# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 12.8 m wide and from 5.2 m, where the bonnet ends, to 27.6 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map, and [lanes.rs](../src/lanes.rs) follows lines along the car's way.

The output has two layers, told apart by `kind`:

- `paint`: every piece of paint seen, with its exact outline. Only specks under 0.06 m² are left out.
- `marking`: what the paint amounts to. Lines, solid or dashed with their spacing, whole crossings and hatched areas. Classes have the names of `Marking` in fsdviz.

The network learns from [made-up markings](../src/roadwork.rs) on real roads, half of them with made-up strips of light and shadow. Real paint is there already, so what is bright counts as unknown, except:

- What is smeared away from the camera stands upright and can't be paint.
- `paint-reviewed.json` of a [drive](training.md) says what is paint and what isn't in some views.
- `--teacher MODEL` adds what an earlier model sees in all others. Review first: a teacher passes on its mistakes.

`paint.json` has hand-labelled views from the test stretches. Both files are in metres to the right and ahead of the camera, see [paint_labels.rs](../src/paint_labels.rs). `evaluate-paint` compares, and `--draw` helps to find views worth a review.

## Results

19 views with 98 markings, sides of the road included. Paint counts as found within 15 cm. "Any" is paint of whatever class.

| | First drive, found | right | Village on the second drive, found | right |
| --- | --- | --- | --- | --- |
| Any | 94 % | 89 % | 93 % | 88 % |
| Lines | 93 % | 88 % | 92 % | 90 % |
| Zebra | 100 % | 67 % | 94 % | 75 % |
| Hatched areas | 100 % | 95 % | 100 % | 92 % |
| Stop | 44 % | 100 % | | |

How "any" got there:

| | First drive, found | right | Village, found | right |
| --- | --- | --- | --- | --- |
| Made-up paint, with its own finds as teacher | 95 % | 83 % | 92 % | 71 % |
| + 132 reviewed views, no teacher, 40 min | 92 % | 89 % | 92 % | 83 % |
| + 63 reviewed views from towns, then as its own teacher, 50 min | 94 % | 89 % | 93 % | 88 % |

Hatched areas are mostly labelled as boxes, which count as found once a tenth is painted. Their numbers flatter.

Independent check: dashes on Italian motorways are 12.00 m apart. Of 735 dashed motorway lines over 60 m, 79 % measure 11 to 13 m, with a median of 11.75 m over all.

Known flaws:

- Plants on traffic islands still pass for paint now and then, mostly next to a crossing.
- The test has just two pieces of one stop line, and no arrows or give-way lines, so nobody knows how good these are.
- Worn crossings are missed: of 19 mapped ones with stripes in the photos, `marking` has [16](osm.md). Some of them are in reviewed views.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
