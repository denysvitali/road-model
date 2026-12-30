# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 12.8 m wide and from 5.2 m, where the bonnet ends, to 27.6 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map, and [lanes.rs](../src/lanes.rs) follows lines along the car's way.

The output has two layers, told apart by `kind`:

- `paint`: every piece of paint seen, with its exact outline. Only specks under 0.06 m² are left out.
- `marking`: what the paint amounts to. Lines, solid or dashed with their spacing, whole crossings and hatched areas. Classes have the names of `Marking` in fsdviz.

The network learns from [made-up markings](../src/roadwork.rs) on real roads. Real paint is there already, so what is bright counts as unknown, except what is smeared away from the camera: that stands upright and can't be paint. With `--from`, real paint that is bright and that the earlier model recognises is taught as well.

`paint.json` of a [drive](training.md) has hand-labelled views from its test stretches, in metres to the right and ahead of the camera. `evaluate-paint` compares.

Half of the pictures also get made-up strips of light and shadow, which are no paint.

## Results

19 views with 98 markings, sides of the road included. Paint counts as found within 15 cm. "Any" is paint of whatever class.

| | First drive, found | right | Village on the second drive, found | right |
| --- | --- | --- | --- | --- |
| Any | 95 % | 83 % | 92 % | 71 % |
| Lines | 96 % | 79 % | 92 % | 76 % |
| Zebra | 100 % | 69 % | 93 % | 74 % |
| Hatched areas | 100 % | 93 % | 99 % | 47 % |

Hatched areas are mostly labelled as boxes, which count as found once a tenth is painted. Their numbers flatter.

Independent check: dashes on Italian motorways are 12.00 m apart. Of 951 dashed motorway lines over 60 m, 64 % measure 11 to 13 m, with a median of 11.5 m over all.

Known flaws:

- Three in ten painted places in the village are no paint: plants on traffic islands, the car in front, patches of sunlight.
- Pale stripes in full sun are found in part. The two labelled stop lines are missed. Arrows and give-way lines don't occur in the test, so nobody knows how good they are.
- Of 27 crossings in OpenStreetMap that the car drove over, `marking` has 14.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
