# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 12.8 m wide and from 6.8 to 26 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map and makes shapes: a line with its width, or an outline. Classes have the names of `Marking` in fsdviz.

The network learns from [made-up markings](../src/roadwork.rs) on real roads. Real paint is there already, so what is bright counts as unknown, except what is smeared away from the camera: that stands upright and can't be paint.

`paint.json` of a [drive](training.md) has hand-labelled views from its test stretches, in metres to the right and ahead of the camera. `evaluate-paint` compares.

Half of the pictures also get made-up strips of light and shadow, which are no paint.

## Results

18 views with 81 markings. Paint counts as found within 15 cm.

| | First drive, found | right | Village on the second drive, found | right |
| --- | --- | --- | --- | --- |
| Lines | 87 % | 82 % | 85 % | 79 % |
| Zebra | 100 % | 65 % | 91 % | 96 % |
| Hatched areas | 79 % | 94 % | | 0 % |

Independent check: dashes on Italian motorways are 12.00 m apart. On the maps they are 12.02 m apart on the first drive and 11.90 m on the second (medians of 543 and 2,503).

Known flaws:

- Shadows of trees pass for hatched areas, and the car in front for arrows. Stop and give-way lines hardly ever show up in the test, so nobody knows how good they are.
- One in three lines on the maps is shorter than 1.5 m: pieces of broken lines, and dirt.
- Hills and crests shift what is far ahead, because the road is taken to be flat.
