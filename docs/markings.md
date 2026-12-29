# Road markings

1. [ground.rs](../src/ground.rs) shows the road from above, 12.8 m wide and from 6.8 to 26 m ahead. It takes the road to be flat.
2. [paint.rs](../src/paint.rs) says for each 10 × 20 cm what is painted there.
3. [atlas.rs](../src/atlas.rs) puts the views on one map and makes shapes: a line with its width, or an outline. Classes have the names of `Marking` in fsdviz.

The network learns from [made-up markings](../src/roadwork.rs) on real roads. Real paint is there already, so what is bright counts as unknown, except what is smeared away from the camera: that stands upright and can't be paint.

`paint.json` of a [drive](training.md) has hand-labelled views from its test stretches, in metres to the right and ahead of the camera. `evaluate-paint` compares.

## Results

18 views with 81 markings. Paint counts as found within 15 cm.

| | Lines found | right | Zebra found | right |
| --- | --- | --- | --- | --- |
| First drive | 88 % | 86 % | 100 % | 81 % |
| Village on the second drive | 82 % | 83 % | 81 % | 78 % |

Stop lines, arrows and hatched areas are not usable yet. Sunlit strips between shadows pass for stop lines.
