# Training the sign finder

A [network of our own](../src/model.rs) marks the middle of each sign and its size. [follow.rs](../src/follow.rs) then keeps what stands still while the car moves.

1. `train` pastes [sign graphics](../assets/signs), made-up signs and direction boards into frames away from the [test stretches](labels.md). `--preview FOLDER` shows such pictures.
2. `detect --boxes data/boxes.json` runs the result over the whole drive.
3. Review the finds outside the test stretches and write them to `data/training.json`, in the format of the [labels](labels.md) without `stretches`. The class is `sign`, `none` for a look-alike or `unsure`. Motion alone can't decide this: reflectors and trees stand still too.
4. `train --from MODEL --reviewed data/training.json --boxes data/boxes.json` goes on with those.

## Results

On the test stretches, 46 signs with a place on the map:

| | Located | False | Median error |
| --- | --- | --- | --- |
| Made-up signs only, 25 min | 20 | 56 | 2.3 m |
| + 25 real signs and 192 look-alikes, 30 min | 21 | 31 | 2.2 m |
| + 63 real signs and 307 look-alikes, 90 min more | 23 | 32 | 1.5 m |
| Perfect boxes, for comparison | 43 | 1 | |

Of the 182 labelled boxes, the three models find 87, 103 and 115 at a score of 0.3, and 50, 60 and 74 at 0.5. A few signs more or less on the map are within chance: the test set is small.
