# Training the sign finder

A [network of our own](../src/model.rs) marks the middle of each sign and its size. [follow.rs](../src/follow.rs) then keeps what stands still while the car moves.

Everything about a drive is in one folder, for example `data/drive1`:

| File | |
| --- | --- |
| `video.mp4` | |
| `labels.json` | [Test stretches](labels.md) and their signs. Training stays 15 s away from them |
| `truth.geojson` | The same signs on the map, from `locate` |
| `boxes.json` | All that a model saw, from `detect --boxes` |
| `reviewed.json` | Which of these are signs, in the format of the labels without `stretches`. The class is `sign`, `none` for a look-alike or the back of a sign, or `unsure` |

1. `train MODEL DRIVE...` pastes [sign graphics](../assets/signs), made-up signs and direction boards into the frames. `--preview FOLDER` shows such pictures.
2. `detect --boxes` runs the model over the drives.
3. Review the finds outside the test stretches. Motion alone can't decide this: reflectors and trees stand still too.
4. `train --from MODEL` goes on with those.

For a new drive, choose and label a test stretch before a model sees it.

## Results

On the test stretches of the first drive, 46 signs with a place on the map:

| | Located | False | Median error |
| --- | --- | --- | --- |
| Made-up signs only, 25 min | 20 | 56 | 2.3 m |
| + 25 real signs and 192 look-alikes, 30 min | 21 | 31 | 2.2 m |
| + 63 real signs and 307 look-alikes, 90 min more | 23 | 32 | 1.5 m |
| Second drive too: 211 real signs and 560 look-alikes, 90 min more | 24 | 22 | 1.3 m |
| Perfect boxes, for comparison | 43 | 1 | |

Of the 182 labelled boxes, the four models find 87, 103, 115 and 108 at a score of 0.3, and 50, 60, 74 and 76 at 0.5.

A village on the second drive has 18 more signs. The third model had never seen that drive.

| Score at least 0.5, both drives, 64 signs | Located | False |
| --- | --- | --- |
| Third model | 29 | 29 |
| Fourth model | 30 | 16 |

A few signs more or less on the map are within chance: the test sets are small. More pictures now mostly remove false finds. To find more signs, the network has to change.
