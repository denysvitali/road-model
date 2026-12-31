# Training

A [network of our own](../src/model.rs) marks the middle of each sign and its size. It may be generous: the [judge](../src/judge.rs), a second small network, looks closely at each find, says what it is or leaves that open, and corrects the box. Then [follow.rs](../src/follow.rs) joins what shows one thing standing still while the car moves. The [kind](../src/kinds.rs) often tells the size of a sign, and that helps to [place](../src/locate.rs) it. A sign that can't be placed, often seen in one frame only, is still in the output with an empty geometry, if it is clear what it says.

Everything about a drive is in one folder, for example `data/drive1`:

| File | |
| --- | --- |
| `video.mp4` | |
| `labels.json` | [Test stretches](labels.md) and their signs. Training stays 15 s away from them |
| `truth.geojson` | The same signs on the map, from `locate` |
| `boxes.json` | All that a model saw, from `detect --boxes` |
| `reviewed.json` | Which of these are signs, in the format of the labels without `stretches`. The class is the kind of sign or just `sign`, `none` for a look-alike or the back of a sign, or `unsure` |
| `paint.json`, `paint-reviewed.json` | The same for [road markings](markings.md): test views, and reviewed ones to learn from |

The labels of the first five drives are in the repo. They need the videos, which are not. What can be shown of the second:

- [`signs`](../data/drive2/signs): 1326 views of signs, cut out and sorted into 49 kinds. The name is the time in the video in ms, and there are often several views of one sign.
- [`pictures`](../data/drive2/pictures): twelve whole pictures, with faces and plates obscured.

1. `train MODEL DRIVE...` pastes [sign graphics](../assets/signs), made-up signs and direction boards into the frames. `--preview FOLDER` shows such pictures.
2. `detect --boxes` runs the model over the drives.
3. Review the finds outside the test stretches. Motion alone can't decide this: reflectors and trees stand still too.
4. `train --from MODEL` goes on with those.
5. `train-judge MODEL DRIVE...` trains the judge on the same review, for about an hour.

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

With the judge, on both drives. The second one's test stretch is a village that no model has seen:

| 64 signs with a place | Located | False | Found, but no place to compare |
| --- | --- | --- | --- |
| Fourth model alone, score 0.5 | 30 | 13 | 3 |
| All its finds, however faint | 43 | | |
| + judge | 35 | 8 | 5 |
| + judge that reads signs, fifth model | 32 | 11 | 12 |

Of these 32, 22 are of the right kind. With the fourth model it is 33 located, 24 right, 11 false. A score of at least 0.9 leaves 29 located and 5 false. A few signs more or less are within chance: the test sets are small.

Since then the judge sees every find, 875 labels were corrected or added, and signs without a place are kept. All 96 labelled signs of both drives, 64 of them with a place:

| | Seen | Of the right kind | Located | False |
| --- | --- | --- | --- | --- |
| Before | 53 | 27 | 37 | 22 |
| New judge, 50 min | 66 | 53 | 47 | 29 |
| + finder after 75 min on the corrected labels | 68 | 53 | 46 | 39 |
| + judge after 50 min on them | 65 | 54 | 49 | 29 |
| + clear signs without a place | 71 | 58 | 49 | 41 |

Take these with a pinch of salt. The mistakes on the test stretches were looked at to find what goes wrong, and the last rule was chosen on them.

Three new drives told more: 2 km of a city centre, 92 km across a border and 6 km at night. Their test stretches were labelled before a model saw them. First the models from above, then after learning from the other parts of these drives, with 941 signs more and 15 new kinds:

| 94 signs, 52 with a place | Seen | Of the right kind | Located | False |
| --- | --- | --- | --- | --- |
| Models that never saw these drives | 68 | 52 | 38 | 36 |
| + judge, 55 min on all five drives | 70 | 66 | 40 | 38 |
| + finder, 75 min | 72 | 67 | 42 | 43 |
| + judge that may say "no kind I know", 25 min | 74 | 65 | 42 | 22 |

By drive, seen before and after: city 20 and 20 of 23, long drive 35 and 39 of 49, night 13 and 15 of 22. On the 96 signs of the first two drives it is 71 and 73 seen, 58 and 59 of the right kind, 49 and 52 located, 41 and 40 false.

Most false ones with a score of at least 0.9 are real signs that the test labels leave out, such as plates: some 17 of 23 on the new drives, before the last step.

Of the 96, the finder has 90 at some score. The rest gets lost later, mostly because a sign is clear in just one frame.

What went wrong on the way:

- Signs that nobody labelled teach the networks to overlook them. Let a new judge search the training stretches for these, and review what it finds.
- A judge that only ever learns kinds gives one to every sign: plates like "2 km" became town signs. Those of no known kind have to teach it to waver.
- The finder's boxes are 17 % off in height. Geometry that expects the care of a person rejects real signs.
- Blurred views from afar must not count as much as clear ones.
- Too many direction boards in training turn every blue sign into one.
