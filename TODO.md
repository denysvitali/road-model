# Status and next steps

As of 31 December 2026, with seven drives for paint and five for signs.

## Works

- **Signs:** 81 kinds. Of 190 test signs 147 are seen, 124 of the right kind. Of 116 with a known place 94 are located, and 62 finds are false. [Details](docs/training.md)
- **Paint and lanes:** paint F1 rose from 87.84 to 88.45 % on 51 test views. With the previous network the lane count was right 84 % of the time on most motorways and 78 % on main roads at night. [Details](docs/markings.md)
- **Roads:** signs and markings are matched to [OSM roads](docs/osm.md).
- **3D:** compare a photo with the [estimated scene](README.md#compare-the-photo-and-the-3d-scene) in the frame explorer.
- The [21-class segmentation model](docs/segmentation.md) combines DINOv2 with local features learned on 40 frames. Mean IoU reached 42.07% on three public test images and 39.79% and 41.26% on two unseen drives.

## Next

- [ ] Improve thin poles and lamps and test in different light. Stream cached features before training on more than 40 frames. Check pole and barrier depths across frames before using masks in 3D.
- [ ] Low sun: right number of lanes 25 % of the time. Review more views against the sun of drive 1, outside its test stretches, and train the paint network on them
- [ ] A new drive only for testing. The rules for lanes were chosen on the first five drives, so their scores flatter
- [ ] A command that counts lanes against OSM, as in the tables. So far that was a script outside the repo
- [ ] City streets, and motorways where a third lane begins or ends (39 %)
- [ ] Stop and give-way lines, arrows: hardly any in the test views yet
- [ ] Teeth of speed bumps pass for zebra crossings, and double bars that slow drivers down for stop lines
- [ ] Suggest what OSM lacks, for a person to check
- [ ] Import into fsdviz

## How to continue

1. `mise install`, then run the checks at the end of [CLAUDE.md](CLAUDE.md). They need no footage.
2. To use the models on a video, run `detect` and `markings` as in the [README](README.md).
3. To train or score, put each video at `data/driveN/video.mp4`. The videos are not in the repo, so ask the owner. Only the labels of drives 1–5 are public.
4. Review views as described for [signs](docs/training.md) and [paint](docs/markings.md), never within 15 s of a test stretch.
5. Go on from the current model, into a new file. It takes about an hour, and only one training fits into 4 GB of memory:

   ```sh
   mise exec -- cargo run --release -- train-paint data/paint-new.model data/drive{1,2,3,4,5} --minutes 60 --from data/paint.model
   ```

6. Compare both with `evaluate-paint` (`evaluate` and `score` for signs), and look at lanes over whole drives. Only if the new one is better, replace the old one, update the tables and push.

Before blaming a network for a missing lane, look at the picture: at night the "missing" edge lines were mostly kerbs without paint.
