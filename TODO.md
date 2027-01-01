# Status and next steps

As of 1 January 2027, with seven drives to develop on, and an eighth only for testing.

## Works

- **Signs:** 81 kinds. Of 190 test signs 147 are seen, 124 of the right kind. Of 116 with a known place 94 are located, and 62 finds are false. [Details](docs/training.md)
- **Paint and lanes:** paint F1 is 89.35 % on 41 test views. Since then training on washed-out views and a rule for roads without edge lines raised the share of frames with the right number of lanes from 63 to 68 % over all drives, and from 29 to 55 % on a motorway with three against the sun. On [a new drive through a city](docs/markings.md#on-a-new-drive) it is just 37 %, and 86 % off by one at most. [Details](docs/markings.md)
- **Roads:** signs and markings are matched to [OSM roads](docs/osm.md).
- The [3D comparison](README.md#compare-the-photo-and-the-3d-scene) reconstructs vehicles, posts, walls, guardrails, curbs, sign assemblies and four ground surfaces. Reprojected road IoU was 89.8–93.1% across four held-out sets.
- [Sign depth](docs/depth.md) was checked on 60 of 87 held-out pairs. The learned correction improved the median but increased the largest errors. It stays opt-in.
- The [21-class model](docs/segmentation.md) trained on 51 frames. Across 15 held-out views, mean IoU averaged over four drives rose from 42.2% to 44.8%. Most of the gain was on wet roads.

## Next

- [ ] **Next: streets with cycle lanes.** Only the edges of the cycle lanes are painted there, often with no line in the middle, so two lanes count as one or none. A lane may be 4.8 m wide at most (`LANE` in [lanes.rs](src/lanes.rs)).
  - Take 5 to 7 m between two lines beside the car, with no line between, for two lanes. Check first how wide such roads are in drives 3, 6 and 7, and that ramps, hidden dashes and motorways against the sun don't match.
  - Add a synthetic test for both cases, then compare `evaluate-lanes` on drives 1 to 7 before and after. Nothing may get worse on motorways.
  - Then run drive 8 once. To beat: 37 % right, 86 % off by one at most. The idea came from that drive, so a gain there flatters a little.
- [ ] Label paired pole bases to check depth across slopes and occlusions. One post differed by 4.2 m. Reduce sign depth outliers on separate development roads.
- [ ] Segmentation: six more views helped sidewalks and parking but hurt signs and bollards, so [the new model isn't in use](docs/segmentation.md#new-labels-for-drives-6-and-7). Find out why on the development views, not the test ones.
- [ ] Improve distant signs, bollards and thin poles on fresh training stretches. The compact feature cache holds up to 72 views.
- [ ] Low sun: motorways with 4 or 5 lanes are still wrong nine times out of ten. Look at how far to the side faint lines are found
- [ ] Lanes beyond a hatched area between the directions are missed, as in hairpins. Paint precision on the long drive fell to 75 %: guard rails, cracks and seams
- [ ] Label signs, paint and surfaces of drive 8, to test the other networks there too
- [ ] City streets, and motorways where a third lane begins or ends (46 %). In the city half of the frames show no lane at all
- [ ] Stop and give-way lines, arrows: hardly any in the test views yet
- [ ] Teeth of speed bumps pass for zebra crossings, and double bars that slow drivers down for stop lines
- [ ] `compare --signs`: leave out signs with a distance plate below, and [finds that are no signs](docs/osm.md)
- [ ] Import into fsdviz

## How to continue

1. `mise install`, then run the checks at the end of [CLAUDE.md](CLAUDE.md). They need no footage.
2. To use the models on a video, run `detect` and `markings` as in the [README](README.md).
3. To train or score, put each video at `data/driveN/video.mp4`. The videos are not in the repo, so ask the owner. The labels are public.
4. Review views as described for [signs](docs/training.md) and [paint](docs/markings.md), never within 15 s of a test stretch.
5. Go on from the current model, into a new file. It takes about an hour, so run one training job at a time within the 3 GB memory budget.

   ```sh
   mise exec -- cargo run --release -- train-paint data/paint-new.model data/drive{1,2,3,4,5} --minutes 60 --from data/paint.model
   ```

6. Compare both with `evaluate-paint` and `evaluate-lanes` (`evaluate` and `score` for signs). Only if the new one is better, replace the old one, update the tables and push.

Before blaming a network for a missing lane, look at the picture: at night the "missing" edge lines were mostly kerbs without paint.
