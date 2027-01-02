# Status and next steps

As of 1 January 2027, with seven development drives, drive 8 only for testing and a ninth drive scored separately.

## Works

- **Signs:** 81 kinds. Of 190 test signs 147 are seen, 124 of the right kind. Of 116 with a known place 94 are located, and 62 finds are false. [Details](docs/training.md)
- Paint F1 is 89.35 % on 41 test views. [Counts from nearby frames](docs/markings.md#counts-from-nearby-frames) raise exact matches from 71.0 to 80.1 % on drives 1–7. [`--image-dashes`](docs/markings.md#dashes-in-the-original-image) reaches 82.1 % and ties the default at 70.5 % on reserved stretches. On [drive 9](docs/markings.md#on-a-new-drive) the estimate got 81.7 %, below the 89.1 % for always guessing two.
- **Roads:** signs and markings are matched to [OSM roads](docs/osm.md).
- The [3D comparison](README.md#compare-the-photo-and-the-3d-scene) reconstructs vehicles, posts, walls, guardrails, curbs, sign assemblies and four ground surfaces. Reprojected road IoU was 89.8–93.1% across four held-out sets.
- [Sign depth](docs/depth.md) was checked on 60 of 87 held-out pairs. The learned correction now improves pooled median (6.33 → 5.61 m), mean (8.21 → 7.24 m), and 90th percentile (16.43 → 13.92 m, 38/60 pairs improved) with `--mask`. It stays opt-in.
- The [21-class model](docs/segmentation.md) trained on 51 frames. Across 15 held-out views, mean IoU averaged over four drives rose from 42.2% to 44.8%. Most of the gain was on wet roads.

## Next

- [x] **Tight bends in `lanes.rs`:** fixed out-of-range lateral bin clamping in `tilt()`, lifting drive 4 hairpins (797–845 s) from 28% to 66% raw and 41% to **100% (29/29)** smoothed, and drives 1–7 smoothed default to **80.0%** (reserved 70.5%).
- [ ] Separate ramps and junctions before smoothing lane counts. For 99.9 % exact, at most 10 of 10,908 frames can be wrong. Currently 2,176 are wrong (83 missing). Another 500 positioned frames lack a usable reference.
- [ ] Find fresh development footage of streets with cycle lanes and no centre line. The [rule for short dashes](docs/markings.md#between-cycle-lanes) helped on synthetic roads only. Leave drive 8 for testing.
- [ ] Label paired pole bases to check depth across slopes and occlusions. One post differed by 4.2 m. (Sign depth outliers were reduced on separate dev roads and held-out p90 dropped from 19.35 to 13.92 m.)
- [x] Segmentation: six more views helped sidewalks and parking but hurt signs and bollards — found why on an 11-view internal dev split: fine-tuning the local encoder degraded every dev drive (`-1.47%` avg mIoU), and four new/recreated training SVGs had sign/`Low wall` label errors (now fixed). A frozen-encoder `--continue-head` run improved fixed-divisor (`/21`) mIoU on all four test drives (`37.83%` → `38.93%`) and `Signs` (`50.0%` → `53.6%`), but rare-class false positives (`Pylon`, `Manhole`) and slight bollard/`drive1` drops kept variable-divisor mIoU below `data/segment.model` (`40.89%` vs `42.38%`), so `data/segment.model` stays published. [Details](docs/segmentation.md#why-the-57-view-run-regressed-on-signs-and-bollards)
- [ ] Improve distant signs, bollards and thin poles on fresh training stretches. The compact feature cache holds up to 72 views.
- [ ] Test [independent sightings and occlusion](docs/lane-research.md#3-track-which-observations-support-each-line) on fresh motorway footage. The image check helps with the first two dividers. At the third, nearby asphalt scored as highly as paint. Five-lane counts are still only 9 % exact on drive 1.
- [ ] Check guard rails, cracks and seams on the long drive, where paint precision fell to 75 %.
- [ ] Label signs, paint and surfaces of drive 8, to test the other networks there too
- [ ] Improve city streets and short third lanes on motorways. On drive 4 those motorways now score 57 % raw and 78 % smoothed (up from 46 % and 68 %).
- [ ] Stop and give-way lines, arrows: hardly any in the test views yet
- [ ] Teeth of speed bumps pass for zebra crossings, and double bars that slow drivers down for stop lines
- [x] `compare --signs`: leave out signs with a distance plate below, and [finds that are no signs](docs/osm.md) — added score/height/face-size plausibility checks, warning-stack detection, and image-based white distance-plate filtering (drives 3/5/6/7: 13 → 12; drives 1/2/4: 76 → 61, dropping 11 false positives and 4 advance-warning signs).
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

6. Compare both with `evaluate-paint` and `evaluate-lanes` (`evaluate` and `score` for signs). Check exact counts on the whole drive and on reserved stretches with `evaluate-lanes --smooth --labels data/driveN/labels.json`. Only if the new one is better, replace the old one, update the tables and push.

Before blaming a network for a missing lane, look at the picture: at night the "missing" edge lines were mostly kerbs without paint.
