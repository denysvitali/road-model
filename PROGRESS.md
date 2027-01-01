# Progress

## 1 January 2027 — Faint motorway dashes

[493dfda](https://github.com/denysvitali/road-model/commit/493dfda) added an optional matched filter that looks for pairs of dashes in the original video. It corrected 249 lane counts and lost eight previously correct ones on drives 1–7, a net gain of **241 frames**.

| Exact lane counts | Default | With `--image-dashes` |
| --- | ---: | ---: |
| Drives 1–7, 10,908 scored frames | 79.1% | **81.3%** |
| Drive 1, two-lane motorway | 53% | **71%** |
| Drive 1, three-lane motorway | 69% | **82%** |
| Drive 1, four-lane motorway | 7% | 8% |
| Drive 1, five-lane motorway | 9% | 9% |
| Reserved stretches, 370 frames | 70.3% | 70.3% |
| Drive 8, 225 frames | 50.2% | 50.2% |
| Drive 9, 229 frames | 81.7% | 81.7% |

The filter stays opt-in. It needs another video pass and showed no gain on reserved stretches or drives 8 and 9. At the third divider, nearby asphalt scored as highly as paint, so the filter checks only the first two dividers on each side.

The goal is **99.9% exact counts on all frames**. That allows ten errors on the 10,908 scored frames. The filter made 2,043 errors, including 85 missing predictions. Another 500 positioned frames lacked a usable reference.

Paint F1 held at 89.35%. Formatting, Clippy, all 98 tests and [CI](https://github.com/denysvitali/road-model/actions/runs/53158398626) passed.

Next, test whether tracking lanes behind vehicles and distinguishing exits from lane changes can reduce errors. See the [experiment results](docs/markings.md#dashes-in-the-original-image), [research plan](docs/lane-research.md) and [open tasks](TODO.md).
