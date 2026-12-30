# Labels

The test set, in `labels.json` of each [drive](training.md). Only that of the first drive is private.

```json
{
  "stretches": [[10.0, 60.0]],
  "signs": [
    { "id": "stop-a", "class": "stop", "views": [
      { "ms": 12000, "box": [800, 420, 30, 30] },
      { "ms": 13000, "box": [900, 380, 60, 60] }
    ] }
  ]
}
```

- **stretches** — from and to, in seconds of video. Label every sign there that a person can read in some frame. A sign counts for the stretch in which it is last seen.
- **views** — `ms` is the name of the saved frame. The box is left, top, width, height in pixels, tight around the sign. Its height matters: how fast a sign grows gives its distance. Leave out views where something covers the top or bottom.
- **class** — after OpenStreetMap where it has a value (`stop`, `maxspeed:30`), otherwise plain words. A condition goes behind a colon (`ahead_only:hgv`).
- Plates below a sign ("100 m") are not part of its box and get no label of their own. The parts of one panel are one box, the same in every view.
- A sign that is never whole in a frame is left out.
- Backs of signs, advertising and shop signs are not labelled.

`locate` puts them on the map. Look at signs with a `misfit` above 2: a box is probably wrong. Signs that can't be located, for example with one view, don't count in the score.
