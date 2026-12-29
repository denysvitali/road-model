# Labels

The test set, in `data/labels.json`. It stays private, like the footage.

```json
{
  "stretches": [[48.0, 97.0]],
  "signs": [
    { "id": "stop-a", "class": "stop", "views": [
      { "ms": 48475, "box": [919.9, 408.6, 42.7, 44.5] },
      { "ms": 51475, "box": [1151.9, 289.6, 92.7, 109.1] }
    ] }
  ]
}
```

- **stretches** — from and to, in seconds of video. Label every sign there that a person can read in some frame. A sign counts for the stretch in which it is last seen.
- **views** — `ms` is the name of the saved frame. The box is left, top, width, height in pixels, tight around the sign. Its height matters: how fast a sign grows gives its distance. Leave out views where something covers the top or bottom.
- **class** — after OpenStreetMap where it has a value (`stop`, `maxspeed:30`), otherwise plain words. A condition goes behind a colon (`ahead_only:hgv`).
- Backs of signs, advertising and shop signs are not labelled.

`locate` puts them on the map. Look at signs with a `misfit` above 3: a box is probably wrong. Signs with one view can't be located and don't count.
