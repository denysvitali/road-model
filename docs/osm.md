# Roads from OpenStreetMap

```sh
mise exec -- cargo run --release -- roads drive.mp4 roads.json nord-est-latest.osm.pbf
mise exec -- cargo run --release -- attach drive.mp4 roads.json signs.geojson signs-on-roads.geojson
```

Take the extract of a whole region, for example from [Geofabrik](https://download.geofabrik.de). Asking a map server for the area would tell it where the car went.

[route.rs](../src/route.rs) finds the road the car was on, and [attach.rs](../src/attach.rs) adds to each sign and marking:

| Property | |
| --- | --- |
| `osm_way`, `osm_highway`, `osm_name` | The road |
| `osm_direction` | `forward` if it is for traffic along the way as mapped, or `backward` |
| `right_of_road_m` | Metres to the right of the mapped line, seen by the driver |
| `along_way_m` | Metres from the first node of the way |
| `unlikely` | Such a marking makes no sense on such a road |

Nothing is written to OpenStreetMap.

## What the map says about us

- Crossings that OSM has as well are 2.4 m apart (median of 15). This includes the error of GPS and of the map.
- Of 27 mapped crossings that the car drove over, 14 are among our zebras.
- 43 of 80 zebras are on motorways and ramps, so they are mistakes. `unlikely` marks them.
- Speed signs often differ from `maxspeed` for good reasons: they are for a ramp, for lorries, for fog or for roadworks. Don't take one for a mistake of the map without looking.

Map data © OpenStreetMap contributors, ODbL. What is made from it is under the same licence when published.
