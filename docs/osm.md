# Roads from OpenStreetMap

```sh
mise exec -- cargo run --release -- roads drive.mp4 roads.json nord-est-latest.osm.pbf
mise exec -- cargo run --release -- attach drive.mp4 roads.json signs.geojson signs-on-roads.geojson
mise exec -- cargo run --release -- compare drive.mp4 roads.json markings-on-roads.geojson to-check.geojson --signs signs.geojson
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

[compare.rs](../src/compare.rs) lists zebra crossings and signs to look at, with `class` and `time_s` to find the picture. `difference` is one of:

- `not_in_osm`: a crossing without a mapped one within 15 m. With `--signs` also a stop or give-way sign without a mapped one within 25 m, and a speed limit on a road with no `maxspeed` at all. Limits that differ are not listed. Signs within 30 m of mapped traffic lights are left out: they only count while the lights are off. On drives 3, 5, 6 and 7 this left 13 of 28 suggestions. In the photos 10 of them are signs read right, 3 of those inside garages. The rule was made on these drives. On drives 1, 2 and 4, looked at afterwards, 59 of 76 were read right. Most are give-way signs where a ramp joins a motorway. Five of the 59 announce a junction ahead, with the distance on a plate below, and don't belong where they stand. The rest are lorries, plates, trees and misread numbers.
- `no_paint_seen`: a mapped crossing on the way, but no stripes. They may be worn, hidden by a car, or gone.

Nothing is written to OpenStreetMap. A person has to check each one.

## What the map says about us

- Crossings that OSM has as well are 2.4 m apart (median of 16). This includes the error of GPS and of the map.
- Of 27 mapped crossings along the way, 16 are among ours. The photos of the other 11 show stripes in just 3: two worn, one on a side road.
- We found 20 crossings. In the photos 17 are clearly real, 3 of them missing in OSM. One is mostly hidden by a car, and 2 are letters on the motorway, which `unlikely` marks. Some were in reviewed views, so expect a bit less on a new drive.
- Speed signs often differ from `maxspeed` for good reasons: they are for a ramp, for lorries, for fog or for roadworks. Don't take one for a mistake of the map without looking.

Map data © OpenStreetMap contributors, ODbL. What is made from it is under the same licence when published.
