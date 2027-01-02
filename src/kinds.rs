//! What a sign says. Names follow OpenStreetMap where it has one.

/// Append only: models know them by position.
pub const KINDS: [&str; 81] = [
    "ahead_only",
    "ahead_only:hgv",
    "bridge_number",
    "bus_lane",
    "bus_stop",
    "city_limit",
    "city_limit:end",
    "crossing",
    "curve_marker",
    "direction",
    "emergency_bay",
    "foot_and_cycleway",
    "footway",
    "keep_left",
    "keep_right",
    "km_marker",
    "lanes",
    "left_only",
    "maxspeed:10",
    "maxspeed:20",
    "maxspeed:30",
    "maxspeed:40",
    "maxspeed:50",
    "maxspeed:60",
    "maxspeed:70",
    "maxspeed:80",
    "maxspeed:90",
    "maxspeed:100",
    "maxspeed:110",
    "maxspeed:130",
    "motorroad_end",
    "motorway",
    "no_entry",
    "no_overtaking",
    "no_overtaking:hgv",
    "no_parking",
    "no_stopping",
    "no_vehicles",
    "no_vehicles:hgv",
    "oneway",
    "parking",
    "pass_either_side",
    "priority_road",
    "right_only",
    "roundabout",
    "services",
    "sos",
    "stop",
    "tunnel",
    "turn_left",
    "turn_right",
    "warning:animals",
    "warning:bump",
    "warning:crossing",
    "warning:curve",
    "warning:dip",
    "warning:double_bend",
    "warning:junction",
    "warning:merge",
    "warning:other",
    "warning:road_narrows",
    "warning:roadworks",
    "warning:roundabout",
    "warning:slippery",
    "warning:traffic_signals",
    "yield",
    "ahead_or_right",
    "ahead_or_left",
    "left_or_right",
    "cycleway",
    "no_left_turn",
    "no_right_turn",
    "min_distance",
    "max_weight",
    "max_height",
    "motorway_end",
    "priority_road:end",
    "footway:end",
    "warning:snow",
    "warning:children",
    "warning:falling_rocks",
];

/// Position in [`KINDS`].
pub type Kind = usize;

pub fn find(name: &str) -> Option<Kind> {
    KINDS.iter().position(|kind| *kind == name)
}

/// Whether the sign has a fixed physical aspect ratio (circle, triangle, octagon, or square
/// crossing), so a narrower detected box reflects oblique viewing rather than a taller sign.
pub fn is_fixed_shape(kind: Option<Kind>) -> bool {
    match kind.map_or("", |kind| KINDS[kind]) {
        name if name.starts_with("warning:") || name.starts_with("maxspeed:") || ROUND.contains(&name) => true,
        "crossing" | "stop" | "yield" => true,
        _ => false,
    }
}

/// Usual height in metres and the noise of its logarithm. Most signs are 60 or 90 cm wide.
pub fn height(kind: Option<Kind>) -> (f64, f64) {
    match kind.map_or("", |kind| KINDS[kind]) {
        name if name.starts_with("warning:") => (0.80, 0.22),
        name if name.starts_with("maxspeed:") || ROUND.contains(&name) => (0.75, 0.22),
        "crossing" | "stop" | "yield" => (0.75, 0.22),
        "curve_marker" | "sos" | "bridge_number" | "priority_road" | "priority_road:end" => (0.70, 0.35),
        // Anything from an arrow at a junction to a board over a motorway.
        "direction" => (1.6, 0.6),
        _ => (0.9, 0.5),
    }
}

const ROUND: [&str; 28] = [
    "ahead_only",
    "ahead_or_left",
    "ahead_or_right",
    "cycleway",
    "foot_and_cycleway",
    "footway",
    "footway:end",
    "keep_left",
    "keep_right",
    "left_only",
    "left_or_right",
    "max_height",
    "max_weight",
    "min_distance",
    "no_entry",
    "no_left_turn",
    "no_overtaking",
    "no_overtaking:hgv",
    "no_parking",
    "no_right_turn",
    "no_stopping",
    "no_vehicles",
    "no_vehicles:hgv",
    "pass_either_side",
    "right_only",
    "roundabout",
    "turn_left",
    "turn_right",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_known() {
        for (i, name) in KINDS.iter().enumerate() {
            assert_eq!(find(name), Some(i));
        }
        assert!(ROUND.iter().all(|name| find(name).is_some()));
    }
}
