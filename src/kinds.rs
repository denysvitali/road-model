//! What a sign says. Names follow OpenStreetMap where it has one.

/// Append only: models know them by position.
pub const KINDS: [&str; 66] = [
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
];

/// Position in [`KINDS`].
pub type Kind = usize;

pub fn find(name: &str) -> Option<Kind> {
    KINDS.iter().position(|kind| *kind == name)
}

/// Usual height in metres and the noise of its logarithm, for signs that come in standard sizes.
/// Most are 60 or 90 cm wide.
pub fn height(kind: Kind) -> Option<(f64, f64)> {
    match KINDS[kind] {
        name if name.starts_with("warning:") => Some((0.80, 0.22)),
        name if name.starts_with("maxspeed:") || ROUND.contains(&name) => Some((0.75, 0.22)),
        "crossing" | "stop" => Some((0.75, 0.22)),
        _ => None,
    }
}

const ROUND: [&str; 14] = [
    "ahead_only",
    "foot_and_cycleway",
    "footway",
    "keep_left",
    "keep_right",
    "left_only",
    "no_overtaking",
    "no_overtaking:hgv",
    "no_parking",
    "no_stopping",
    "pass_either_side",
    "right_only",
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
