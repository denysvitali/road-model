//! Roads near a drive, from an OpenStreetMap extract on this machine. A map server would learn
//! where the car went.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use osmpbf::{Element, ElementReader};
use serde::{Deserialize, Serialize};

use crate::track::Pose;

/// Roads that cars use.
const DRIVABLE: [&str; 15] = [
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "busway",
];
/// Side of a cell of the area to keep, degrees. Every place within one cell of the drive counts.
const CELL: f64 = 0.004;

type Tags = BTreeMap<String, String>;

#[derive(Serialize, Deserialize)]
pub struct Roads {
    pub ways: Vec<Way>,
    /// Signs, crossings and the like that mappers have placed.
    pub points: Vec<Place>,
}

#[derive(Serialize, Deserialize)]
pub struct Way {
    pub id: i64,
    pub tags: Tags,
    pub nodes: Vec<i64>,
    /// Latitude and longitude of each node.
    pub line: Vec<(f64, f64)>,
}

#[derive(Serialize, Deserialize)]
pub struct Place {
    pub id: i64,
    pub tags: Tags,
    pub at: (f64, f64),
    /// It is the middle of a way: a path over the road.
    #[serde(default)]
    pub way: bool,
}

impl Place {
    pub fn is_crossing(&self) -> bool {
        self.way || self.tags.get("highway").is_some_and(|v| v == "crossing")
    }

    /// Whether it should be painted, as far as the map tells.
    pub fn has_markings(&self) -> bool {
        let is = |key: &str, values: &[&str]| self.tags.get(key).is_some_and(|v| values.contains(&v.as_str()));
        !is("crossing", &["unmarked", "no", "informal"]) && !is("crossing:markings", &["no"])
    }
}

impl Way {
    pub fn tag(&self, key: &str) -> Option<&str> {
        self.tags.get(key).map(String::as_str)
    }

    /// Which way traffic goes: 1 along the line, -1 against it, 0 both.
    pub fn oneway(&self) -> i32 {
        match self.tag("oneway") {
            Some("yes" | "true" | "1") => 1,
            Some("-1" | "reverse") => -1,
            Some("no") => 0,
            _ if self.tag("junction") == Some("roundabout") || self.tag("highway") == Some("motorway") => 1,
            _ => 0,
        }
    }
}

fn cell(latitude: f64, longitude: f64) -> (i32, i32) {
    ((latitude / CELL).floor() as i32, (longitude / CELL).floor() as i32)
}

fn is_marker(key: &str, value: &str) -> bool {
    key == "traffic_sign"
        || key == "highway" && matches!(value, "crossing" | "stop" | "give_way" | "traffic_signals" | "traffic_sign")
}

impl Roads {
    pub fn extract(files: &[impl AsRef<Path>], poses: &[Pose]) -> Result<Self> {
        let mut area = HashSet::new();
        for pose in poses {
            let (y, x) = cell(pose.latitude, pose.longitude);
            area.extend((-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (y + dy, x + dx))));
        }
        let mut roads = Self { ways: Vec::new(), points: Vec::new() };
        let mut seen = HashSet::new();
        for file in files {
            roads.read(file.as_ref(), &area, &mut seen)?;
        }
        ensure!(!roads.ways.is_empty(), "no roads near the drive: is this the right region?");
        Ok(roads)
    }

    fn read(&mut self, path: &Path, area: &HashSet<(i32, i32)>, seen: &mut HashSet<i64>) -> Result<()> {
        let reader = ElementReader::from_path(path).with_context(|| format!("read {}", path.display()))?;
        // Extracts have all nodes before the ways that use them.
        let mut nodes: HashMap<i64, (f64, f64)> = HashMap::new();
        let mut node = |id: i64, at: (f64, f64), tags: &mut dyn Iterator<Item = (&str, &str)>| {
            if !area.contains(&cell(at.0, at.1)) {
                return;
            }
            nodes.insert(id, at);
            let tags: Tags = tags.map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
            if tags.iter().any(|(k, v)| is_marker(k, v)) && seen.insert(id) {
                self.points.push(Place { id, tags, at, way: false });
            }
        };
        let mut ways = Vec::new();
        let mut paths = Vec::new();
        reader.for_each(|element| match element {
            Element::Node(n) => node(n.id(), (n.lat(), n.lon()), &mut n.tags()),
            Element::DenseNode(n) => node(n.id(), (n.lat(), n.lon()), &mut n.tags()),
            Element::Way(way) => {
                let drivable = way.tags().any(|(k, v)| k == "highway" && DRIVABLE.contains(&v));
                if drivable && way.tags().all(|(k, v)| (k, v) != ("area", "yes")) {
                    let tags: Tags = way.tags().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
                    ways.push((way.id(), tags, way.refs().collect::<Vec<_>>()));
                }
                if way.tags().any(|(k, v)| v == "crossing" && matches!(k, "footway" | "cycleway" | "path")) {
                    let tags: Tags = way.tags().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
                    paths.push((way.id(), tags, way.refs().collect::<Vec<_>>()));
                }
            }
            Element::Relation(_) => {}
        })?;
        for (id, tags, refs) in ways {
            // The parts of the way inside the area.
            for part in refs.split(|node| !nodes.contains_key(node)).filter(|part| part.len() > 1) {
                let line = part.iter().map(|node| nodes[node]).collect();
                self.ways.push(Way { id, tags: tags.clone(), nodes: part.to_vec(), line });
            }
        }
        for (id, tags, refs) in paths {
            // Its ends are at the kerbs.
            let ends = (nodes.get(&refs[0]), nodes.get(&refs[refs.len() - 1]));
            if let (Some(a), Some(b)) = ends
                && !self.points.iter().any(|p| p.way && p.id == id)
            {
                self.points.push(Place { id, tags, at: ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0), way: true });
            }
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))
    }
}
