//! Compares found signs with the truth, on the map.

use std::fmt;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::track::LocalFrame;

/// A found sign farther than this from a true one is a different sign, metres.
const RADIUS: f64 = 8.0;

pub struct MapSign {
    pub class: String,
    pub latitude: f64,
    pub longitude: f64,
    /// When the car last saw it, in seconds of video.
    pub time: f64,
}

/// Signs in GeoJSON written by [`crate::geojson::signs`].
pub fn read_signs(text: &str) -> Result<Vec<MapSign>> {
    let json: Value = serde_json::from_str(text)?;
    let features = json["features"].as_array().context("not a GeoJSON feature collection")?;
    features
        .iter()
        .filter(|f| f["properties"]["kind"] == "sign")
        .map(|f| {
            let number = |v: &Value| v.as_f64().context("sign without position or time");
            Ok(MapSign {
                class: f["properties"]["class"].as_str().context("sign without class")?.to_owned(),
                longitude: number(&f["geometry"]["coordinates"][0])?,
                latitude: number(&f["geometry"]["coordinates"][1])?,
                time: number(&f["properties"]["time_s"])?,
            })
        })
        .collect()
}

#[derive(Debug, PartialEq)]
pub struct Score {
    pub truth: usize,
    pub found: usize,
    /// True signs with a found one nearby, whatever its class.
    pub matched: usize,
    pub right_class: usize,
    /// Of the matched ones, metres, sorted.
    pub errors: Vec<f64>,
}

pub fn score(truth: &[MapSign], found: &[MapSign], stretches: &[[f64; 2]]) -> Result<Score> {
    let inside = |s: &&MapSign| stretches.iter().any(|[from, to]| (*from..*to).contains(&s.time));
    let truth: Vec<_> = truth.iter().filter(inside).collect();
    let found: Vec<_> = found.iter().filter(inside).collect();
    ensure!(!truth.is_empty(), "no true signs in the stretches");

    // Signs share posts, so class decides before distance.
    let mut pairs = Vec::new();
    for (i, t) in truth.iter().enumerate() {
        let frame = LocalFrame::new(t.latitude, t.longitude);
        for (j, f) in found.iter().enumerate() {
            let [east, north] = frame.to_local(f.latitude, f.longitude);
            let error = east.hypot(north);
            if error <= RADIUS {
                pairs.push((t.class != f.class, error, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (mut truth_used, mut found_used) = (vec![false; truth.len()], vec![false; found.len()]);
    let mut score = Score { truth: truth.len(), found: found.len(), matched: 0, right_class: 0, errors: Vec::new() };
    for (wrong_class, error, i, j) in pairs {
        if truth_used[i] || found_used[j] {
            continue;
        }
        (truth_used[i], found_used[j]) = (true, true);
        score.matched += 1;
        score.right_class += usize::from(!wrong_class);
        score.errors.push(error);
    }
    score.errors.sort_by(f64::total_cmp);
    Ok(score)
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
        writeln!(f, "true signs      {}", self.truth)?;
        writeln!(f, "located         {} ({:.0} %)", self.matched, percent(self.matched, self.truth))?;
        writeln!(f, "and class right {} ({:.0} %)", self.right_class, percent(self.right_class, self.truth))?;
        let wrong = self.found - self.matched;
        write!(f, "false signs     {wrong} ({:.0} % of those found)", percent(wrong, self.found))?;
        if let Some(last) = self.errors.len().checked_sub(1) {
            let at = |q: f64| self.errors[(q * last as f64).round() as usize];
            write!(f, "\nposition error  {:.1} m median, {:.1} m at 90 %", at(0.5), at(0.9))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sign(class: &str, east: f64, time: f64) -> MapSign {
        let (latitude, longitude) = LocalFrame::new(46.0, 9.0).to_global([east, 0.0]);
        MapSign { class: class.into(), latitude, longitude, time }
    }

    #[test]
    fn counts_matches_misses_and_false_signs() {
        let truth =
            [sign("stop", 0.0, 1.0), sign("yield", 0.0, 1.0), sign("stop", 100.0, 2.0), sign("stop", 200.0, 99.0)];
        let found = [
            sign("yield", 1.0, 1.0), // The one on the same post with its class, not the nearest.
            sign("stop", 2.0, 1.0),
            sign("stop", 2.5, 1.0),    // Duplicate.
            sign("yield", 103.0, 2.0), // Wrong class.
            sign("stop", 50.0, 1.5),   // Nothing there.
            sign("stop", 200.0, 99.0), // Outside the stretch.
        ];
        let s = score(&truth, &found, &[[0.0, 10.0]]).unwrap();
        assert_eq!((s.truth, s.found, s.matched, s.right_class), (3, 5, 3, 2));
        let rounded: Vec<_> = s.errors.iter().map(|e| (e * 10.0).round() / 10.0).collect();
        assert_eq!(rounded, [1.0, 2.0, 3.0]);
    }
}
