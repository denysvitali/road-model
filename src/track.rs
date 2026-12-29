//! Where the car was at each frame.
//!
//! GPS is updated at about 10 Hz, so at 130 km/h a frame's position is up to 3.6 m old.
//! Speed is current. Heading is late by a constant time, which we undo. We integrate those, then add a slowly changing offset
//! that keeps the result on the GPS track.

use crate::telemetry::Telemetry;

/// How late the heading is, seconds. With this, headings in bends agree best with the way the
/// GPS moves, and sight lines to signs with each other.
const HEADING_DELAY: f64 = 0.57;
/// GPS noise from one frame to the next, metres.
const GPS_STD: f64 = 1.5;
/// GPS that is further off than this counts less: it can freeze for a frame.
const OUTLIER: f64 = 3.0 * GPS_STD;
/// Drift of the integrated path per metre driven.
const DRIFT: f64 = 0.01;
/// Extra drift per second between frames, metres. Matters when frames are far apart.
const DRIFT_PER_SECOND: f64 = 0.05;
/// Drift per metre and radian turned: we don't know where between two frames the turn was.
const DRIFT_IN_TURN: f64 = 0.1;
/// Beyond this gap, speed and heading in between are unknown: start again from GPS.
const MAX_GAP: f64 = 3.0;

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    /// Seconds since the start of the video.
    pub time: f64,
    pub unix: Option<f64>,
    pub latitude: f64,
    pub longitude: f64,
    /// Clockwise from north, corrected for its delay.
    pub heading_deg: f64,
    pub telemetry: Telemetry,
}

/// Metres east and north of an origin. Good to a few centimetres within some kilometres.
#[derive(Clone, Copy, Debug)]
pub struct LocalFrame {
    latitude: f64,
    longitude: f64,
    metres_per_degree: [f64; 2],
}

impl LocalFrame {
    pub fn new(latitude: f64, longitude: f64) -> Self {
        // Radii of curvature of the WGS84 ellipsoid.
        const A: f64 = 6_378_137.0;
        const E2: f64 = 0.006_694_379_990_14;
        let (sin, cos) = latitude.to_radians().sin_cos();
        let w = (1.0 - E2 * sin * sin).sqrt();
        let metres_per_degree = [(A / w * cos).to_radians(), (A * (1.0 - E2) / w.powi(3)).to_radians()];
        Self { latitude, longitude, metres_per_degree }
    }

    pub fn to_local(self, latitude: f64, longitude: f64) -> [f64; 2] {
        [
            (longitude - self.longitude) * self.metres_per_degree[0],
            (latitude - self.latitude) * self.metres_per_degree[1],
        ]
    }

    /// Latitude and longitude.
    pub fn to_global(self, [east, north]: [f64; 2]) -> (f64, f64) {
        (self.latitude + north / self.metres_per_degree[1], self.longitude + east / self.metres_per_degree[0])
    }
}

pub struct Raw {
    pub time: f64,
    pub unix: Option<f64>,
    pub telemetry: Telemetry,
}

pub fn smooth(raw: &[Raw]) -> Vec<Pose> {
    raw.chunk_by(|a, b| (0.0..=MAX_GAP).contains(&(b.time - a.time))).flat_map(smooth_run).collect()
}

/// Degrees from one heading to another, the short way round.
fn turn(from: f64, to: f64) -> f64 {
    (to - from + 180.0).rem_euclid(360.0) - 180.0
}

/// The heading at each frame, read from the telemetry that arrives [`HEADING_DELAY`] later.
fn headings(raw: &[Raw]) -> Vec<f64> {
    raw.iter()
        .map(|r| {
            let time = r.time + HEADING_DELAY;
            let next = raw.partition_point(|r| r.time <= time);
            // Past the end the last turn goes on.
            let next = next.min(raw.len() - 1);
            let Some(before) = next.checked_sub(1) else { return r.telemetry.heading_deg };
            let (a, b) = (&raw[before], &raw[next]);
            let share = (time - a.time) / (b.time - a.time).max(1e-3);
            let from = a.telemetry.heading_deg;
            (from + turn(from, b.telemetry.heading_deg) * share.min(2.0)).rem_euclid(360.0)
        })
        .collect()
}

fn smooth_run(raw: &[Raw]) -> Vec<Pose> {
    let headings = headings(raw);
    // Each step is measured in a frame at its start, so long drives stay accurate.
    let steps: Vec<_> = raw
        .windows(2)
        .zip(headings.windows(2))
        .map(|(w, heading)| {
            let (a, b) = (&w[0].telemetry, &w[1].telemetry);
            let dt = w[1].time - w[0].time;
            let distance = (a.speed_mps + b.speed_mps) / 2.0 * dt;
            let turn = turn(heading[0], heading[1]);
            let (sin, cos) = (heading[0] + turn / 2.0).to_radians().sin_cos();
            // The straight line between the ends of the arc.
            let half = turn.to_radians() / 2.0;
            let chord = if half.abs() > 1e-6 { distance * half.sin() / half } else { distance };
            let gps = LocalFrame::new(a.latitude, a.longitude).to_local(b.latitude, b.longitude);
            let drift = (DRIFT * distance).powi(2)
                + (DRIFT_PER_SECOND * dt).powi(2)
                + (DRIFT_IN_TURN * distance * 2.0 * half).powi(2);
            ([gps[0] - chord * sin, gps[1] - chord * cos], drift)
        })
        .collect();

    // GPS minus integrated path, then its smoothed version (Kalman forwards, RTS backwards).
    let mut offsets = vec![[0.0; 2]];
    for (step, _) in &steps {
        let last = offsets[offsets.len() - 1];
        offsets.push([last[0] + step[0], last[1] + step[1]]);
    }
    let noise = GPS_STD * GPS_STD;
    let mut state = vec![(offsets[0], noise)];
    for (offset, (_, drift)) in offsets[1..].iter().zip(&steps) {
        let (x, p) = state[state.len() - 1];
        let p = p + drift;
        let error = [0, 1].map(|i| offset[i] - x[i]);
        let excess = (error[0].hypot(error[1]) / OUTLIER).max(1.0);
        let gain = p / (p + noise * excess.powi(2));
        state.push(([0, 1].map(|i| x[i] + gain * error[i]), p * (1.0 - gain)));
    }
    let mut smoothed = state[state.len() - 1].0;
    let mut poses = Vec::with_capacity(raw.len());
    for i in (0..raw.len()).rev() {
        if let Some((_, drift)) = steps.get(i) {
            let (x, p) = state[i];
            let gain = p / (p + drift);
            smoothed = [0, 1].map(|k| x[k] + gain * (smoothed[k] - x[k]));
        }
        let Raw { time, unix, telemetry } = raw[i];
        let shift = [0, 1].map(|k| smoothed[k] - offsets[i][k]);
        let (latitude, longitude) = LocalFrame::new(telemetry.latitude, telemetry.longitude).to_global(shift);
        poses.push(Pose { time, unix, latitude, longitude, heading_deg: headings[i], telemetry });
    }
    poses.reverse();
    poses
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: (f64, f64) = (46.0, 9.0);

    /// Metres east at each frame of a drive at 36 m/s, given the age of each GPS fix.
    fn drive(gps_age: impl Fn(i32) -> f64) -> Vec<f64> {
        let frame = LocalFrame::new(FRAME.0, FRAME.1);
        let raw: Vec<_> = (0..200)
            .map(|i| {
                let time = f64::from(i) * 0.5;
                let (latitude, longitude) = frame.to_global([36.0 * (time - gps_age(i)), 0.0]);
                let telemetry =
                    Telemetry { speed_mps: 36.0, heading_deg: 90.0, latitude, longitude, ..Default::default() };
                Raw { time, unix: None, telemetry }
            })
            .collect();
        smooth(&raw).iter().map(|p| frame.to_local(p.latitude, p.longitude)[0]).collect()
    }

    #[test]
    fn removes_stale_gps_jumps() {
        let east = drive(|i| if i % 2 == 0 { 0.0 } else { 0.1 });
        assert_eq!(east.len(), 200);
        for step in east.windows(2).map(|w| w[1] - w[0]) {
            assert!((step - 18.0).abs() < 0.5, "step of {step} m");
        }
    }

    #[test]
    fn a_frozen_fix_barely_moves_the_track() {
        let east = drive(|i| if i == 100 { 0.8 } else { 0.0 });
        for (i, east) in east.iter().enumerate() {
            let error = east - 18.0 * i as f64;
            assert!(error.abs() < 0.3, "{error} m off at frame {i}");
        }
    }

    /// Frames 2 s apart on a circle of 30 m radius, with exact GPS.
    #[test]
    fn follows_a_tight_curve() {
        let frame = LocalFrame::new(FRAME.0, FRAME.1);
        let truth = |i: i32| {
            let angle = f64::from(i) * 2.0 * 12.0 / 30.0;
            (angle, [30.0 * (1.0 - angle.cos()), 30.0 * angle.sin()])
        };
        let raw: Vec<_> = (0..20)
            .map(|i| {
                let (angle, at) = truth(i);
                let (latitude, longitude) = frame.to_global(at);
                let late = angle - HEADING_DELAY * 12.0 / 30.0;
                let heading_deg = late.to_degrees().rem_euclid(360.0);
                let telemetry = Telemetry { speed_mps: 12.0, heading_deg, latitude, longitude, ..Default::default() };
                Raw { time: f64::from(i) * 2.0, unix: None, telemetry }
            })
            .collect();
        for (i, pose) in smooth(&raw).iter().enumerate() {
            let [east, north] = frame.to_local(pose.latitude, pose.longitude);
            let (_, at) = truth(i as i32);
            let error = (east - at[0]).hypot(north - at[1]);
            assert!(error < 0.1, "{error} m off at frame {i}");
        }
    }

    #[test]
    fn local_frame_round_trips() {
        let frame = LocalFrame::new(FRAME.0, FRAME.1);
        let (latitude, longitude) = frame.to_global([120.0, -45.0]);
        let [east, north] = frame.to_local(latitude, longitude);
        assert!((east - 120.0).abs() < 1e-6 && (north + 45.0).abs() < 1e-6);
        // One minute of latitude is a nautical mile.
        assert!((frame.to_local(46.0 + 1.0 / 60.0, 9.0)[1] - 1852.0).abs() < 3.0);
    }
}
