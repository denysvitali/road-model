//! Tesla's per-frame telemetry: a protobuf in an H.264 SEI message.
//! Schema: <https://github.com/teslamotors/dashcam/blob/master/dashcam.proto>

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// Counts camera frames, also those left out of the video.
    pub frame: u64,
    pub speed_mps: f64,
    pub steering_deg: f64,
    pub latitude: f64,
    pub longitude: f64,
    /// Clockwise from north.
    pub heading_deg: f64,
}

impl Telemetry {
    /// From one NAL unit. `None` if it holds no telemetry or no GPS fix.
    pub fn from_nal(nal: &[u8]) -> Option<Self> {
        const SEI: u8 = 6;
        const USER_DATA: u8 = 5;
        if nal.first()? & 0x1f != SEI || *nal.get(1)? != USER_DATA {
            return None;
        }
        let rbsp = unescape(&nal[2..]);
        let mut size = 0;
        let mut at = 0;
        loop {
            let b = *rbsp.get(at)?;
            at += 1;
            size += usize::from(b);
            if b != 255 {
                break;
            }
        }
        // Tesla's marker instead of a UUID: some 'B's and an 'i'.
        let payload = rbsp.get(at..at + size)?;
        let marker = payload.iter().position(|&b| b != b'B')?;
        if marker == 0 || payload[marker] != b'i' {
            return None;
        }
        let t = Self::parse(&payload[marker + 1..])?;
        (t.latitude != 0.0 || t.longitude != 0.0).then_some(t)
    }

    fn parse(mut b: &[u8]) -> Option<Self> {
        let mut t = Self::default();
        while !b.is_empty() {
            let key = varint(&mut b)?;
            let value = match key & 7 {
                0 => Value::Int(varint(&mut b)?),
                1 => Value::Float(f64::from_le_bytes(take(&mut b)?)),
                5 => Value::Float(f64::from(f32::from_le_bytes(take(&mut b)?))),
                2 => {
                    let len = usize::try_from(varint(&mut b)?).ok()?;
                    b = b.get(len..)?;
                    continue;
                }
                _ => return None,
            };
            match (key >> 3, value) {
                (3, Value::Int(v)) => t.frame = v,
                (4, Value::Float(v)) => t.speed_mps = v,
                (6, Value::Float(v)) => t.steering_deg = v,
                (11, Value::Float(v)) => t.latitude = v,
                (12, Value::Float(v)) => t.longitude = v,
                (13, Value::Float(v)) => t.heading_deg = v,
                _ => {}
            }
        }
        [t.speed_mps, t.steering_deg, t.latitude, t.longitude, t.heading_deg].iter().all(|v| v.is_finite()).then_some(t)
    }
}

enum Value {
    Int(u64),
    Float(f64),
}

/// Drops the 3 that H.264 puts behind two zeros to avoid false start codes.
fn unescape(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut zeros = 0;
    for &x in b {
        if zeros >= 2 && x == 3 {
            zeros = 0;
            continue;
        }
        zeros = if x == 0 { zeros + 1 } else { 0 };
        out.push(x);
    }
    out
}

fn varint(b: &mut &[u8]) -> Option<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let [x] = take(b)?;
        value |= u64::from(x & 0x7f) << shift;
        if x < 0x80 {
            return Some(value);
        }
    }
    None
}

fn take<const N: usize>(b: &mut &[u8]) -> Option<[u8; N]> {
    let (head, tail) = b.split_first_chunk::<N>()?;
    *b = tail;
    Some(*head)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nal(latitude: f64) -> Vec<u8> {
        let mut m = vec![0x18, 0xac, 0x02, 0x25];
        m.extend(12.5f32.to_le_bytes());
        for (field, v) in [(11u8, latitude), (12, 8.5), (13, 270.0)] {
            m.push(field << 3 | 1);
            m.extend(v.to_le_bytes());
        }
        let mut nal = vec![6, 5, m.len() as u8 + 4];
        let mut zeros = 0;
        for x in b"BBBi".iter().copied().chain(m) {
            if zeros >= 2 && x <= 3 {
                nal.push(3);
                zeros = 0;
            }
            zeros = if x == 0 { zeros + 1 } else { 0 };
            nal.push(x);
        }
        nal.push(0x80);
        nal
    }

    #[test]
    fn reads_escaped_message() {
        let t = Telemetry::from_nal(&nal(47.5)).unwrap();
        assert_eq!((t.frame, t.speed_mps, t.latitude, t.longitude, t.heading_deg), (300, 12.5, 47.5, 8.5, 270.0));
    }

    #[test]
    fn rejects_other_and_truncated_messages() {
        let good = nal(47.5);
        assert_eq!(Telemetry::from_nal(&good[..20]), None);
        assert_eq!(Telemetry::from_nal(&[6, 5, 3, 1, 2, 3, 0x80]), None);
        assert_eq!(Telemetry::from_nal(&[0x65, 1, 2]), None);
        assert_eq!(Telemetry::from_nal(&nal(f64::NAN)), None);
    }
}
