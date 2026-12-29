//! Reads the video samples of a fragmented MP4 (`moof` + `mdat`), one fragment at a time.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

/// Seconds between the NTP epoch (1900) and the Unix epoch.
const NTP_TO_UNIX: f64 = 2_208_988_800.0;
/// Larger boxes than this are corrupt: a fragment holds seconds of video.
const MAX_BOX: u64 = 256 << 20;

pub struct Sample {
    /// Seconds since the start of the video.
    pub time: f64,
    /// Capture time, where the recorder stored one (`prft`).
    pub unix: Option<f64>,
    /// NAL units, each behind its 4-byte length.
    pub data: Vec<u8>,
}

impl Sample {
    pub fn nals(&self) -> impl Iterator<Item = &[u8]> {
        let mut rest = self.data.as_slice();
        std::iter::from_fn(move || {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let (nal, tail) = tail.split_at_checked(u32::from_be_bytes(*len) as usize)?;
            rest = tail;
            Some(nal)
        })
        .filter(|nal| !nal.is_empty())
    }
}

pub struct Reader {
    file: BufReader<File>,
    timescale: f64,
    /// H.264 parameter sets (SPS, PPS), which the decoder needs first.
    pub parameter_sets: Vec<Vec<u8>>,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut file = BufReader::new(file);
        loop {
            let Some((kind, size)) = header(&mut file)? else {
                bail!("no moov box: not an MP4, or cut short");
            };
            if &kind != b"moov" {
                file.seek_relative(size as i64)?;
                continue;
            }
            let moov = body(&mut file, size)?;
            ensure!(
                find(&moov, &[b"mvex"]).is_some(),
                "not a fragmented MP4. Remux it first: ffmpeg -i IN -c copy -movflags frag_keyframe+empty_moov OUT"
            );
            let video = boxes(&moov)
                .filter(|(kind, _)| *kind == b"trak")
                .find(|(_, trak)| find(trak, &[b"mdia", b"hdlr"]).and_then(|b| b.get(8..12)) == Some(b"vide"))
                .context("no video track")?
                .1;
            let mdhd = find(video, &[b"mdia", b"mdhd"]).context("no mdhd box")?;
            let at = if mdhd.first() == Some(&1) { 20 } else { 12 };
            let timescale = f64::from(u32_at(mdhd, at)?);
            ensure!(timescale > 0.0, "timescale is zero");
            let stsd = find(video, &[b"mdia", b"minf", b"stbl", b"stsd"]).context("no stsd box")?;
            // 8 bytes of table header, then the entry: 8 of box header and 78 fixed.
            let entry = stsd.get(8 + 8 + 78..).context("short stsd box")?;
            let avcc = find(entry, &[b"avcC"]).context("the video isn't H.264")?;
            return Ok(Self { file, timescale, parameter_sets: parameter_sets(avcc)? });
        }
    }

    /// The samples of the next fragment, or `None` at the end.
    pub fn fragment(&mut self) -> Result<Option<Vec<Sample>>> {
        let mut unix = None;
        let mut layout = None;
        loop {
            let Some((kind, size)) = header(&mut self.file)? else {
                return Ok(None);
            };
            match &kind {
                b"prft" => {
                    let b = body(&mut self.file, size)?;
                    let ntp = u64::from(u32_at(&b, 8)?) << 32 | u64::from(u32_at(&b, 12)?);
                    unix = Some(ntp as f64 / 2f64.powi(32) - NTP_TO_UNIX);
                }
                b"moof" => layout = Some(Layout::parse(&body(&mut self.file, size)?)?),
                b"mdat" => {
                    let mdat = body(&mut self.file, size)?;
                    let Some(layout) = layout.take() else { continue };
                    let mut rest = mdat.as_slice();
                    let mut ticks = 0u64;
                    let mut samples = Vec::with_capacity(layout.samples.len());
                    for (duration, size) in layout.samples {
                        let (data, tail) = rest.split_at_checked(size).context("sample exceeds its fragment")?;
                        rest = tail;
                        let offset = ticks as f64 / self.timescale;
                        samples.push(Sample {
                            time: layout.start as f64 / self.timescale + offset,
                            unix: unix.map(|t| t + offset),
                            data: data.to_vec(),
                        });
                        ticks += u64::from(duration);
                    }
                    return Ok(Some(samples));
                }
                _ => self.file.seek_relative(size as i64)?,
            }
        }
    }
}

/// Start time and (duration, size) of each sample in a fragment.
struct Layout {
    start: u64,
    samples: Vec<(u32, usize)>,
}

impl Layout {
    fn parse(moof: &[u8]) -> Result<Self> {
        ensure!(
            boxes(moof).filter(|(kind, _)| *kind == b"traf").count() == 1,
            "fragments with several tracks aren't supported. Keep only the video: ffmpeg -an"
        );
        let traf = find(moof, &[b"traf"]).context("no traf box")?;
        let tfhd = find(traf, &[b"tfhd"]).context("no tfhd box")?;
        let flags = u32_at(tfhd, 0)?;
        let mut at = 8;
        let mut optional = |flag: u32, len: usize| -> Result<Option<u32>> {
            if flags & flag == 0 {
                return Ok(None);
            }
            at += len;
            u32_at(tfhd, at - 4).map(Some)
        };
        optional(0x1, 8)?;
        optional(0x2, 4)?;
        let duration = optional(0x8, 4)?;
        let size = optional(0x10, 4)?;

        let tfdt = find(traf, &[b"tfdt"]).context("no tfdt box")?;
        let start = match tfdt.first() {
            Some(1) => u64::from(u32_at(tfdt, 4)?) << 32 | u64::from(u32_at(tfdt, 8)?),
            _ => u64::from(u32_at(tfdt, 4)?),
        };

        let mut samples = Vec::new();
        for (_, trun) in boxes(traf).filter(|(kind, _)| *kind == b"trun") {
            let flags = u32_at(trun, 0)?;
            let mut at = 8;
            at += if flags & 0x1 != 0 { 4 } else { 0 };
            at += if flags & 0x4 != 0 { 4 } else { 0 };
            for _ in 0..u32_at(trun, 4)? {
                let mut field = |flag: u32| -> Result<Option<u32>> {
                    if flags & flag == 0 {
                        return Ok(None);
                    }
                    at += 4;
                    u32_at(trun, at - 4).map(Some)
                };
                let duration = field(0x100)?.or(duration).unwrap_or(0);
                let size = field(0x200)?.or(size).context("sample without a size")?;
                field(0x400)?;
                field(0x800)?;
                samples.push((duration, size as usize));
            }
        }
        Ok(Self { start, samples })
    }
}

fn parameter_sets(avcc: &[u8]) -> Result<Vec<Vec<u8>>> {
    ensure!(avcc.get(4).is_some_and(|b| b & 3 == 3), "NAL lengths aren't 4 bytes");
    let mut sets = Vec::new();
    let mut at = 5;
    for mask in [0x1f, 0xff] {
        let count = avcc.get(at).context("short avcC box")? & mask;
        at += 1;
        for _ in 0..count {
            let len = avcc.get(at..at + 2).context("short avcC box")?;
            let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
            sets.push(avcc.get(at + 2..at + 2 + len).context("short avcC box")?.to_vec());
            at += 2 + len;
        }
    }
    Ok(sets)
}

/// Type and body size of the next box, or `None` at the end of the file.
fn header(file: &mut (impl Read + Seek)) -> Result<Option<([u8; 4], u64)>> {
    let mut head = [0; 8];
    match file.read_exact(&mut head) {
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        other => other?,
    }
    let kind = [head[4], head[5], head[6], head[7]];
    let size = match u32_at(&head, 0)? {
        0 => {
            let at = file.stream_position()?;
            let end = file.seek(SeekFrom::End(0))?;
            file.seek(SeekFrom::Start(at))?;
            end - at
        }
        1 => {
            let mut long = [0; 8];
            file.read_exact(&mut long)?;
            u64::from_be_bytes(long).checked_sub(16).context("corrupt box size")?
        }
        n => u64::from(n).checked_sub(8).context("corrupt box size")?,
    };
    Ok(Some((kind, size)))
}

fn body(file: &mut impl Read, size: u64) -> Result<Vec<u8>> {
    ensure!(size <= MAX_BOX, "box of {size} bytes is too large");
    let mut b = vec![0; size as usize];
    file.read_exact(&mut b).context("the file is cut short")?;
    Ok(b)
}

fn boxes(mut b: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32_at(b, 0).ok()? as usize;
        let (this, rest) = b.split_at_checked(size)?;
        b = rest;
        Some((this.get(4..8)?.try_into().ok()?, this.get(8..)?))
    })
}

fn find<'a>(b: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(b, |b, want| boxes(b).find(|(kind, _)| kind == want).map(|(_, b)| b))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    let b = b.get(at..at + 4).context("short box")?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_nals_and_stops_at_a_broken_length() {
        let data = vec![0, 0, 0, 2, 6, 5, 0, 0, 0, 1, 7, 0, 0, 0, 9, 1];
        let sample = Sample { time: 0.0, unix: None, data };
        assert_eq!(sample.nals().collect::<Vec<_>>(), [&[6, 5][..], &[7][..]]);
    }

    #[test]
    fn layout_reads_sizes_and_default_durations() {
        let bx = |kind: &[u8], body: &[u8]| [&(body.len() as u32 + 8).to_be_bytes()[..], kind, body].concat();
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<_>>();
        let traf = [
            bx(b"tfhd", &words(&[0x8, 1, 40])),
            bx(b"tfdt", &words(&[0x0100_0000, 1, 5])),
            bx(b"trun", &words(&[0x201, 2, 0, 100, 200])),
        ]
        .concat();
        let layout = Layout::parse(&bx(b"traf", &traf)).unwrap();
        assert_eq!(layout.start, (1 << 32) + 5);
        assert_eq!(layout.samples, [(40, 100), (40, 200)]);
    }
}
