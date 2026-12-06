use image::{Rgba, RgbaImage};
use rustfft::{FftPlanner, num_complex::Complex};
use std::io::Cursor;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioViewMode {
    Mono,
    Left,
    Right,
    LeftMinusRight,
    PhaseSpectrum,
    PhaseDiff,
}

impl AudioViewMode {
    pub const ALL: [Self; 6] = [
        Self::Mono,
        Self::Left,
        Self::Right,
        Self::LeftMinusRight,
        Self::PhaseSpectrum,
        Self::PhaseDiff,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Mono => "Magnitude: Mono Mix",
            Self::Left => "Magnitude: Left Channel",
            Self::Right => "Magnitude: Right Channel",
            Self::LeftMinusRight => "Magnitude: L - R Differential",
            Self::PhaseSpectrum => "Phase Spectrum [-pi, pi]",
            Self::PhaseDiff => "STFT Inter-Frame Phase Diff",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpectrogramOptions {
    pub fft_size: usize,
    pub mode: AudioViewMode,
    pub log_freq: bool,
    pub min_db: f32,
}

impl Default for SpectrogramOptions {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            mode: AudioViewMode::Mono,
            log_freq: false,
            min_db: -90.0,
        }
    }
}

#[derive(Clone)]
pub struct WavLoaded {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub container_format: String,
    pub raw_findings: Vec<String>,
    pub raw_bytes: Vec<u8>,
    pub mono: Vec<f32>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub diff_lr: Vec<f32>,
    pub raw_int_samples: Vec<i32>,
}

pub fn split_interleaved_public(
    interleaved: &[f32],
    channels: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    split_interleaved(interleaved, channels)
}

fn split_interleaved(
    interleaved: &[f32],
    channels: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let cap = interleaved.len() / channels.max(1) + 1;
    let mut mono = Vec::with_capacity(cap);
    let mut left = Vec::with_capacity(cap);
    let mut right = Vec::with_capacity(cap);
    let mut diff_lr = Vec::with_capacity(cap);

    for ch in interleaved.chunks(channels.max(1)) {
        let l = ch[0];
        let r = if ch.len() > 1 { ch[1] } else { ch[0] };
        let m = ch.iter().sum::<f32>() / ch.len() as f32;
        left.push(l);
        right.push(r);
        mono.push(m);
        diff_lr.push((l - r) * 0.5);
    }
    (mono, left, right, diff_lr)
}

fn decode_id3_text(raw: &[u8]) -> String {
    if raw.is_empty() {
        return String::new();
    }
    match raw[0] {
        0 | 3 => String::from_utf8_lossy(&raw[1..])
            .trim_matches('\0')
            .trim()
            .to_string(),
        1 | 2 => {
            let body = &raw[1..];
            let (le, slice) = if body.starts_with(&[0xFF, 0xFE]) {
                (true, &body[2..])
            } else if body.starts_with(&[0xFE, 0xFF]) {
                (false, &body[2..])
            } else {
                (raw[0] == 1, body)
            };
            let u16s: Vec<u16> = slice
                .chunks_exact(2)
                .map(|c| {
                    if le {
                        u16::from_le_bytes([c[0], c[1]])
                    } else {
                        u16::from_be_bytes([c[0], c[1]])
                    }
                })
                .take_while(|&w| w != 0)
                .collect();
            String::from_utf16_lossy(&u16s).trim().to_string()
        }
        _ => String::from_utf8_lossy(raw).trim_matches('\0').trim().to_string(),
    }
}

pub fn inspect_audio_container(
    path: &Path,
    raw: &[u8],
) -> (String, Option<&'static str>, Vec<String>) {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let mut findings = Vec::new();

    if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
        let riff_end = (8usize).saturating_add(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize);
        let mut pos = 12usize;
        let mut chunks = Vec::new();
        while pos + 8 <= raw.len() {
            let id = String::from_utf8_lossy(&raw[pos..pos + 4]).to_string();
            let sz = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
            let payload_start = pos + 8;
            let payload_end = payload_start.saturating_add(sz).min(raw.len());
            if id != "fmt " && id != "data" {
                let preview: String = raw[payload_start..payload_end]
                    .iter()
                    .take(80)
                    .filter(|&&b| (0x20..=0x7E).contains(&b))
                    .map(|&b| b as char)
                    .collect();
                if preview.is_empty() {
                    findings.push(format!("RIFF extra chunk '{id}' ({sz} B) @ 0x{pos:X}"));
                } else {
                    findings.push(format!("RIFF chunk '{id}' ({sz} B): {preview}"));
                }
            }
            chunks.push(id);
            pos = payload_start.saturating_add(sz + (sz & 1));
        }
        if raw.len() > riff_end {
            findings.push(format!(
                "Trailing data after RIFF end: {} B @ 0x{riff_end:X} (inspect in Carver)",
                raw.len() - riff_end
            ));
        }
        return ("RIFF/WAVE".to_string(), Some("wav"), findings);
    }

    let is_id3 = raw.len() >= 10 && &raw[0..3] == b"ID3";
    let is_mp3_sync = raw.len() >= 2 && raw[0] == 0xFF && (raw[1] & 0xE0) == 0xE0;
    if is_id3 || is_mp3_sync {
        if ext == "wav" {
            findings.push(
                "Container mismatch: file is named .wav but bytes are MPEG/MP3 audio!".to_string(),
            );
        }
        if is_id3 {
            let tag_size = (((raw[6] & 0x7F) as usize) << 21)
                | (((raw[7] & 0x7F) as usize) << 14)
                | (((raw[8] & 0x7F) as usize) << 7)
                | ((raw[9] & 0x7F) as usize);
            let end = (10 + tag_size).min(raw.len());
            let mut pos = 10usize;
            while pos + 10 <= end && raw[pos] != 0 {
                let fid = String::from_utf8_lossy(&raw[pos..pos + 4]).to_string();
                let fsz = if raw[3] >= 4 {
                    (((raw[pos + 4] & 0x7F) as usize) << 21)
                        | (((raw[pos + 5] & 0x7F) as usize) << 14)
                        | (((raw[pos + 6] & 0x7F) as usize) << 7)
                        | ((raw[pos + 7] & 0x7F) as usize)
                } else {
                    u32::from_be_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                        as usize
                };
                if fsz == 0 || pos + 10 + fsz > end {
                    break;
                }
                if fid.starts_with('T') || fid == "COMM" {
                    let val = decode_id3_text(&raw[pos + 10..pos + 10 + fsz]);
                    if !val.is_empty() {
                        findings.push(format!("ID3v2 {fid}: {val}"));
                    }
                }
                pos += 10 + fsz;
            }
        }
        if raw.len() >= 128 && &raw[raw.len() - 128..raw.len() - 125] == b"TAG" {
            let title = String::from_utf8_lossy(&raw[raw.len() - 125..raw.len() - 95])
                .trim_matches('\0')
                .trim()
                .to_string();
            let comment = String::from_utf8_lossy(&raw[raw.len() - 31..raw.len() - 1])
                .trim_matches('\0')
                .trim()
                .to_string();
            if !title.is_empty() || !comment.is_empty() {
                findings.push(format!("ID3v1 TAG: title='{title}' comment='{comment}'"));
            }
        }
        return ("MPEG/MP3".to_string(), Some("mp3"), findings);
    }

    if raw.len() >= 4 && &raw[0..4] == b"OggS" {
        if ext == "wav" {
            findings.push("Container mismatch: file is named .wav but bytes are OGG audio!".into());
        }
        return ("OGG/Vorbis".to_string(), Some("ogg"), findings);
    }
    if raw.len() >= 4 && &raw[0..4] == b"fLaC" {
        if ext == "wav" {
            findings.push("Container mismatch: file is named .wav but bytes are FLAC audio!".into());
        }
        return ("FLAC".to_string(), Some("flac"), findings);
    }
    if raw.len() >= 12 && &raw[4..8] == b"ftyp" {
        if ext == "wav" {
            findings.push("Container mismatch: file is named .wav but bytes are MP4/M4A audio!".into());
        }
        return ("MP4/M4A/AAC".to_string(), Some("m4a"), findings);
    }
    if raw.len() >= 12 && &raw[0..4] == b"FORM" && &raw[8..12] == b"AIFF" {
        return ("AIFF".to_string(), Some("aiff"), findings);
    }

    ("Unknown Audio Container".to_string(), None, findings)
}

fn decode_with_symphonia(
    raw: Vec<u8>,
    hint_ext: Option<&str>,
) -> Result<(u32, u16, u16, Vec<f32>), String> {
    let mut hint = Hint::new();
    if let Some(ext) = hint_ext {
        hint.with_extension(ext);
    }
    let mss = MediaSourceStream::new(Box::new(Cursor::new(raw)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("Audio probe failed: {e}"))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| "No supported audio tracks found".to_string())?
        .clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Audio codec init failed: {e}"))?;

    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(44100);
    let mut channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);
    let bits_per_sample = track.codec_params.bits_per_sample.unwrap_or(16) as u16;
    let mut interleaved = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::ResetRequired) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(_) => break,
        };
        if packet.track_id() != track.id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                channels = spec.channels.count().max(1) as u16;
                let sbuf = sample_buf.get_or_insert_with(|| {
                    SampleBuffer::<f32>::new(decoded.capacity() as u64, spec)
                });
                if sbuf.capacity() < decoded.capacity() * channels as usize {
                    *sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                }
                sbuf.copy_interleaved_ref(decoded);
                interleaved.extend_from_slice(sbuf.samples());
            }
            Err(SymphoniaError::IoError(_)) | Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    if interleaved.is_empty() {
        return Err("Decoded 0 audio samples from file".to_string());
    }
    Ok((sample_rate, channels, bits_per_sample, interleaved))
}

fn decode_lenient_riff_wav(raw: &[u8]) -> Option<(u32, u16, u16, usize, Vec<f32>, Vec<i32>)> {
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut fmt_info: Option<(u16, u16, u32, u16, usize)> = None;
    let mut data_slice: Option<&[u8]> = None;
    while pos + 8 <= raw.len() {
        let cid = &raw[pos..pos + 4];
        let csz = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        let p_start = pos + 8;
        let p_end = p_start.saturating_add(csz).min(raw.len());
        if cid == b"fmt " && p_end - p_start >= 16 {
            let f = &raw[p_start..p_end];
            let mut tag = u16::from_le_bytes([f[0], f[1]]);
            let ch = u16::from_le_bytes([f[2], f[3]]);
            let sr = u32::from_le_bytes([f[4], f[5], f[6], f[7]]);
            let bps = u16::from_le_bytes([f[14], f[15]]);
            if tag == 0xFFFE && f.len() >= 26 {
                tag = u16::from_le_bytes([f[24], f[25]]);
            }
            fmt_info = Some((tag, ch, sr, bps, csz));
        } else if cid == b"data" {
            data_slice = Some(&raw[p_start..p_end]);
        }
        pos = p_start.saturating_add(csz + (csz & 1));
    }
    let (tag, ch, sr, bps, fmt_sz) = fmt_info?;
    let data = data_slice?;
    if ch == 0 || sr == 0 {
        return None;
    }

    let mut raw_ints = Vec::new();
    let interleaved: Vec<f32> = match (tag, bps) {
        (1, 8) => {
            raw_ints = data.iter().map(|&b| b as i32).collect();
            data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect()
        }
        (1, 16) => {
            let ints: Vec<i32> = data
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32)
                .collect();
            let floats = ints.iter().map(|&s| s as f32 / 32768.0).collect();
            raw_ints = ints;
            floats
        }
        (1, 24) => {
            let ints: Vec<i32> = data
                .chunks_exact(3)
                .map(|c| {
                    let v = (c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16);
                    if (v & 0x0080_0000) != 0 {
                        v | !0x00FF_FFFF
                    } else {
                        v
                    }
                })
                .collect();
            let floats = ints.iter().map(|&s| s as f32 / 8_388_608.0).collect();
            raw_ints = ints;
            floats
        }
        (1, 32) => {
            let ints: Vec<i32> = data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let floats = ints.iter().map(|&s| s as f32 / 2_147_483_648.0).collect();
            raw_ints = ints;
            floats
        }
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => return None,
    };

    if interleaved.is_empty() {
        return None;
    }
    Some((sr, ch, bps, fmt_sz, interleaved, raw_ints))
}

pub fn load_wav_data(path: &Path) -> Result<WavLoaded, String> {
    let raw_bytes =
        std::fs::read(path).map_err(|e| format!("Failed reading audio {}: {e}", path.display()))?;
    let (container_format, detected_ext, mut raw_findings) =
        inspect_audio_container(path, &raw_bytes);

    if detected_ext == Some("wav") {
        if let Ok(mut reader) = hound::WavReader::new(Cursor::new(&raw_bytes)) {
            let spec = reader.spec();
            let channels = spec.channels.max(1) as usize;
            let mut raw_int_samples = Vec::new();
            let interleaved: Vec<f32> = match spec.sample_format {
                hound::SampleFormat::Int => {
                    let max_val = (1_i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
                    let ints: Vec<i32> = reader.samples::<i32>().filter_map(Result::ok).collect();
                    let floats = ints.iter().map(|&s| s as f32 / max_val.max(1.0)).collect();
                    raw_int_samples = ints;
                    floats
                }
                hound::SampleFormat::Float => {
                    reader.samples::<f32>().filter_map(Result::ok).collect()
                }
            };
            if !interleaved.is_empty() {
                let (mono, left, right, diff_lr) = split_interleaved(&interleaved, channels);
                return Ok(WavLoaded {
                    sample_rate: spec.sample_rate,
                    channels: spec.channels,
                    bits_per_sample: spec.bits_per_sample,
                    container_format: format!(
                        "RIFF/WAVE ({:?} {}-bit)",
                        spec.sample_format, spec.bits_per_sample
                    ),
                    raw_findings,
                    raw_bytes,
                    mono,
                    left,
                    right,
                    diff_lr,
                    raw_int_samples,
                });
            }
        }
        if let Some((sr, ch, bps, fmt_sz, interleaved, raw_int_samples)) =
            decode_lenient_riff_wav(&raw_bytes)
        {
            raw_findings.push(format!(
                "Non-standard RIFF fmt chunk size ({fmt_sz} B); decoded via lenient PCM RIFF parser"
            ));
            let (mono, left, right, diff_lr) = split_interleaved(&interleaved, ch as usize);
            return Ok(WavLoaded {
                sample_rate: sr,
                channels: ch,
                bits_per_sample: bps,
                container_format: format!("RIFF/WAVE Lenient ({bps}-bit)"),
                raw_findings,
                raw_bytes,
                mono,
                left,
                right,
                diff_lr,
                raw_int_samples,
            });
        }
        raw_findings.push("hound PCM reader fell back to Symphonia codec decoder".to_string());
    }

    let (sample_rate, channels, bits_per_sample, interleaved) =
        decode_with_symphonia(raw_bytes.clone(), detected_ext).map_err(|e| {
            format!(
                "Failed decoding {} ({container_format}): {e}",
                path.display()
            )
        })?;
    let (mono, left, right, diff_lr) = split_interleaved(&interleaved, channels as usize);

    Ok(WavLoaded {
        sample_rate,
        channels,
        bits_per_sample,
        container_format,
        raw_findings,
        raw_bytes,
        mono,
        left,
        right,
        diff_lr,
        raw_int_samples: Vec::new(),
    })
}

fn transform_track(samples: &[f32], reverse: bool, speed: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let ordered: Vec<f32> = if reverse {
        samples.iter().copied().rev().collect()
    } else {
        samples.to_vec()
    };
    let speed = speed.clamp(0.15, 4.0);
    if (speed - 1.0).abs() < 1e-3 {
        return ordered;
    }
    let out_len = ((ordered.len() as f32) / speed).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f32) * speed;
        let idx = (pos.floor() as usize).min(ordered.len() - 1);
        let next = (idx + 1).min(ordered.len() - 1);
        let frac = pos - idx as f32;
        out.push(ordered[idx] * (1.0 - frac) + ordered[next] * frac);
    }
    out
}

/// Produce a time-reversed and/or speed-and-pitch-shifted copy of `wav`.
pub fn build_transformed_wav(wav: &WavLoaded, reverse: bool, speed: f32) -> WavLoaded {
    let mono = transform_track(&wav.mono, reverse, speed);
    let left = transform_track(&wav.left, reverse, speed);
    let right = transform_track(&wav.right, reverse, speed);
    let diff_lr: Vec<f32> = left
        .iter()
        .zip(right.iter())
        .map(|(&l, &r)| (l - r) * 0.5)
        .collect();
    WavLoaded {
        sample_rate: wav.sample_rate,
        channels: wav.channels,
        bits_per_sample: 16,
        container_format: format!(
            "{}{}{}",
            wav.container_format,
            if reverse { " [Reversed]" } else { "" },
            if (speed - 1.0).abs() >= 1e-3 {
                format!(" [{speed:.2}x]")
            } else {
                String::new()
            }
        ),
        raw_findings: wav.raw_findings.clone(),
        raw_bytes: wav.raw_bytes.clone(),
        mono,
        left,
        right,
        diff_lr,
        raw_int_samples: Vec::new(),
    }
}

/// Write audio buffer out as a standard 16-bit PCM WAV file for playback or external tools.
pub fn write_pcm_wav(wav: &WavLoaded, out_path: &Path) -> Result<(), String> {
    let channels = wav.channels.clamp(1, 2);
    let spec = hound::WavSpec {
        channels,
        sample_rate: wav.sample_rate.max(8000),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(out_path, spec)
        .map_err(|e| format!("Failed creating WAV {}: {e}", out_path.display()))?;
    if channels == 1 {
        for &s in &wav.mono {
            let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(v)
                .map_err(|e| format!("WAV write failed: {e}"))?;
        }
    } else {
        for (&l, &r) in wav.left.iter().zip(wav.right.iter()) {
            let lv = (l.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            let rv = (r.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(lv)
                .map_err(|e| format!("WAV write failed: {e}"))?;
            writer
                .write_sample(rv)
                .map_err(|e| format!("WAV write failed: {e}"))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| format!("WAV finalize failed: {e}"))?;
    Ok(())
}

pub fn generate_wav_spectrogram_with_opts(
    path: &Path,
    opts: SpectrogramOptions,
) -> Result<RgbaImage, String> {
    let wav = load_wav_data(path)?;
    render_spectrogram_from_loaded(&wav, opts)
}

pub fn render_spectrogram_from_loaded(
    wav: &WavLoaded,
    opts: SpectrogramOptions,
) -> Result<RgbaImage, String> {
    let signal = match opts.mode {
        AudioViewMode::Mono | AudioViewMode::PhaseSpectrum | AudioViewMode::PhaseDiff => &wav.mono,
        AudioViewMode::Left => &wav.left,
        AudioViewMode::Right => &wav.right,
        AudioViewMode::LeftMinusRight => &wav.diff_lr,
    };

    let fft_size = opts.fft_size.max(64);
    if signal.len() < fft_size {
        return Err("Audio file is shorter than FFT window".to_string());
    }

    let hop = (fft_size / 4).max(64);
    let cols = ((signal.len() - fft_size) / hop).min(2000).max(1);
    let step_hop = if ((signal.len() - fft_size) / hop) > 2000 {
        (signal.len() - fft_size) / 2000
    } else {
        hop
    };
    let bins = fft_size / 2;

    let hann: Vec<f32> = (0..fft_size)
        .map(|i| {
            0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos())
        })
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);

    let mut values = vec![0.0_f32; cols * bins];
    let mut prev_phases = vec![0.0_f32; bins];
    let mut max_val = -120.0_f32;

    for c in 0..cols {
        let start = c * step_hop;
        let mut buf: Vec<Complex<f32>> = (0..fft_size)
            .map(|i| Complex::new(signal[start + i] * hann[i], 0.0))
            .collect();
        fft.process(&mut buf);

        for b in 0..bins {
            let v = match opts.mode {
                AudioViewMode::PhaseSpectrum => {
                    let angle = buf[b].im.atan2(buf[b].re);
                    (angle + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)
                }
                AudioViewMode::PhaseDiff => {
                    let angle = buf[b].im.atan2(buf[b].re);
                    let mut diff = angle - prev_phases[b];
                    prev_phases[b] = angle;
                    while diff > std::f32::consts::PI {
                        diff -= 2.0 * std::f32::consts::PI;
                    }
                    while diff < -std::f32::consts::PI {
                        diff += 2.0 * std::f32::consts::PI;
                    }
                    (diff.abs() / std::f32::consts::PI).clamp(0.0, 1.0)
                }
                _ => {
                    let mag = buf[b].norm() / (fft_size as f32 * 0.5);
                    let db = 20.0 * (mag + 1e-9).log10();
                    if db > max_val {
                        max_val = db;
                    }
                    db
                }
            };
            values[c * bins + b] = v;
        }
    }

    let is_phase = matches!(
        opts.mode,
        AudioViewMode::PhaseSpectrum | AudioViewMode::PhaseDiff
    );
    let range = (max_val - opts.min_db).max(1.0);
    let mut img = RgbaImage::new(cols as u32, bins as u32);

    for c in 0..cols {
        for y_pix in 0..bins {
            // Row 0 is top (highest frequency); row bins-1 is bottom (DC)
            let normalized_y = (bins - 1 - y_pix) as f32 / (bins.max(2) - 1) as f32;
            let bin = if opts.log_freq {
                let min_f = 1.0_f32;
                let max_f = bins as f32;
                let mapped = min_f * (max_f / min_f).powf(normalized_y);
                (mapped as usize).min(bins - 1)
            } else {
                ((normalized_y * (bins - 1) as f32) as usize).min(bins - 1)
            };

            let raw_v = values[c * bins + bin];
            let norm = if is_phase {
                raw_v.clamp(0.0, 1.0)
            } else {
                ((raw_v - opts.min_db) / range).clamp(0.0, 1.0)
            };
            let color = if opts.mode == AudioViewMode::PhaseSpectrum {
                phase_hue_palette(norm)
            } else {
                inferno_palette(norm)
            };
            img.put_pixel(c as u32, y_pix as u32, color);
        }
    }

    Ok(img)
}

/// Extract LSB payload bytes from raw PCM integer samples (1..=4 bits per sample).
pub fn extract_wav_lsb(
    raw_samples: &[i32],
    bits_per_sample: usize,
    msb_first_bytes: bool,
    channel_filter: Option<(usize, usize)>, // (channel_idx, total_channels)
    max_bytes: usize,
) -> Vec<u8> {
    let bps = bits_per_sample.clamp(1, 4);
    let mut out = Vec::new();
    let mut cur = 0u8;
    let mut bit_idx = 0u8;

    for (idx, &sample) in raw_samples.iter().enumerate() {
        if let Some((ch, total)) = channel_filter {
            if total > 0 && idx % total != ch {
                continue;
            }
        }
        for b in 0..bps {
            let bit = ((sample >> b) & 1) as u8;
            if msb_first_bytes {
                cur = (cur << 1) | bit;
            } else {
                cur |= bit << bit_idx;
            }
            bit_idx += 1;
            if bit_idx == 8 {
                out.push(cur);
                cur = 0;
                bit_idx = 0;
                if out.len() >= max_bytes {
                    return out;
                }
            }
        }
    }
    out
}

/// Goertzel power for target frequency over a sample window.
#[inline]
fn goertzel_power(samples: &[f32], sample_rate: f32, target_hz: f32) -> f32 {
    let n = samples.len() as f32;
    let k = (0.5 + (n * target_hz) / sample_rate).floor();
    let omega = (2.0 * std::f32::consts::PI * k) / n;
    let coeff = 2.0 * omega.cos();
    let mut q1 = 0.0_f32;
    let mut q2 = 0.0_f32;
    for &x in samples {
        let q0 = coeff * q1 - q2 + x;
        q2 = q1;
        q1 = q0;
    }
    q1 * q1 + q2 * q2 - q1 * q2 * coeff
}

/// Pure-Rust Goertzel DTMF decoder for CTF telephone-tone stego challenges.
pub fn decode_wav_dtmf(mono: &[f32], sample_rate: u32) -> String {
    const LOW_FREQS: [f32; 4] = [697.0, 770.0, 852.0, 941.0];
    const HIGH_FREQS: [f32; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
    const KEYPAD: [[char; 4]; 4] = [
        ['1', '2', '3', 'A'],
        ['4', '5', '6', 'B'],
        ['7', '8', '9', 'C'],
        ['*', '0', '#', 'D'],
    ];

    let win = ((sample_rate as usize) * 35 / 1000).max(160); // 35 ms window
    let step = (win / 2).max(80);
    if mono.len() < win {
        return String::new();
    }

    let sr = sample_rate as f32;
    let mut out = String::new();
    let mut last_ch: Option<char> = None;
    let mut streak = 0usize;
    let mut emitted_for_hold = false;

    for start in (0..=mono.len() - win).step_by(step) {
        let slice = &mono[start..start + win];
        let energy: f32 = slice.iter().map(|s| s * s).sum::<f32>() / slice.len() as f32;
        if energy < 1e-4 {
            last_ch = None;
            streak = 0;
            emitted_for_hold = false;
            continue;
        }

        let mut low_pows = [0.0_f32; 4];
        for (i, &f) in LOW_FREQS.iter().enumerate() {
            low_pows[i] = goertzel_power(slice, sr, f);
        }
        let mut high_pows = [0.0_f32; 4];
        for (i, &f) in HIGH_FREQS.iter().enumerate() {
            high_pows[i] = goertzel_power(slice, sr, f);
        }

        let (li, &lp_max) = low_pows
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let (hi, &hp_max) = high_pows
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();

        let lp_second = low_pows
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != li)
            .map(|(_, &v)| v)
            .fold(0.0_f32, f32::max);
        let hp_second = high_pows
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != hi)
            .map(|(_, &v)| v)
            .fold(0.0_f32, f32::max);

        let ratio = (lp_max / hp_max.max(1e-9)).max(hp_max / lp_max.max(1e-9));
        let clean_low = lp_max > lp_second * 3.5 && lp_max > 0.5;
        let clean_high = hp_max > hp_second * 3.5 && hp_max > 0.5;

        if clean_low && clean_high && ratio < 8.0 {
            let ch = KEYPAD[li][hi];
            if last_ch == Some(ch) {
                streak += 1;
                if streak >= 1 && !emitted_for_hold {
                    out.push(ch);
                    emitted_for_hold = true;
                }
            } else {
                last_ch = Some(ch);
                streak = 1;
                emitted_for_hold = false;
            }
        } else {
            last_ch = None;
            streak = 0;
            emitted_for_hold = false;
        }
    }

    out
}

/// Envelope-based Audio Morse Code decoder.
/// Returns `(raw_morse_string, decoded_text)`.
pub fn decode_wav_morse(mono: &[f32], sample_rate: u32) -> (String, String) {
    let win = ((sample_rate as usize) / 100).max(32); // 10 ms bins
    if mono.len() < win * 4 {
        return (String::new(), String::new());
    }

    let rms: Vec<f32> = mono
        .chunks_exact(win)
        .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt())
        .collect();
    let max_rms = rms.iter().copied().fold(0.0_f32, f32::max);
    if max_rms < 1e-4 {
        return (String::new(), String::new());
    }
    let thresh = max_rms * 0.30;

    // Collect run lengths of (is_on, bin_count)
    let mut runs: Vec<(bool, usize)> = Vec::new();
    for &v in &rms {
        let on = v >= thresh;
        if let Some(last) = runs.last_mut() {
            if last.0 == on {
                last.1 += 1;
                continue;
            }
        }
        runs.push((on, 1));
    }

    let on_lengths: Vec<usize> = runs.iter().filter(|r| r.0 && r.1 >= 2).map(|r| r.1).collect();
    if on_lengths.len() < 2 {
        return (String::new(), String::new());
    }

    // Estimate dot unit = median/percentile-20 of shorter tone bursts
    let mut sorted_on = on_lengths.clone();
    sorted_on.sort_unstable();
    let min_on = sorted_on[0];
    let max_on = *sorted_on.last().unwrap();
    let dot_dash_split = if max_on as f32 > min_on as f32 * 1.8 {
        (min_on as f32 * 2.0).min((min_on + max_on) as f32 * 0.5)
    } else {
        min_on as f32 * 2.0
    };
    let unit = min_on as f32;

    let mut morse = String::new();
    for (idx, &(on, len)) in runs.iter().enumerate() {
        if len < 2 {
            continue;
        }
        if on {
            morse.push(if (len as f32) >= dot_dash_split { '-' } else { '.' });
        } else if idx > 0 && idx + 1 < runs.len() {
            let ratio = len as f32 / unit;
            if ratio >= 5.0 {
                morse.push_str(" / ");
            } else if ratio >= 2.0 {
                morse.push(' ');
            }
        }
    }

    let text: String = morse
        .trim()
        .split(" / ")
        .map(|word| {
            word.split_whitespace()
                .map(morse_to_char)
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ");

    (morse.trim().to_string(), text)
}

fn morse_to_char(code: &str) -> char {
    match code {
        ".-" => 'A',
        "-..." => 'B',
        "-.-." => 'C',
        "-.." => 'D',
        "." => 'E',
        "..-." => 'F',
        "--." => 'G',
        "...." => 'H',
        ".." => 'I',
        ".---" => 'J',
        "-.-" => 'K',
        ".-.." => 'L',
        "--" => 'M',
        "-." => 'N',
        "---" => 'O',
        ".--." => 'P',
        "--.-" => 'Q',
        ".-." => 'R',
        "..." => 'S',
        "-" => 'T',
        "..-" => 'U',
        "...-" => 'V',
        ".--" => 'W',
        "-..-" => 'X',
        "-.--" => 'Y',
        "--.." => 'Z',
        "-----" => '0',
        ".----" => '1',
        "..---" => '2',
        "...--" => '3',
        "....-" => '4',
        "....." => '5',
        "-...." => '6',
        "--..." => '7',
        "---.." => '8',
        "----." => '9',
        "--..--" => ',',
        ".-.-.-" => '.',
        "..--.." => '?',
        "-..-." => '/',
        "-....-" => '-',
        "..--.-" => '_',
        _ => '?',
    }
}

#[inline]
fn inferno_palette(t: f32) -> Rgba<u8> {
    let stops: [(f32, [f32; 3]); 5] = [
        (0.00, [4.0, 3.0, 14.0]),
        (0.28, [86.0, 16.0, 110.0]),
        (0.55, [188.0, 55.0, 84.0]),
        (0.80, [249.0, 142.0, 9.0]),
        (1.00, [252.0, 255.0, 164.0]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return Rgba([
                (c0[0] + u * (c1[0] - c0[0])) as u8,
                (c0[1] + u * (c1[1] - c0[1])) as u8,
                (c0[2] + u * (c1[2] - c0[2])) as u8,
                255,
            ]);
        }
    }
    Rgba([252, 255, 164, 255])
}

#[inline]
fn phase_hue_palette(t: f32) -> Rgba<u8> {
    // Cyclic HSV rainbow for phase angles
    let h = (t * 6.0).rem_euclid(6.0);
    let f = h - h.floor();
    let q = (1.0 - f) * 255.0;
    let u = f * 255.0;
    match h as u8 {
        0 => Rgba([255, u as u8, 0, 255]),
        1 => Rgba([q as u8, 255, 0, 255]),
        2 => Rgba([0, 255, u as u8, 255]),
        3 => Rgba([0, q as u8, 255, 255]),
        4 => Rgba([u as u8, 0, 255, 255]),
        _ => Rgba([255, 0, q as u8, 255]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtmf_decoder_recognizes_digits() {
        let sr = 8000u32;
        let digits = [
            ('1', 697.0_f32, 1209.0_f32),
            ('3', 697.0, 1477.0),
            ('3', 697.0, 1477.0),
            ('7', 852.0, 1209.0),
        ];
        let mut mono = Vec::new();
        for &(_, fl, fh) in &digits {
            // 100 ms tone + 80 ms silence
            for i in 0..800 {
                let t = i as f32 / sr as f32;
                let v = 0.4 * (2.0 * std::f32::consts::PI * fl * t).sin()
                    + 0.4 * (2.0 * std::f32::consts::PI * fh * t).sin();
                mono.push(v);
            }
            mono.extend(std::iter::repeat_n(0.0_f32, 640));
        }
        let decoded = decode_wav_dtmf(&mono, sr);
        assert_eq!(decoded, "1337");
    }

    #[test]
    fn morse_decoder_recovers_ctf() {
        // C = -.-. , T = - , F = ..-.
        let sr = 8000u32;
        let dot = 480usize; // 60 ms
        let mut mono = Vec::new();
        let emit = |buf: &mut Vec<f32>, on: bool, units: usize| {
            for i in 0..(dot * units) {
                if on {
                    let t = i as f32 / sr as f32;
                    buf.push(0.6 * (2.0 * std::f32::consts::PI * 800.0 * t).sin());
                } else {
                    buf.push(0.0);
                }
            }
        };
        let letters = ["-.--", "-", "..-."]; // YTF test? Wait let's use CTF: -.-. - ..-.
        let _ = letters;
        for (li, code) in ["-.-.", "-", "..-."].iter().enumerate() {
            if li > 0 {
                emit(&mut mono, false, 3);
            }
            for (si, sym) in code.bytes().enumerate() {
                if si > 0 {
                    emit(&mut mono, false, 1);
                }
                emit(&mut mono, true, if sym == b'-' { 3 } else { 1 });
            }
        }
        let (_, text) = decode_wav_morse(&mono, sr);
        assert_eq!(text, "CTF");
    }

    #[test]
    fn wav_lsb_extracts_secret() {
        let secret = b"flag{wav_lsb}";
        let mut samples = Vec::new();
        for &b in secret {
            for bit_pos in (0..8).rev() {
                let bit = ((b >> bit_pos) & 1) as i32;
                samples.push((1000 & !1) | bit);
            }
        }
        let got = extract_wav_lsb(&samples, 1, true, None, 64);
        assert_eq!(&got, secret);
    }

    #[test]
    fn container_audit_flags_mp3_renamed_as_wav() {
        let mut raw = Vec::from(&b"ID3\x03\x00\x00\x00\x00\x00\x00"[..]);
        raw.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        let (fmt, ext, notes) = inspect_audio_container(Path::new("challenge.wav"), &raw);
        assert_eq!(fmt, "MPEG/MP3");
        assert_eq!(ext, Some("mp3"));
        assert!(notes.iter().any(|n| n.contains("Container mismatch")));
    }

    #[test]
    fn reverse_and_speed_transform_preserves_roundtrip_wav() {
        let wav = WavLoaded {
            sample_rate: 16000,
            channels: 1,
            bits_per_sample: 16,
            container_format: "RIFF/WAVE".to_string(),
            raw_findings: Vec::new(),
            raw_bytes: Vec::new(),
            mono: vec![0.1, 0.2, 0.3, 0.4],
            left: vec![0.1, 0.2, 0.3, 0.4],
            right: vec![0.1, 0.2, 0.3, 0.4],
            diff_lr: vec![0.0; 4],
            raw_int_samples: Vec::new(),
        };
        let rev_half = build_transformed_wav(&wav, true, 0.5);
        assert_eq!(rev_half.mono.len(), 8);
        assert!((rev_half.mono[0] - 0.4).abs() < 1e-4);
        assert!((rev_half.mono[2] - 0.3).abs() < 1e-4);
    }

    #[test]
    fn lenient_riff_decoder_handles_padded_20_byte_pcm_fmt_chunk() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"RIFF");
        raw.extend_from_slice(&44u32.to_le_bytes());
        raw.extend_from_slice(b"WAVEfmt ");
        raw.extend_from_slice(&20u32.to_le_bytes());
        raw.extend_from_slice(&1u16.to_le_bytes()); // PCM
        raw.extend_from_slice(&1u16.to_le_bytes()); // mono
        raw.extend_from_slice(&22050u32.to_le_bytes());
        raw.extend_from_slice(&44100u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&16u16.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]); // 4 extra padding bytes making fmt=20
        raw.extend_from_slice(b"data");
        raw.extend_from_slice(&4u32.to_le_bytes());
        raw.extend_from_slice(&1000i16.to_le_bytes());
        raw.extend_from_slice(&(-1000i16).to_le_bytes());

        let (sr, ch, bps, fmt_sz, floats, ints) = decode_lenient_riff_wav(&raw).unwrap();
        assert_eq!(sr, 22050);
        assert_eq!(ch, 1);
        assert_eq!(bps, 16);
        assert_eq!(fmt_sz, 20);
        assert_eq!(ints, vec![1000, -1000]);
        assert_eq!(floats.len(), 2);
    }
}
