use image::{Rgba, RgbaImage};
use rustfft::{FftPlanner, num_complex::Complex};
use std::path::Path;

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

pub struct WavLoaded {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub mono: Vec<f32>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub diff_lr: Vec<f32>,
    pub raw_int_samples: Vec<i32>,
}

pub fn load_wav_data(path: &Path) -> Result<WavLoaded, String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("Failed opening WAV {}: {e}", path.display()))?;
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
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .filter_map(Result::ok)
            .collect(),
    };

    let mut mono = Vec::with_capacity(interleaved.len() / channels + 1);
    let mut left = Vec::with_capacity(interleaved.len() / channels + 1);
    let mut right = Vec::with_capacity(interleaved.len() / channels + 1);
    let mut diff_lr = Vec::with_capacity(interleaved.len() / channels + 1);

    for ch in interleaved.chunks(channels) {
        let l = ch[0];
        let r = if ch.len() > 1 { ch[1] } else { ch[0] };
        let m = ch.iter().sum::<f32>() / ch.len() as f32;
        left.push(l);
        right.push(r);
        mono.push(m);
        diff_lr.push((l - r) * 0.5);
    }

    Ok(WavLoaded {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        bits_per_sample: spec.bits_per_sample,
        mono,
        left,
        right,
        diff_lr,
        raw_int_samples,
    })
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
}
