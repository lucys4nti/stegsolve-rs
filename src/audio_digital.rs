use crate::crypto_carve::{ascii_preview, scan_magic_signatures};
use crate::engine::extract_printable_runs;
use image::{Rgba, RgbaImage};
use rustfft::{FftPlanner, num_complex::Complex};
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SstvMode {
    Auto,
    MartinM1,
    ScottieS1,
    Robot36,
}

impl SstvMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "Auto (VIS Detect)",
            Self::MartinM1 => "Martin M1 (320x256)",
            Self::ScottieS1 => "Scottie S1 (320x256)",
            Self::Robot36 => "Robot 36 (320x240)",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "martin1" | "martin" | "m1" => Some(Self::MartinM1),
            "scottie1" | "scottie" | "s1" => Some(Self::ScottieS1),
            "robot36" | "robot" | "r36" => Some(Self::Robot36),
            _ => None,
        }
    }
}

/// Quadrature heterodyne FM frequency demodulator centered at 1900 Hz.
/// Outputs instantaneous frequency in Hz clamped to `[950.0, 2650.0]`.
pub fn demodulate_fm_hz(mono: &[f32], sample_rate: u32) -> Vec<f32> {
    let n = mono.len();
    if n < 16 {
        return Vec::new();
    }
    let sr = sample_rate as f32;
    let center = 1900.0_f32;
    let lpf_len = ((sample_rate as usize) * 14 / 10_000).max(5) | 1; // ~1.4 ms LPF

    let mut mix_re = vec![0.0_f32; n];
    let mut mix_im = vec![0.0_f32; n];
    for (i, &s) in mono.iter().enumerate() {
        let phase = -2.0 * PI * center * (i as f32) / sr;
        mix_re[i] = s * phase.cos();
        mix_im[i] = s * phase.sin();
    }

    // Smooth with Hann-weighted FIR low-pass filter to strip the 3800 Hz double-frequency term
    let filt_re = lowpass_hann(&mix_re, lpf_len);
    let filt_im = lowpass_hann(&mix_im, lpf_len);

    let mut freqs = vec![center; n];
    let scale = sr / (2.0 * PI);
    for i in 1..n {
        let re0 = filt_re[i - 1];
        let im0 = filt_im[i - 1];
        let re1 = filt_re[i];
        let im1 = filt_im[i];
        let dot = re1 * re0 + im1 * im0;
        let cross = im1 * re0 - re1 * im0;
        let df = scale * cross.atan2(dot);
        freqs[i] = (center + df).clamp(950.0, 2650.0);
    }

    // Gentle 0.5 ms smoothing over frequency estimate
    let smooth_len = ((sample_rate as usize) * 5 / 10_000).max(3) | 1;
    lowpass_hann(&freqs, smooth_len)
}

fn lowpass_hann(sig: &[f32], win_len: usize) -> Vec<f32> {
    let n = sig.len();
    let half = win_len / 2;
    let weights: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (win_len.max(2) - 1) as f32).cos()))
        .collect();
    let wsum: f32 = weights.iter().sum::<f32>().max(1e-6);

    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        let mut acc = 0.0_f32;
        for (k, &w) in weights.iter().enumerate() {
            let idx = (i as isize + k as isize - half as isize).clamp(0, n as isize - 1) as usize;
            acc += sig[idx] * w;
        }
        out[i] = acc / wsum;
    }
    out
}

#[inline]
fn hz_to_luma(hz: f32) -> u8 {
    (((hz - 1500.0) / 800.0) * 255.0).clamp(0.0, 255.0) as u8
}

fn sample_channel_line(
    freqs: &[f32],
    sr: f32,
    start_ms: f32,
    scan_ms: f32,
    width: u32,
) -> Vec<u8> {
    let mut row = vec![0u8; width as usize];
    let px_ms = scan_ms / width as f32;
    for x in 0..width as usize {
        let t0 = ((start_ms + x as f32 * px_ms) * sr / 1000.0) as usize;
        let t1 = (((start_ms + (x + 1) as f32 * px_ms) * sr / 1000.0) as usize).max(t0 + 1);
        if t0 >= freqs.len() {
            break;
        }
        let end = t1.min(freqs.len());
        let avg: f32 = freqs[t0..end].iter().sum::<f32>() / (end - t0) as f32;
        row[x] = hz_to_luma(avg);
    }
    row
}

fn avg_hz_window(freqs: &[f32], sr: f32, start_ms: f32, dur_ms: f32) -> f32 {
    let s0 = (start_ms * sr / 1000.0).max(0.0) as usize;
    let s1 = ((start_ms + dur_ms) * sr / 1000.0).min(freqs.len() as f32) as usize;
    if s1 <= s0 || s0 >= freqs.len() {
        return 0.0;
    }
    freqs[s0..s1].iter().sum::<f32>() / (s1 - s0) as f32
}

/// Detect SSTV VIS header (`1900Hz leader -> 1200Hz break -> 1900Hz -> 1200Hz start -> 8x30ms VIS bits`).
/// Returns `(detected_mode, image_start_ms)`.
fn detect_vis_header(freqs: &[f32], sr: f32) -> Option<(SstvMode, f32)> {
    let total_ms = (freqs.len() as f32 / sr) * 1000.0;
    // Scan in 1 ms steps for a ~1200 Hz break followed by >= 200 ms of 1900 Hz then VIS 1200 Hz start bit
    let mut ms = 20.0_f32;
    while ms + 600.0 < total_ms {
        let f_break = avg_hz_window(freqs, sr, ms, 8.0);
        if f_break < 1340.0 && f_break > 1050.0 {
            // Check 1900 Hz before & after break
            let f_before = avg_hz_window(freqs, sr, (ms - 80.0).max(0.0), 60.0);
            let f_after = avg_hz_window(freqs, sr, ms + 25.0, 220.0);
            if (f_before - 1900.0).abs() < 160.0 && (f_after - 1900.0).abs() < 160.0 {
                // Scan forward around ms+300..ms+360 for VIS start bit (1200 Hz for 30 ms)
                let mut t = ms + 280.0;
                while t < ms + 360.0 {
                    let f_start = avg_hz_window(freqs, sr, t + 5.0, 20.0);
                    if (f_start - 1200.0).abs() < 140.0 {
                        // Read 8 VIS bits (30 ms each, LSB first: 1100 Hz = 1, 1300 Hz = 0)
                        let mut vis: u8 = 0;
                        for b in 0..8 {
                            let f_bit = avg_hz_window(freqs, sr, t + 30.0 + (b as f32) * 30.0 + 6.0, 18.0);
                            let bit = if f_bit < 1200.0 { 1u8 } else { 0u8 };
                            vis |= bit << b;
                        }
                        let code = vis & 0x7F;
                        let mode = match code {
                            44 => SstvMode::MartinM1,
                            60 => SstvMode::ScottieS1,
                            8 => SstvMode::Robot36,
                            _ => SstvMode::MartinM1,
                        };
                        // Image begins after 30ms start + 240ms bits + 30ms stop = t + 300.0 ms
                        return Some((mode, t + 300.0));
                    }
                    t += 2.0;
                }
            }
        }
        ms += 2.0;
    }
    None
}

/// Find the end (rising edge out of <1340 Hz) of a horizontal sync pulse near `approx_ms`.
fn lock_sync_pulse_end(
    freqs: &[f32],
    sr: f32,
    approx_start_ms: f32,
    expected_pulse_ms: f32,
    search_radius_ms: f32,
) -> Option<f32> {
    let t_min = (approx_start_ms - search_radius_ms).max(0.0);
    let t_max = approx_start_ms + expected_pulse_ms + search_radius_ms;
    let step = 0.5_f32;
    let mut t = t_min;
    let mut in_sync = false;
    let mut sync_start = 0.0_f32;
    while t < t_max {
        let idx = ((t * sr) / 1000.0) as usize;
        if idx >= freqs.len() {
            break;
        }
        let is_low = freqs[idx] < 1340.0;
        if is_low && !in_sync {
            in_sync = true;
            sync_start = t;
        } else if !is_low && in_sync {
            let dur = t - sync_start;
            if dur >= expected_pulse_ms * 0.45 {
                return Some(t);
            }
            in_sync = false;
        }
        t += step;
    }
    None
}

/// Decode an SSTV WAV audio track (`Martin M1`, `Scottie S1`, or `Robot 36`) back into an `RgbaImage`.
pub fn decode_wav_sstv(
    mono: &[f32],
    sample_rate: u32,
    requested_mode: SstvMode,
) -> Result<(RgbaImage, SstvMode), String> {
    let freqs = demodulate_fm_hz(mono, sample_rate);
    if freqs.is_empty() {
        return Err("Audio track too short for SSTV decoding".to_string());
    }
    let sr = sample_rate as f32;

    let (vis_mode, header_end_ms) = detect_vis_header(&freqs, sr)
        .unwrap_or((SstvMode::MartinM1, 0.0));
    let mode = if requested_mode == SstvMode::Auto {
        vis_mode
    } else {
        requested_mode
    };

    let mut cur_ms = header_end_ms;
    match mode {
        SstvMode::MartinM1 | SstvMode::Auto => {
            let (w, h) = (320u32, 256u32);
            let mut img = RgbaImage::new(w, h);
            let sync_ms = 4.862;
            let porch_ms = 0.572;
            let color_ms = 146.432;
            let sep_ms = 0.572;
            let total_line_ms = sync_ms + porch_ms + 3.0 * color_ms + 3.0 * sep_ms;

            for y in 0..h {
                if let Some(sync_end) = lock_sync_pulse_end(&freqs, sr, cur_ms, sync_ms, 8.0) {
                    cur_ms = sync_end - sync_ms;
                }
                let g_start = cur_ms + sync_ms + porch_ms;
                let b_start = g_start + color_ms + sep_ms;
                let r_start = b_start + color_ms + sep_ms;

                let g_row = sample_channel_line(&freqs, sr, g_start, color_ms, w);
                let b_row = sample_channel_line(&freqs, sr, b_start, color_ms, w);
                let r_row = sample_channel_line(&freqs, sr, r_start, color_ms, w);
                for x in 0..w as usize {
                    img.put_pixel(x as u32, y, Rgba([r_row[x], g_row[x], b_row[x], 255]));
                }
                cur_ms += total_line_ms;
            }
            Ok((img, SstvMode::MartinM1))
        }
        SstvMode::ScottieS1 => {
            let (w, h) = (320u32, 256u32);
            let mut img = RgbaImage::new(w, h);
            let sep_ms = 1.5;
            let color_ms = 138.240;
            let sync_ms = 9.0;
            let porch_ms = 1.5;
            let total_line_ms = 2.0 * sep_ms + 3.0 * color_ms + sync_ms + porch_ms;

            for y in 0..h {
                let g_start = cur_ms + sep_ms;
                let b_start = g_start + color_ms + sep_ms;
                let sync_approx = b_start + color_ms;
                let sync_end = lock_sync_pulse_end(&freqs, sr, sync_approx, sync_ms, 8.0)
                    .unwrap_or(sync_approx + sync_ms);
                let r_start = sync_end + porch_ms;

                let g_row = sample_channel_line(&freqs, sr, g_start, color_ms, w);
                let b_row = sample_channel_line(&freqs, sr, b_start, color_ms, w);
                let r_row = sample_channel_line(&freqs, sr, r_start, color_ms, w);
                for x in 0..w as usize {
                    img.put_pixel(x as u32, y, Rgba([r_row[x], g_row[x], b_row[x], 255]));
                }
                cur_ms = sync_end - (2.0 * sep_ms + 2.0 * color_ms + sync_ms) + total_line_ms;
            }
            Ok((img, SstvMode::ScottieS1))
        }
        SstvMode::Robot36 => {
            let (w, h) = (320u32, 240u32);
            let mut img = RgbaImage::new(w, h);
            let sync_ms = 9.0;
            let porch_ms = 3.0;
            let y_ms = 88.0;
            let sep_ms = 4.5;
            let c_porch_ms = 1.5;
            let c_ms = 44.0;
            let total_line_ms = sync_ms + porch_ms + y_ms + sep_ms + c_porch_ms + c_ms;

            let mut prev_cr = vec![128u8; w as usize];
            let mut prev_cb = vec![128u8; w as usize];

            for y in 0..h {
                if let Some(sync_end) = lock_sync_pulse_end(&freqs, sr, cur_ms, sync_ms, 8.0) {
                    cur_ms = sync_end - sync_ms;
                }
                let y_start = cur_ms + sync_ms + porch_ms;
                let c_start = y_start + y_ms + sep_ms + c_porch_ms;
                let y_row = sample_channel_line(&freqs, sr, y_start, y_ms, w);
                let c_row = sample_channel_line(&freqs, sr, c_start, c_ms, w);

                if y % 2 == 0 {
                    prev_cr = c_row;
                } else {
                    prev_cb = c_row;
                }
                for x in 0..w as usize {
                    let yf = y_row[x] as f32;
                    let cr = prev_cr[x] as f32 - 128.0;
                    let cb = prev_cb[x] as f32 - 128.0;
                    let r = (yf + 1.402 * cr).clamp(0.0, 255.0) as u8;
                    let g = (yf - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0) as u8;
                    let b = (yf + 1.772 * cb).clamp(0.0, 255.0) as u8;
                    img.put_pixel(x as u32, y, Rgba([r, g, b, 255]));
                }
                cur_ms += total_line_ms;
            }
            Ok((img, SstvMode::Robot36))
        }
    }
}

#[derive(Debug, Clone)]
pub struct FskResult {
    pub freq_pair: (f32, f32),
    pub bit_duration_ms: f32,
    pub baud_rate: f32,
    pub candidates: Vec<String>,
}

#[inline]
fn goertzel(samples: &[f32], sr: f32, target_hz: f32) -> f32 {
    let n = samples.len() as f32;
    let k = (0.5 + (n * target_hz) / sr).floor();
    let omega = (2.0 * PI * k) / n;
    let coeff = 2.0 * omega.cos();
    let (mut q1, mut q2) = (0.0_f32, 0.0_f32);
    for &x in samples {
        let q0 = coeff * q1 - q2 + x;
        q2 = q1;
        q1 = q0;
    }
    q1 * q1 + q2 * q2 - q1 * q2 * coeff
}

/// Detect dominant dual-tone FSK carriers via averaged FFT, demodulate bitstream, and recover ASCII / CTF flags.
pub fn decode_wav_fsk(mono: &[f32], sample_rate: u32) -> Option<FskResult> {
    let fft_size = 2048usize;
    if mono.len() < fft_size {
        return None;
    }
    let bins = fft_size / 2;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let mut avg_mag = vec![0.0_f32; bins];
    let step = (mono.len() - fft_size).max(1) / 32.min((mono.len() / fft_size).max(1));
    let step = step.max(fft_size / 2);

    let mut frame_cnt = 0usize;
    for start in (0..=mono.len() - fft_size).step_by(step) {
        let mut buf: Vec<Complex<f32>> = mono[start..start + fft_size]
            .iter()
            .map(|&s| Complex::new(s, 0.0))
            .collect();
        fft.process(&mut buf);
        for b in 4..bins {
            avg_mag[b] += buf[b].norm();
        }
        frame_cnt += 1;
    }
    if frame_cnt == 0 {
        return None;
    }

    let hz_per_bin = sample_rate as f32 / fft_size as f32;
    let min_sep_bins = (180.0 / hz_per_bin).ceil() as usize;

    let (b1, _) = avg_mag
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let (b2, &m2) = avg_mag
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx.abs_diff(b1) >= min_sep_bins)
        .max_by(|a, b| a.1.total_cmp(b.1))?;

    if m2 < avg_mag[b1] * 0.15 {
        return None;
    }

    let (f_low, f_high) = if b1 < b2 {
        (b1 as f32 * hz_per_bin, b2 as f32 * hz_per_bin)
    } else {
        (b2 as f32 * hz_per_bin, b1 as f32 * hz_per_bin)
    };

    // Sliding-window Goertzel discriminator (2 ms step, 6 ms window)
    let sr = sample_rate as f32;
    let win = ((sample_rate as usize) * 6 / 1000).max(32);
    let hop = ((sample_rate as usize) * 2 / 1000).max(12);
    if mono.len() < win * 4 {
        return None;
    }

    let mut states = Vec::new();
    for start in (0..=mono.len() - win).step_by(hop) {
        let sl = &mono[start..start + win];
        let p0 = goertzel(sl, sr, f_low);
        let p1 = goertzel(sl, sr, f_high);
        if p0 + p1 < 0.05 {
            continue;
        }
        states.push(if p1 >= p0 { 1u8 } else { 0u8 });
    }
    if states.len() < 16 {
        return None;
    }

    // Run-length encode to estimate single-bit duration in hop steps
    let mut runs: Vec<(u8, usize)> = Vec::new();
    for &st in &states {
        if let Some(last) = runs.last_mut() {
            if last.0 == st {
                last.1 += 1;
                continue;
            }
        }
        runs.push((st, 1));
    }
    if runs.len() < 4 {
        return None;
    }
    let mut lens: Vec<usize> = runs
        .iter()
        .filter(|r| r.1 >= 2)
        .map(|r| r.1)
        .collect();
    if lens.is_empty() {
        return None;
    }
    lens.sort_unstable();
    // Use 15th percentile of interior runs to avoid clipped head/tail run distortion
    let unit_hops = (lens[lens.len() / 6]).max(2) as f32;

    // Sample bit sequence across runs
    let mut bits_raw = Vec::new();
    for (st, len) in &runs {
        let count = ((*len as f32) / unit_hops).round().max(1.0) as usize;
        for _ in 0..count {
            bits_raw.push(*st);
        }
    }

    let bit_duration_ms = (unit_hops * hop as f32 * 1000.0) / sr;
    let baud_rate = 1000.0 / bit_duration_ms.max(0.01);

    let mut candidates = Vec::new();
    for invert in [false, true] {
        let mapped: Vec<u8> = bits_raw
            .iter()
            .map(|&b| if invert { b ^ 1 } else { b })
            .collect();
        for msb in [true, false] {
            for skip in 0..8usize {
                if mapped.len() <= skip + 16 {
                    continue;
                }
                let bytes: Vec<u8> = mapped[skip..]
                    .chunks_exact(8)
                    .map(|c| {
                        c.iter().enumerate().fold(0u8, |acc, (i, &bit)| {
                            if msb {
                                (acc << 1) | bit
                            } else {
                                acc | (bit << i)
                            }
                        })
                    })
                    .collect();
                let flag_hits = scan_magic_signatures(&bytes);
                let runs_ok = extract_printable_runs(&bytes, 6);
                if !flag_hits.is_empty() || runs_ok.iter().any(|r| r.len() >= 8) {
                    let mode_tag = format!(
                        "{} {}",
                        if invert { "f0=1,f1=0" } else { "f0=0,f1=1" },
                        if msb { "MSB" } else { "LSB" }
                    );
                    let line = if let Some(fh) = flag_hits.first() {
                        format!("[{mode_tag} off={skip}] {}", fh.preview)
                    } else {
                        format!("[{mode_tag} off={skip}] {}", ascii_preview(&bytes[..bytes.len().min(80)]))
                    };
                    if !candidates.contains(&line) {
                        candidates.push(line);
                    }
                }
            }
        }
    }

    Some(FskResult {
        freq_pair: (f_low, f_high),
        bit_duration_ms,
        baud_rate,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sstv_martin_m1_roundtrip_decodes_stripes() {
        let sr = 11025u32;
        let mut mono = Vec::new();
        let mut phase = 0.0_f32;
        let mut push_tone = |hz: f32, ms: f32| {
            let count = ((ms * sr as f32) / 1000.0).round() as usize;
            let dp = 2.0 * PI * hz / sr as f32;
            for _ in 0..count {
                mono.push(0.7 * phase.sin());
                phase += dp;
            }
        };

        // VIS calibration header for Martin M1 (code 44 = 0b00101100, parity bit7=1 -> 0xAC)
        push_tone(1900.0, 300.0);
        push_tone(1200.0, 10.0);
        push_tone(1900.0, 300.0);
        push_tone(1200.0, 30.0); // VIS start
        let vis = 44u8 | 0x80; // even parity
        for b in 0..8 {
            push_tone(if ((vis >> b) & 1) == 1 { 1100.0 } else { 1300.0 }, 30.0);
        }
        push_tone(1200.0, 30.0); // VIS stop

        // Encode 6 Martin M1 scanlines: left half WHITE [255,255,255], right half BLACK [0,0,0]
        let color_ms = 146.432_f32;
        for _ in 0..6 {
            push_tone(1200.0, 4.862); // sync
            push_tone(1500.0, 0.572); // porch
            // Green
            push_tone(2300.0, color_ms * 0.5);
            push_tone(1500.0, color_ms * 0.5);
            push_tone(1500.0, 0.572); // sep
            // Blue
            push_tone(2300.0, color_ms * 0.5);
            push_tone(1500.0, color_ms * 0.5);
            push_tone(1500.0, 0.572); // sep
            // Red
            push_tone(2300.0, color_ms * 0.5);
            push_tone(1500.0, color_ms * 0.5);
            push_tone(1500.0, 0.572); // sep
        }

        let (img, mode) = decode_wav_sstv(&mono, sr, SstvMode::Auto).unwrap();
        assert_eq!(mode, SstvMode::MartinM1);
        assert_eq!(img.dimensions(), (320, 256));
        let left_px = img.get_pixel(60, 2).0;
        let right_px = img.get_pixel(250, 2).0;
        assert!(left_px[0] > 210 && left_px[1] > 210 && left_px[2] > 210, "left={left_px:?}");
        assert!(right_px[0] < 45 && right_px[1] < 45 && right_px[2] < 45, "right={right_px:?}");
    }

    #[test]
    fn fsk_demodulator_recovers_flag() {
        let sr = 8000u32;
        let bit_samples = 80usize; // 100 baud (10 ms/bit)
        let msg = b"flag{fsk_audio_ok}";
        let mut mono = Vec::new();
        let mut phase = 0.0_f32;
        for &byte in msg {
            for b in (0..8).rev() {
                let bit = (byte >> b) & 1;
                let hz = if bit == 1 { 2200.0 } else { 1200.0 };
                let dp = 2.0 * PI * hz / sr as f32;
                for _ in 0..bit_samples {
                    mono.push(0.6 * phase.sin());
                    phase += dp;
                }
            }
        }
        let res = decode_wav_fsk(&mono, sr).unwrap();
        assert!(
            res.candidates.iter().any(|c| c.contains("flag{fsk_audio_ok}")),
            "candidates={:?}",
            res.candidates
        );
    }
}
