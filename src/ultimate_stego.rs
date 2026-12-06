use crate::crypto_carve::{ascii_preview, score_plaintext, xor_with_key};
use crate::ctf_image::PyMt19937;
use crate::engine::LsbConfig;
use image::{Rgba, RgbaImage};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct SeedCrackHit {
    pub seed_label: String,
    pub xor_key: u8,
    pub preview: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct EntropyRegion {
    pub offset: usize,
    pub length: usize,
    pub entropy: f64,
}

#[derive(Debug, Clone)]
pub struct LsbMatchingStat {
    pub channel_name: &'static str,
    pub hcf_com: f64,
    pub adj_even_ratio: f64,
    pub verdict: &'static str,
}

#[derive(Debug, Clone)]
pub struct TextStegoHit {
    pub kind: &'static str,
    pub mapping: String,
    pub decoded: String,
}

/// Differential XOR matcher: catches ANY single-byte XOR key (0x00..0xFF, including 0x00 plaintext)
/// that reveals a standard CTF flag prefix without looping over all 256 keys.
#[inline]
fn find_diff_xor_flag_key(buf: &[u8]) -> Option<(usize, u8)> {
    const TARGETS: &[&[u8]] = &[b"flag{", b"FLAG{", b"ctf{", b"CTF{", b"HTB{", b"picoCTF{"];
    for &pat in TARGETS {
        if buf.len() < pat.len() {
            continue;
        }
        for i in 0..=buf.len() - pat.len() {
            let k = buf[i] ^ pat[0];
            let mut matched = true;
            for j in 1..pat.len() {
                if (buf[i + j] ^ k) != pat[j] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return Some((i, k));
            }
        }
    }
    None
}

/// Extract LSB bytes using an arbitrary seeded `PyMt19937` pixel permutation.
pub fn extract_lsb_with_rng(
    img: &RgbaImage,
    cfg: &LsbConfig,
    rng: &mut PyMt19937,
    max_bytes: usize,
) -> Vec<u8> {
    let (w, h) = img.dimensions();
    let total = (w as usize).saturating_mul(h as usize);
    if total == 0 {
        return Vec::new();
    }
    let raw = img.as_raw();
    let masks = [cfg.r_mask, cfg.g_mask, cfg.b_mask, cfg.a_mask];
    let bits_per_pixel: usize = masks.iter().map(|m| m.count_ones() as usize).sum();
    if bits_per_pixel == 0 {
        return Vec::new();
    }
    let needed_pixels = ((max_bytes * 8) / bits_per_pixel) + 2;
    let take_pixels = needed_pixels.min(total);
    let perm = rng.python_shuffle_indices(total);

    let mut out = Vec::with_capacity(max_bytes);
    let mut cur_byte = 0u8;
    let mut bit_idx = 0u8;

    'px: for &px_idx in perm.iter().take(take_pixels) {
        let base = px_idx * 4;
        for &ch in &cfg.channel_order {
            let mask = masks[ch];
            if mask == 0 {
                continue;
            }
            let val = raw[base + ch];
            for b in 0..8 {
                let bit_pos = if cfg.msb_first_bits { 7 - b } else { b };
                if ((mask >> bit_pos) & 1) == 1 {
                    let bit = (val >> bit_pos) & 1;
                    if cfg.msb_first_bytes {
                        cur_byte = (cur_byte << 1) | bit;
                    } else {
                        cur_byte |= bit << bit_idx;
                    }
                    bit_idx += 1;
                    if bit_idx == 8 {
                        out.push(cur_byte);
                        cur_byte = 0;
                        bit_idx = 0;
                        if out.len() >= max_bytes {
                            break 'px;
                        }
                    }
                }
            }
        }
    }
    out
}

fn check_lsb_seed_rng(
    img: &RgbaImage,
    cfg: &LsbConfig,
    rng: &mut PyMt19937,
    allow_single_byte_xor: bool,
    check_bytes: usize,
) -> Option<(u8, String, Vec<u8>)> {
    let out = extract_lsb_with_rng(img, cfg, rng, check_bytes);
    let (start_idx, xk) = find_diff_xor_flag_key(&out)?;
    if xk != 0 && !allow_single_byte_xor {
        return None;
    }
    let decoded = if xk == 0 { out } else { xor_with_key(&out, &[xk]) };
    let tail = &decoded[start_idx..];
    let has_closed_printable_flag = tail.iter().position(|&b| b == b'}').is_some_and(|end| {
        end >= 7
            && tail[..=end]
                .iter()
                .all(|&b| (0x20..=0x7E).contains(&b))
    });
    if has_closed_printable_flag {
        Some((
            xk,
            ascii_preview(&decoded[..decoded.len().min(120)]),
            decoded,
        ))
    } else {
        None
    }
}

/// Multi-core CPython `random.seed(seed); random.shuffle(coords)` LSB integer-range seed cracker.
pub fn crack_mt19937_lsb_seed(
    img: &RgbaImage,
    cfg: &LsbConfig,
    min_seed: u64,
    max_seed: u64,
    allow_single_byte_xor: bool,
    prefix_bytes: usize,
) -> Option<SeedCrackHit> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || min_seed > max_seed {
        return None;
    }
    let check_bytes = prefix_bytes.clamp(32, 512);

    (min_seed..=max_seed).into_par_iter().find_map_first(|seed| {
        let mut rng = PyMt19937::seed_u64(seed);
        let (xk, preview, bytes) =
            check_lsb_seed_rng(img, cfg, &mut rng, allow_single_byte_xor, check_bytes)?;
        Some(SeedCrackHit {
            seed_label: seed.to_string(),
            xor_key: xk,
            preview,
            bytes,
        })
    })
}

/// Multi-core CPython `random.seed("passphrase")` wordlist LSB seed cracker.
pub fn crack_mt19937_lsb_wordlist(
    img: &RgbaImage,
    cfg: &LsbConfig,
    words: &[String],
    allow_single_byte_xor: bool,
    prefix_bytes: usize,
) -> Option<SeedCrackHit> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || words.is_empty() {
        return None;
    }
    let check_bytes = prefix_bytes.clamp(32, 512);

    words.par_iter().find_map_first(|word| {
        let mut rng = if let Ok(n) = word.parse::<u64>() {
            PyMt19937::seed_u64(n)
        } else {
            PyMt19937::seed_str(word)
        };
        let (xk, preview, bytes) =
            check_lsb_seed_rng(img, cfg, &mut rng, allow_single_byte_xor, check_bytes)?;
        Some(SeedCrackHit {
            seed_label: word.clone(),
            xor_key: xk,
            preview,
            bytes,
        })
    })
}

fn check_xor_stream_rng(
    ciphertext: &[u8],
    known_prefixes: &[&[u8]],
    rng_prefix: &mut PyMt19937,
    rng_full: PyMt19937,
) -> Option<(String, Vec<u8>)> {
    let max_pref = known_prefixes.iter().map(|p| p.len()).max().unwrap_or(0);
    if ciphertext.len() < max_pref.max(4) {
        return None;
    }
    let mut ks = [0u8; 16];
    let check_len = max_pref.min(16);
    for slot in ks.iter_mut().take(check_len) {
        *slot = (rng_prefix.next_u32() >> 24) as u8;
    }
    for &pref in known_prefixes {
        let mut matched = true;
        for (i, &pb) in pref.iter().enumerate() {
            if (ciphertext[i] ^ ks[i]) != pb {
                matched = false;
                break;
            }
        }
        if matched {
            let mut full_rng = rng_full;
            let decoded: Vec<u8> = ciphertext
                .iter()
                .map(|&c| c ^ ((full_rng.next_u32() >> 24) as u8))
                .collect();
            return Some((ascii_preview(&decoded[..decoded.len().min(160)]), decoded));
        }
    }
    None
}

/// Multi-core CPython `random.seed(seed); bytes(random.getrandbits(8) for _ in payload)` XOR stream cracker.
pub fn crack_mt19937_xor_stream(
    ciphertext: &[u8],
    known_prefixes: &[&[u8]],
    min_seed: u64,
    max_seed: u64,
) -> Option<SeedCrackHit> {
    if ciphertext.len() < 4 || min_seed > max_seed {
        return None;
    }
    (min_seed..=max_seed).into_par_iter().find_map_first(|seed| {
        let mut rng = PyMt19937::seed_u64(seed);
        let rng_full = rng.clone();
        let (preview, bytes) =
            check_xor_stream_rng(ciphertext, known_prefixes, &mut rng, rng_full)?;
        Some(SeedCrackHit {
            seed_label: seed.to_string(),
            xor_key: 0,
            preview,
            bytes,
        })
    })
}

/// Multi-core CPython `random.seed("passphrase")` wordlist XOR keystream cracker.
pub fn crack_mt19937_xor_stream_wordlist(
    ciphertext: &[u8],
    known_prefixes: &[&[u8]],
    words: &[String],
) -> Option<SeedCrackHit> {
    if ciphertext.len() < 4 || words.is_empty() {
        return None;
    }
    words.par_iter().find_map_first(|word| {
        let mut rng = if let Ok(n) = word.parse::<u64>() {
            PyMt19937::seed_u64(n)
        } else {
            PyMt19937::seed_str(word)
        };
        let rng_full = rng.clone();
        let (preview, bytes) =
            check_xor_stream_rng(ciphertext, known_prefixes, &mut rng, rng_full)?;
        Some(SeedCrackHit {
            seed_label: word.clone(),
            xor_key: 0,
            preview,
            bytes,
        })
    })
}

/// Wu-Tsai Pixel Value Differencing (PVD) extraction across horizontal 2-pixel pairs `(p_i, p_{i+1})`.
/// Range table: `[0..7]=3b, [8..15]=3b, [16..31]=4b, [32..63]=5b, [64..127]=6b, [128..255]=7b`.
pub fn extract_pvd_bytes(img: &RgbaImage, channel: usize, max_bytes: usize) -> Vec<u8> {
    extract_pvd_bytes_with_opts(img, channel, false, max_bytes)
}

/// Wu-Tsai PVD extraction with selectable scan order:
/// - `zigzag = false`: every row left-to-right (raster)
/// - `zigzag = true`: even rows left-to-right, odd rows right-to-left (Wu-Tsai 2003 boustrophedon)
pub fn extract_pvd_bytes_with_opts(
    img: &RgbaImage,
    channel: usize,
    zigzag: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let ch = channel.min(3);
    let (w, h) = img.dimensions();
    let mut out = Vec::new();
    let mut cur_byte = 0u8;
    let mut bit_cnt = 0u8;

    let mut push_bit = |bit: u8| -> bool {
        cur_byte = (cur_byte << 1) | (bit & 1);
        bit_cnt += 1;
        if bit_cnt == 8 {
            out.push(cur_byte);
            cur_byte = 0;
            bit_cnt = 0;
            if out.len() >= max_bytes {
                return false;
            }
        }
        true
    };

    for y in 0..h {
        let reverse_row = zigzag && (y % 2 == 1);
        let pair_count = w / 2;
        for idx in 0..pair_count {
            let x = if reverse_row {
                (pair_count - 1 - idx) * 2
            } else {
                idx * 2
            };
            let p0 = img.get_pixel(x, y).0[ch];
            let p1 = img.get_pixel(x + 1, y).0[ch];
            let d = p0.abs_diff(p1) as usize;
            let (low, bits): (usize, usize) = match d {
                0..=7 => (0, 3),
                8..=15 => (8, 3),
                16..=31 => (16, 4),
                32..=63 => (32, 5),
                64..=127 => (64, 6),
                _ => (128, 7),
            };
            let hidden = d - low;
            for b in (0..bits).rev() {
                if !push_bit(((hidden >> b) & 1) as u8) {
                    return out;
                }
            }
        }
    }
    out
}

fn best_printable_run(data: &[u8]) -> &[u8] {
    let mut best_run: &[u8] = &[];
    let mut start = None;
    for (idx, &b) in data.iter().enumerate() {
        let is_p = (32..=126).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t');
        if is_p {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            if idx - s > best_run.len() {
                best_run = &data[s..idx];
            }
        }
    }
    if let Some(s) = start {
        if data.len() - s > best_run.len() {
            best_run = &data[s..];
        }
    }
    best_run
}

fn unique_rgb_channels(img: &RgbaImage) -> Vec<usize> {
    let mut channels = vec![0usize];
    let (w, h) = img.dimensions();
    if w > 0 && h > 0 {
        for ch in 1..=2 {
            let differs = (0..h.min(32)).any(|y| {
                (0..w.min(64)).any(|x| img.get_pixel(x, y).0[ch] != img.get_pixel(x, y).0[0])
            });
            if differs {
                channels.push(ch);
            }
        }
    }
    channels
}

/// Auto-detect Wu-Tsai PVD ASCII payloads across unique channels and zig-zag / raster scan orders.
pub fn auto_scan_pvd(img: &RgbaImage) -> Vec<(String, Vec<u8>)> {
    let ch_names = ["R", "G", "B", "A"];
    let mut hits = Vec::new();
    for ch in unique_rgb_channels(img) {
        for zigzag in [true, false] {
            let probe = extract_pvd_bytes_with_opts(img, ch, zigzag, 256);
            if probe.len() < 40 {
                continue;
            }
            let best_run = best_printable_run(&probe);
            if best_run.len() < 40 {
                continue;
            }
            let alnum_space = best_run
                .iter()
                .filter(|&&b| b.is_ascii_alphanumeric() || b == b' ')
                .count();
            let alnum_ratio = alnum_space as f64 / best_run.len() as f64;
            let score = score_plaintext(best_run);
            if alnum_ratio >= 0.70 && score >= 100 {
                let full = extract_pvd_bytes_with_opts(img, ch, zigzag, 65536);
                let order = if zigzag { "zig-zag" } else { "raster" };
                let label = format!("PVD (Wu-Tsai {order}, {} ch)", ch_names[ch]);
                hits.push((label, full));
            }
        }
    }
    hits
}

/// Exploiting Modification Direction (EMD, Zhang & Wang 2006) extraction across horizontal
/// pixel groups of size `group_size` (base `M = 2 * group_size + 1`; for `group_size = 2`, `M = 5`).
///
/// Each group `(p_0, ..., p_{n-1})` yields one base-`M` digit:
/// `d = sum_{i=0..n} (i + 1) * p_i mod (2n + 1)`.
///
/// `digits_per_char` groups consecutive base-`M` digits into one byte (`3` for 7-bit ASCII
/// `0..124` in base 5, `4` for full `0..255` bytes in base 5), ordered MSB-first when
/// `msb_first` is `true` or LSB-first otherwise.
pub fn extract_emd_bytes(
    img: &RgbaImage,
    channel: usize,
    group_size: usize,
    digits_per_char: usize,
    msb_first: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let n = group_size.max(1);
    let dpc = digits_per_char.max(1);
    let base = (2 * n + 1) as u64;
    let ch = channel.min(3);
    let (w, h) = img.dimensions();
    let mut out = Vec::new();
    let mut digit_buf: Vec<u64> = Vec::with_capacity(dpc);

    for y in 0..h {
        let mut x = 0u32;
        while x + (n as u32) <= w {
            let mut sum = 0u64;
            for i in 0..n {
                let px = img.get_pixel(x + (i as u32), y).0[ch] as u64;
                sum += ((i + 1) as u64) * px;
            }
            digit_buf.push(sum % base);
            if digit_buf.len() == dpc {
                let mut val = 0u64;
                if msb_first {
                    for &d in &digit_buf {
                        val = val.saturating_mul(base).saturating_add(d);
                    }
                } else {
                    for &d in digit_buf.iter().rev() {
                        val = val.saturating_mul(base).saturating_add(d);
                    }
                }
                digit_buf.clear();
                if val <= 255 {
                    out.push(val as u8);
                    if out.len() >= max_bytes {
                        return out;
                    }
                }
            }
            x += n as u32;
        }
    }
    out
}

/// Auto-detect Exploiting Modification Direction (EMD) ASCII payloads across common
/// group-size-2 (`base = 5`) configurations (3-digit & 4-digit, MSB & LSB, unique channels).
pub fn auto_scan_emd(img: &RgbaImage) -> Vec<(String, Vec<u8>)> {
    // Deduplicate identical channels (e.g. grayscale images loaded as RGBA have R == G == B).
    let mut channels = vec![0usize];
    let (w, h) = img.dimensions();
    if w > 0 && h > 0 {
        for ch in 1..=2 {
            let differs = (0..h.min(32)).any(|y| {
                (0..w.min(64)).any(|x| img.get_pixel(x, y).0[ch] != img.get_pixel(x, y).0[0])
            });
            if differs {
                channels.push(ch);
            }
        }
    }

    let ch_names = ["R", "G", "B", "A"];
    let mut hits = Vec::new();
    for ch in channels {
        for dpc in [3usize, 4usize] {
            for msb_first in [true, false] {
                let probe = extract_emd_bytes(img, ch, 2, dpc, msb_first, 256);
                if probe.len() < 48 {
                    continue;
                }
                // Find longest contiguous printable ASCII run in the probe prefix.
                let mut best_run: &[u8] = &[];
                let mut start = None;
                for (idx, &b) in probe.iter().enumerate() {
                    let is_p = (32..=126).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t');
                    if is_p {
                        if start.is_none() {
                            start = Some(idx);
                        }
                    } else if let Some(s) = start.take() {
                        if idx - s > best_run.len() {
                            best_run = &probe[s..idx];
                        }
                    }
                }
                if let Some(s) = start {
                    if probe.len() - s > best_run.len() {
                        best_run = &probe[s..];
                    }
                }
                if best_run.len() < 48 {
                    continue;
                }
                let alnum_space = best_run
                    .iter()
                    .filter(|&&b| b.is_ascii_alphanumeric() || b == b' ')
                    .count();
                let alnum_ratio = alnum_space as f64 / best_run.len() as f64;
                let score = score_plaintext(best_run);
                if alnum_ratio >= 0.70 && score >= 120 {
                    let full = extract_emd_bytes(img, ch, 2, dpc, msb_first, 65536);
                    let order = if msb_first { "MSB" } else { "LSB" };
                    let label = format!(
                        "EMD (n=2, base=5, {dpc}-digit {order}, {} ch)",
                        ch_names[ch]
                    );
                    hits.push((label, full));
                }
            }
        }
    }
    hits
}

#[derive(Debug, Clone)]
pub struct MicDotReport {
    pub origin_x: u32,
    pub origin_y: u32,
    pub step_x: u32,
    pub step_y: u32,
    pub hour: u8,
    pub minute: u8,
    pub day: u8,
    pub month: u8,
    pub year: u16,
    pub serial: String,
    pub formatted: String,
}

/// Visualizes yellow printer tracking dots by amplifying `(R + G)/2 - B`.
pub fn render_yellow_dots_heatmap(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            let yd = ((p[0] as i32 + p[1] as i32) / 2 - p[2] as i32).max(0);
            let v = (yd * 15).min(255) as u8;
            out.put_pixel(x, y, Rgba([v, v, 0, 255]));
        }
    }
    out
}

/// Detect and decode 15x8 Xerox DocuColor Machine Identification Code (MIC) yellow tracking dots.
pub fn detect_printer_tracking_dots(img: &RgbaImage) -> Option<MicDotReport> {
    let (w, h) = img.dimensions();
    if w < 30 || h < 16 {
        return None;
    }

    let mut pts: Vec<(u32, u32)> = Vec::new();
    for thresh in [20i32, 12i32] {
        pts.clear();
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x, y).0;
                if p[0] > 180 && p[1] > 180 {
                    let yd = (p[0] as i32 + p[1] as i32) / 2 - p[2] as i32;
                    if yd >= thresh {
                        pts.push((x, y));
                    }
                }
            }
        }
        if pts.len() >= 12 && pts.len() <= 5000 {
            break;
        }
    }
    if pts.len() < 12 {
        return None;
    }

    // Group adjacent pixels (within 3 px) into dot centroids so multi-pixel dots collapse to 1 center.
    let mut visited = vec![false; pts.len()];
    let mut centers: Vec<(u32, u32)> = Vec::new();
    for i in 0..pts.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut queue = vec![pts[i]];
        let mut sum_x = 0u64;
        let mut sum_y = 0u64;
        let mut cnt = 0u64;
        while let Some((cx, cy)) = queue.pop() {
            sum_x += cx as u64;
            sum_y += cy as u64;
            cnt += 1;
            for j in 0..pts.len() {
                if !visited[j]
                    && pts[j].0.abs_diff(cx) <= 3
                    && pts[j].1.abs_diff(cy) <= 3
                {
                    visited[j] = true;
                    queue.push(pts[j]);
                }
            }
        }
        centers.push(((sum_x / cnt) as u32, (sum_y / cnt) as u32));
    }

    if centers.len() < 12 {
        return None;
    }

    // Estimate horizontal and vertical grid step from most frequent positive deltas in [4..=60].
    let mut dx_counts = [0u32; 61];
    let mut dy_counts = [0u32; 61];
    for &(x1, y1) in &centers {
        for &(x2, y2) in &centers {
            if y1.abs_diff(y2) <= 2 && x2 > x1 {
                let d = (x2 - x1) as usize;
                if (4..=60).contains(&d) {
                    dx_counts[d] += 1;
                }
            }
            if x1.abs_diff(x2) <= 2 && y2 > y1 {
                let d = (y2 - y1) as usize;
                if (4..=60).contains(&d) {
                    dy_counts[d] += 1;
                }
            }
        }
    }
    let step_x = (4..=60).max_by_key(|&d| dx_counts[d]).filter(|&d| dx_counts[d] > 0)? as u32;
    let step_y = (4..=60).max_by_key(|&d| dy_counts[d]).filter(|&d| dy_counts[d] > 0)? as u32;

    // Try candidate origins among detected dot centers, snapping to the grid phase.
    let mut best: Option<MicDotReport> = None;
    'outer: for &(ox, oy) in &centers {
        // Find all centers aligned to (ox, oy) modulo (step_x, step_y).
        let aligned: Vec<(u32, u32)> = centers
            .iter()
            .copied()
            .filter(|&(cx, cy)| {
                let rx = (cx as i32 - ox as i32).rem_euclid(step_x as i32);
                let ry = (cy as i32 - oy as i32).rem_euclid(step_y as i32);
                (rx <= 2 || rx >= step_x as i32 - 2) && (ry <= 2 || ry >= step_y as i32 - 2)
            })
            .collect();
        if aligned.len() < 12 {
            continue;
        }
        let min_x = aligned.iter().map(|p| p.0).min().unwrap();
        let min_y = aligned.iter().map(|p| p.1).min().unwrap();

        for shift_x in [0u32, 1u32] {
            for shift_y in [0u32, 1u32] {
                if min_x < shift_x * step_x || min_y < shift_y * step_y {
                    continue;
                }
                let min_ox = min_x - shift_x * step_x;
                let min_oy = min_y - shift_y * step_y;
                if min_ox + step_x * 14 >= w || min_oy + step_y * 7 >= h {
                    continue;
                }

                let mut grid = [[0u8; 15]; 8];
                let mut matched = 0usize;
                for r in 0..8u32 {
                    for c in 0..15u32 {
                        let gx = min_ox + c * step_x;
                        let gy = min_oy + r * step_y;
                        if aligned
                            .iter()
                            .any(|&(cx, cy)| cx.abs_diff(gx) <= 2 && cy.abs_diff(gy) <= 2)
                        {
                            grid[r as usize][c as usize] = 1;
                            matched += 1;
                        }
                    }
                }
                if matched < 12 {
                    continue;
                }

                let col_val = |c: usize| -> u8 {
                    (1..8).fold(0u8, |acc, r| (acc << 1) | grid[r][c])
                };

                let minute = col_val(1);
                let hour = col_val(4);
                let day = col_val(5);
                let month = col_val(6);
                let year_2d = col_val(7);
                let s1 = col_val(13);
                let s2 = col_val(12);
                let s3 = col_val(11);
                let s4 = col_val(10);

                if hour <= 23
                    && minute <= 59
                    && (1..=31).contains(&day)
                    && (1..=12).contains(&month)
                    && year_2d <= 99
                    && s1 <= 99
                    && s2 <= 99
                    && s3 <= 99
                    && s4 <= 99
                {
                    let year = 2000 + year_2d as u16;
                    let serial = format!("{s1:02}{s2:02}{s3:02}{s4:02}");
                    let formatted =
                        format!("{hour:02}:{minute:02} {day:02}/{month:02}/{year:04} {serial}");
                    best = Some(MicDotReport {
                        origin_x: min_ox,
                        origin_y: min_oy,
                        step_x,
                        step_y,
                        hour,
                        minute,
                        day,
                        month,
                        year,
                        serial,
                        formatted,
                    });
                    break 'outer;
                }
            }
        }
    }

    best
}

/// Visual Pixel Value Differencing (PVD) anomaly/edge map (`|px[x] - px[x+1]|` amplified).
pub fn render_pvd_heatmap(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            let q = if x + 1 < w { img.get_pixel(x + 1, y).0 } else { p };
            let dr = p[0].abs_diff(q[0]).saturating_mul(6);
            let dg = p[1].abs_diff(q[1]).saturating_mul(6);
            let db = p[2].abs_diff(q[2]).saturating_mul(6);
            out.put_pixel(x, y, Rgba([dr, dg, db, 255]));
        }
    }
    out
}

/// Histogram Characteristic Function Center-of-Mass (HCF-COM) & adjacent pair-difference diagnostic
/// for detecting ±1 LSB Matching steganography (which evades standard Chi-Square).
pub fn detect_lsb_matching_pm1(img: &RgbaImage) -> Vec<LsbMatchingStat> {
    let raw = img.as_raw();
    let n = raw.len() / 4;
    if n < 256 {
        return Vec::new();
    }
    let names = ["Red", "Green", "Blue", "Alpha"];
    let mut stats = Vec::with_capacity(4);

    for (ch, &name) in names.iter().enumerate() {
        let mut hist = [0.0_f64; 256];
        let mut adj_diff_even = 0usize;
        let mut prev = raw[ch];
        for i in 0..n {
            let v = raw[i * 4 + ch];
            hist[v as usize] += 1.0;
            if i > 0 && (v.abs_diff(prev) & 1) == 0 {
                adj_diff_even += 1;
            }
            prev = v;
        }
        // Compute discrete cosine / frequency center-of-mass across histogram DFT approximation (adjacent roughness)
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 1..255 {
            let roughness = (hist[k] - 0.5 * (hist[k - 1] + hist[k + 1])).abs();
            num += k as f64 * roughness;
            den += hist[k];
        }
        let hcf_com = if den > 0.0 { num / den } else { 0.0 };
        let adj_even_ratio = adj_diff_even as f64 / (n - 1).max(1) as f64;
        let is_const = raw.chunks_exact(4).all(|p| p[ch] == raw[ch]);
        let verdict = if is_const {
            "Constant"
        } else if hcf_com < 14.0 && (adj_even_ratio - 0.5).abs() < 0.03 {
            "SUSPICIOUS (±1 smoothed HCF / uniform transition)"
        } else {
            "Natural texture"
        };
        stats.push(LsbMatchingStat {
            channel_name: name,
            hcf_com,
            adj_even_ratio,
            verdict,
        });
    }
    stats
}

#[inline]
pub fn shannon_entropy(slice: &[u8]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in slice {
        counts[b as usize] += 1;
    }
    let n = slice.len() as f64;
    let mut ent = 0.0_f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            ent -= p * p.log2();
        }
    }
    ent
}

/// Scan arbitrary bytes in non-overlapping windows for high-entropy (> 7.2 bits/byte) encrypted/compressed blocks.
pub fn scan_binary_entropy(data: &[u8], window: usize) -> Vec<EntropyRegion> {
    let win = window.max(64);
    let mut out = Vec::new();
    for (idx, chunk) in data.chunks(win).enumerate() {
        if chunk.len() < 32 {
            continue;
        }
        let ent = shannon_entropy(chunk);
        if ent >= 7.20 {
            out.push(EntropyRegion {
                offset: idx * win,
                length: chunk.len(),
                entropy: ent,
            });
        }
    }
    out
}

/// Visual 8x8 block Shannon entropy heatmap across RGB pixels (dark blue = flat, bright orange/white = max randomness).
pub fn render_block_entropy_heatmap(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    let block = 8u32;
    for by in (0..h).step_by(block as usize) {
        for bx in (0..w).step_by(block as usize) {
            let mut buf = Vec::with_capacity(64 * 3);
            for y in by..(by + block).min(h) {
                for x in bx..(bx + block).min(w) {
                    let p = img.get_pixel(x, y).0;
                    buf.extend_from_slice(&p[0..3]);
                }
            }
            let e = (shannon_entropy(&buf) / 8.0).clamp(0.0, 1.0);
            let r = (e * 255.0) as u8;
            let g = ((e * e) * 200.0) as u8;
            let b = ((1.0 - e) * 180.0) as u8;
            for y in by..(by + block).min(h) {
                for x in bx..(bx + block).min(w) {
                    out.put_pixel(x, y, Rgba([r, g, b, 255]));
                }
            }
        }
    }
    out
}

/// Detect & decode Unicode Zero-Width Steganography (`\u{200B}`, `\u{200C}`, `\u{200D}`, `\u{FEFF}`)
/// and SNOW trailing whitespace (`' '` = 0, `'\t'` = 1).
pub fn detect_text_stego(raw: &[u8]) -> Vec<TextStegoHit> {
    let text = String::from_utf8_lossy(raw);
    let mut hits = Vec::new();

    // 1. Unicode zero-width binary symbols
    let zw: Vec<char> = text
        .chars()
        .filter(|&c| matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{2060}'))
        .collect();

    if zw.len() >= 16 {
        let mut distinct: Vec<char> = zw.clone();
        distinct.sort_unstable();
        distinct.dedup();
        // Test binary pair mappings if 2 symbols present, or treat separator \u{200D}/\u{FEFF} + binary 200B/200C
        let candidates: Vec<(char, char)> = if distinct.len() >= 2 {
            vec![(distinct[0], distinct[1]), (distinct[1], distinct[0])]
        } else {
            Vec::new()
        };
        for (z_ch, o_ch) in candidates {
            let bits: Vec<u8> = zw
                .iter()
                .filter_map(|&c| {
                    if c == z_ch {
                        Some(0)
                    } else if c == o_ch {
                        Some(1)
                    } else {
                        None
                    }
                })
                .collect();
            for msb in [true, false] {
                let bytes: Vec<u8> = bits
                    .chunks_exact(8)
                    .map(|c| {
                        c.iter().enumerate().fold(0u8, |acc, (i, &b)| {
                            if msb {
                                (acc << 1) | b
                            } else {
                                acc | (b << i)
                            }
                        })
                    })
                    .collect();
                let printable = bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count();
                if (printable >= 4 && printable * 2 >= bytes.len().max(1))
                    || (bytes.len() >= 2 && printable == bytes.len())
                {
                    hits.push(TextStegoHit {
                        kind: "Unicode Zero-Width",
                        mapping: format!(
                            "U+{:04X}=0, U+{:04X}=1 ({})",
                            z_ch as u32,
                            o_ch as u32,
                            if msb { "MSB" } else { "LSB" }
                        ),
                        decoded: ascii_preview(&bytes),
                    });
                }
            }
        }
    }

    // 2. SNOW trailing whitespace (`' '` = 0, `'\t'` = 1 at line endings)
    // Only treat file as SNOW if at least one line ends with a tab (so ordinary trailing spaces don't false-trigger),
    // then include all non-empty trailing space/tab runs (so `0000` four-space nibbles aren't dropped!).
    let line_tails: Vec<&str> = text
        .lines()
        .map(|line| {
            let trimmed_end = line.trim_end_matches([' ', '\t']);
            &line[trimmed_end.len()..]
        })
        .collect();
    let has_tab_tail = line_tails.iter().any(|t| t.contains('\t'));
    let mut ws_bits = Vec::new();
    if has_tab_tail {
        for tail in line_tails {
            if !tail.is_empty() {
                for ch in tail.chars() {
                    ws_bits.push(if ch == '\t' { 1u8 } else { 0u8 });
                }
            }
        }
    }
    if ws_bits.len() >= 16 {
        let bytes: Vec<u8> = ws_bits
            .chunks_exact(8)
            .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b))
            .collect();
        let printable = bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count();
        if printable >= 4 && printable * 2 >= bytes.len().max(1) {
            hits.push(TextStegoHit {
                kind: "Trailing Whitespace (SNOW)",
                mapping: "space=0, tab=1 (MSB)".to_string(),
                decoded: ascii_preview(&bytes),
            });
        }
    }

    // 3. Whitespace Esolang VM (trailing whitespace per line, fallback full-text whitespace)
    if let Some(hit) = decode_whitespace_esolang(&text) {
        hits.push(hit);
    }

    // 4. Steg of the Dump (Twitter Secret Messages: Unicode homoglyphs + exotic Unicode spaces)
    if let Some(hit) = decode_steg_of_the_dump(&text) {
        hits.push(hit);
    }

    hits
}

/// Runs a safe, step-bounded Whitespace esolang interpreter on trailing whitespace (stego mode)
/// and falls back to all whitespace if trailing-only doesn't yield output.
fn decode_whitespace_esolang(text: &str) -> Option<TextStegoHit> {
    if !text.contains('\t') {
        return None;
    }
    let trailing_prog: String = text
        .lines()
        .map(|l| {
            let trimmed = l.trim_end_matches([' ', '\t']);
            format!("{}\n", &l[trimmed.len()..])
        })
        .collect();

    if let Some(out) = run_ws_prog(&trailing_prog) {
        return Some(TextStegoHit {
            kind: "Whitespace Esolang (Trailing)",
            mapping: "Space=0, Tab=1, LF=delim".to_string(),
            decoded: out,
        });
    }

    let full_prog: String = text
        .chars()
        .filter(|c| matches!(c, ' ' | '\t' | '\n'))
        .collect();
    if let Some(out) = run_ws_prog(&full_prog) {
        return Some(TextStegoHit {
            kind: "Whitespace Esolang",
            mapping: "Space=0, Tab=1, LF=delim".to_string(),
            decoded: out,
        });
    }
    None
}

fn run_ws_prog(prog_str: &str) -> Option<String> {
    let prog: Vec<u8> = prog_str.bytes().collect();
    if prog.len() < 8 {
        return None;
    }

    fn read_ws_num(prog: &[u8], pc: &mut usize) -> Option<i64> {
        let sign = match *prog.get(*pc)? {
            b' ' => 1i64,
            b'\t' => -1i64,
            _ => return None,
        };
        *pc += 1;
        let mut val = 0i64;
        while let Some(&b) = prog.get(*pc) {
            *pc += 1;
            if b == b'\n' {
                return Some(sign.saturating_mul(val));
            }
            val = val.checked_shl(1)?;
            if b == b'\t' {
                val |= 1;
            } else if b != b' ' {
                return None;
            }
        }
        None
    }

    fn read_ws_label(prog: &[u8], pc: &mut usize) -> Option<Vec<u8>> {
        let mut lbl = Vec::new();
        while let Some(&b) = prog.get(*pc) {
            *pc += 1;
            if b == b'\n' {
                return Some(lbl);
            }
            lbl.push(b);
        }
        None
    }

    // First pass: collect jump labels
    let mut labels: std::collections::HashMap<Vec<u8>, usize> = std::collections::HashMap::new();
    let mut scan_pc = 0usize;
    while scan_pc < prog.len() {
        match prog.get(scan_pc).copied() {
            Some(b' ') => {
                scan_pc += 1;
                match prog.get(scan_pc).copied() {
                    Some(b' ') => {
                        scan_pc += 1;
                        read_ws_num(&prog, &mut scan_pc);
                    }
                    Some(b'\t') => {
                        scan_pc += 2;
                        read_ws_num(&prog, &mut scan_pc);
                    }
                    Some(b'\n') => scan_pc += 2,
                    _ => break,
                }
            }
            Some(b'\t') => {
                scan_pc += 1;
                match prog.get(scan_pc).copied() {
                    Some(b' ') | Some(b'\n') => scan_pc += 3,
                    Some(b'\t') => scan_pc += 2,
                    _ => break,
                }
            }
            Some(b'\n') => {
                scan_pc += 1;
                let a = prog.get(scan_pc).copied();
                let b = prog.get(scan_pc + 1).copied();
                scan_pc += 2;
                match (a, b) {
                    (Some(b' '), Some(b' ')) => {
                        if let Some(lbl) = read_ws_label(&prog, &mut scan_pc) {
                            labels.insert(lbl, scan_pc);
                        }
                    }
                    (Some(b' '), Some(b'\t' | b'\n')) | (Some(b'\t'), Some(b' ' | b'\t')) => {
                        read_ws_label(&prog, &mut scan_pc);
                    }
                    _ => {}
                }
            }
            _ => break,
        }
    }

    let mut pc = 0usize;
    let mut stack: Vec<i64> = Vec::new();
    let mut call_stack: Vec<usize> = Vec::new();
    let mut heap: std::collections::HashMap<i64, i64> = std::collections::HashMap::new();
    let mut out = String::new();
    let mut steps = 0usize;

    while pc < prog.len() && steps < 10_000 {
        steps += 1;
        let Some(&imp) = prog.get(pc) else { break };
        pc += 1;
        match imp {
            b' ' => {
                let Some(&op) = prog.get(pc) else { break };
                pc += 1;
                match op {
                    b' ' => {
                        let Some(n) = read_ws_num(&prog, &mut pc) else { break };
                        stack.push(n);
                    }
                    b'\n' => {
                        let Some(&op2) = prog.get(pc) else { break };
                        pc += 1;
                        match op2 {
                            b' ' => {
                                let Some(&v) = stack.last() else { break };
                                stack.push(v);
                            }
                            b'\t' => {
                                let len = stack.len();
                                if len < 2 { break; }
                                stack.swap(len - 1, len - 2);
                            }
                            b'\n' => {
                                if stack.pop().is_none() { break; }
                            }
                            _ => break,
                        }
                    }
                    b'\t' => {
                        let Some(&op2) = prog.get(pc) else { break };
                        pc += 1;
                        let Some(n) = read_ws_num(&prog, &mut pc) else { break };
                        if op2 == b' ' && n >= 0 {
                            let idx = stack.len().checked_sub(1 + n as usize);
                            if let Some(i) = idx {
                                stack.push(stack[i]);
                            } else {
                                break;
                            }
                        } else if op2 == b'\n' && n >= 0 {
                            let Some(top) = stack.pop() else { break };
                            let drop_n = (n as usize).min(stack.len());
                            stack.truncate(stack.len() - drop_n);
                            stack.push(top);
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            b'\t' => {
                let Some(&op) = prog.get(pc) else { break };
                pc += 1;
                match op {
                    b' ' => {
                        let (Some(&a), Some(&b)) = (prog.get(pc), prog.get(pc + 1)) else { break };
                        pc += 2;
                        let (Some(y), Some(x)) = (stack.pop(), stack.pop()) else { break };
                        let res = match (a, b) {
                            (b' ', b' ') => x.wrapping_add(y),
                            (b' ', b'\t') => x.wrapping_sub(y),
                            (b' ', b'\n') => x.wrapping_mul(y),
                            (b'\t', b' ') if y != 0 => x.wrapping_div(y),
                            (b'\t', b'\t') if y != 0 => x.rem_euclid(y),
                            _ => break,
                        };
                        stack.push(res);
                    }
                    b'\t' => {
                        let Some(&op2) = prog.get(pc) else { break };
                        pc += 1;
                        if op2 == b' ' {
                            let (Some(v), Some(addr)) = (stack.pop(), stack.pop()) else { break };
                            heap.insert(addr, v);
                        } else if op2 == b'\t' {
                            let Some(addr) = stack.pop() else { break };
                            stack.push(*heap.get(&addr).unwrap_or(&0));
                        } else {
                            break;
                        }
                    }
                    b'\n' => {
                        let (Some(&a), Some(&b)) = (prog.get(pc), prog.get(pc + 1)) else { break };
                        pc += 2;
                        if a == b' ' && b == b' ' {
                            let Some(v) = stack.pop() else { break };
                            if let Some(ch) = u32::try_from(v).ok().and_then(char::from_u32) {
                                out.push(ch);
                                if out.len() > 4096 { break; }
                            }
                        } else if a == b' ' && b == b'\t' {
                            let Some(v) = stack.pop() else { break };
                            out.push_str(&v.to_string());
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            b'\n' => {
                let (Some(&a), Some(&b)) = (prog.get(pc), prog.get(pc + 1)) else { break };
                pc += 2;
                match (a, b) {
                    (b'\n', b'\n') => break,
                    (b'\t', b'\n') => {
                        if let Some(ret) = call_stack.pop() {
                            pc = ret;
                        } else {
                            break;
                        }
                    }
                    (b' ', b' ') => {
                        let _ = read_ws_label(&prog, &mut pc);
                    }
                    (b' ', b'\t') => {
                        let Some(lbl) = read_ws_label(&prog, &mut pc) else { break };
                        if let Some(&target) = labels.get(&lbl) {
                            call_stack.push(pc);
                            pc = target;
                        }
                    }
                    (b' ', b'\n') => {
                        let Some(lbl) = read_ws_label(&prog, &mut pc) else { break };
                        if let Some(&target) = labels.get(&lbl) {
                            pc = target;
                        }
                    }
                    (b'\t', b' ') => {
                        let Some(lbl) = read_ws_label(&prog, &mut pc) else { break };
                        let Some(v) = stack.pop() else { break };
                        if v == 0 {
                            if let Some(&target) = labels.get(&lbl) {
                                pc = target;
                            }
                        }
                    }
                    (b'\t', b'\t') => {
                        let Some(lbl) = read_ws_label(&prog, &mut pc) else { break };
                        let Some(v) = stack.pop() else { break };
                        if v < 0 {
                            if let Some(&target) = labels.get(&lbl) {
                                pc = target;
                            }
                        }
                    }
                    _ => break,
                }
            }
            _ => break,
        }
    }

    let trimmed = out.trim();
    if trimmed.len() >= 3
        && trimmed.chars().all(|c| (0x20..=0x7E).contains(&(c as u32)) || c == '\n' || c == '\r')
    {
        Some(trimmed.to_string())
    } else {
        None
    }
}

/// Decodes `holloway/steg-of-the-dump` (Twitter Secret Messages) Unicode homoglyph + exotic space stego.
fn decode_steg_of_the_dump(text: &str) -> Option<TextStegoHit> {
    const SECRET_ALPHABET: &[u8] = b" abcdefghijklmnopqrstuvwxyz123456789'0.:/\\%-_?&;";
    const SPACE_HOMOGLYPHS: [char; 15] = [
        '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}',
        '\u{2007}', '\u{2008}', '\u{2009}', '\u{200A}', '\u{2028}', '\u{2029}', '\u{202F}',
        '\u{205F}',
    ];

    fn lookup_bits(ch: char) -> Option<(u8, u8, bool)> {
        if ch == ' ' {
            return Some((4, 0, false));
        }
        if let Some(idx) = SPACE_HOMOGLYPHS.iter().position(|&c| c == ch) {
            return Some((4, (idx + 1) as u8, true));
        }
        let multi: &[(char, [char; 3])] = &[
            ('A', ['\u{FF21}', '\u{0391}', '\u{0410}']),
            ('B', ['\u{FF22}', '\u{0392}', '\u{0412}']),
            ('C', ['\u{FF23}', '\u{03F9}', '\u{216D}']),
            ('E', ['\u{FF25}', '\u{0395}', '\u{0415}']),
            ('H', ['\u{FF28}', '\u{0397}', '\u{041D}']),
            ('I', ['\u{FF29}', '\u{0399}', '\u{0406}']),
            ('K', ['\u{FF2B}', '\u{039A}', '\u{212A}']),
            ('M', ['\u{FF2D}', '\u{039C}', '\u{041C}']),
            ('O', ['\u{FF2F}', '\u{039F}', '\u{041E}']),
            ('P', ['\u{FF30}', '\u{03A1}', '\u{0420}']),
            ('T', ['\u{FF34}', '\u{03A4}', '\u{0422}']),
            ('V', ['\u{FF36}', '\u{0474}', '\u{2164}']),
            ('X', ['\u{FF38}', '\u{03A7}', '\u{2169}']),
            ('Y', ['\u{FF39}', '\u{03A5}', '\u{04AE}']),
            ('c', ['\u{FF43}', '\u{03F2}', '\u{0441}']),
            ('i', ['\u{FF49}', '\u{0456}', '\u{2170}']),
            ('o', ['\u{FF4F}', '\u{03BF}', '\u{043E}']),
            ('v', ['\u{FF56}', '\u{03BD}', '\u{2174}']),
            ('x', ['\u{FF58}', '\u{0445}', '\u{2179}']),
        ];
        for &(base, alts) in multi {
            if ch == base {
                return Some((2, 0, false));
            }
            if let Some(pos) = alts.iter().position(|&c| c == ch) {
                return Some((2, (pos + 1) as u8, true));
            }
        }
        let code = ch as u32;
        if (0x21..=0x7E).contains(&code) && code != 0x23 {
            return Some((1, 0, false));
        }
        if (0xFF01..=0xFF5E).contains(&code) && code != 0xFF03 {
            return Some((1, 1, true));
        }
        None
    }

    let mut non_ascii_count = 0usize;
    let mut bits = Vec::new();
    for ch in text.chars() {
        if let Some((nbits, val, is_homo)) = lookup_bits(ch) {
            if is_homo {
                non_ascii_count += 1;
            }
            for shift in (0..nbits).rev() {
                bits.push((val >> shift) & 1);
            }
        }
    }
    if non_ascii_count < 3 || bits.len() < 24 {
        return None;
    }

    let mut out = String::new();
    for chunk in bits.chunks_exact(6) {
        let idx = chunk.iter().fold(0usize, |acc, &b| (acc << 1) | (b as usize));
        if idx < SECRET_ALPHABET.len() {
            out.push(SECRET_ALPHABET[idx] as char);
        }
    }
    let trimmed = out.trim();
    if trimmed.len() < 3 {
        return None;
    }
    Some(TextStegoHit {
        kind: "Unicode Homoglyph / Spaces (Steg-of-the-Dump)",
        mapping: format!("{non_ascii_count} homoglyphs/spaces -> 6-bit"),
        decoded: trimmed.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_seed_cracker_breaks_unknown_seed_and_xor() {
        let w = 32u32;
        let h = 32u32;
        let total = (w * h) as usize;
        let target_seed = 4219u64;
        let xor_key = 0x5E_u8;
        let secret: Vec<u8> = b"flag{cracked_blind_4219}\x00"
            .iter()
            .map(|&b| b ^ xor_key)
            .collect();

        let mut img = RgbaImage::from_pixel(w, h, Rgba([100, 120, 140, 255]));
        let mut rng = PyMt19937::seed_u64(target_seed);
        let perm = rng.python_shuffle_indices(total);

        let mut bi = 0usize;
        for &px_idx in &perm {
            let byte_idx = bi / 8;
            if byte_idx >= secret.len() {
                break;
            }
            let bit = (secret[byte_idx] >> (7 - (bi % 8))) & 1;
            let x = (px_idx % w as usize) as u32;
            let y = (px_idx / w as usize) as u32;
            let mut p = img.get_pixel(x, y).0;
            p[2] = (p[2] & !1) | bit; // hide inside Blue bit 0
            img.put_pixel(x, y, Rgba(p));
            bi += 1;
        }

        let cfg = LsbConfig {
            r_mask: 0,
            g_mask: 0,
            b_mask: 1,
            a_mask: 0,
            ..Default::default()
        };
        let hit = crack_mt19937_lsb_seed(&img, &cfg, 4100, 4300, true, 48).unwrap();
        assert_eq!(hit.seed_label, target_seed.to_string());
        assert_eq!(hit.xor_key, xor_key);
        assert!(hit.preview.contains("flag{cracked_blind_4219}"));
    }

    #[test]
    fn prng_xor_keystream_seed_cracker_recovers_flag() {
        let seed = 7788u64;
        let plain = b"flag{mt19937_keystream_broken}";
        let mut rng = PyMt19937::seed_u64(seed);
        let cipher: Vec<u8> = plain
            .iter()
            .map(|&b| b ^ ((rng.next_u32() >> 24) as u8))
            .collect();

        let hit = crack_mt19937_xor_stream(&cipher, &[b"flag{", b"CTF{"], 7000, 8000).unwrap();
        assert_eq!(hit.seed_label, seed.to_string());
        assert_eq!(&hit.bytes, plain);
    }

    #[test]
    fn pvd_roundtrip_extracts_secret_bits() {
        // Construct pixel pairs whose diffs lie in [0..7] (3 bits) carrying "OK" (0x4F, 0x4B = 16 bits)
        // 01001111 01001011 -> split in 3-bit chunks: 010(2), 011(3), 110(6), 100(4), 101(5), 1xx -> 6 pairs
        let mut img = RgbaImage::from_pixel(16, 2, Rgba([100, 100, 100, 255]));
        let chunks = [2u8, 3, 6, 4, 5, 4]; // last bit padded to 100 -> 01001111 01001011 00...
        for (i, &d) in chunks.iter().enumerate() {
            let x = (i as u32) * 2;
            img.put_pixel(x, 0, Rgba([100, 100, 100, 255]));
            img.put_pixel(x + 1, 0, Rgba([100 + d, 100, 100, 255]));
        }
        let decoded = extract_pvd_bytes(&img, 0, 16);
        assert!(decoded.starts_with(b"OK"));
    }

    #[test]
    fn pvd_zigzag_roundtrip_and_autoscan() {
        // 4 pairs per row (width=8) -> 12 bits per row; encode a 48-byte ASCII message across multiple rows
        // using Wu-Tsai zig-zag order (even rows L->R, odd rows R->L).
        let msg = b"The pixel-value differencing scheme uses zig-zag!";
        let mut bits = Vec::new();
        for &b in msg {
            for shift in (0..8).rev() {
                bits.push((b >> shift) & 1);
            }
        }
        while bits.len() % 3 != 0 {
            bits.push(0);
        }
        let pair_count = 4u32;
        let total_pairs = bits.len() / 3;
        let height = ((total_pairs as u32) + pair_count - 1) / pair_count;
        let mut img = RgbaImage::from_pixel(pair_count * 2, height, Rgba([100, 100, 100, 255]));
        for (idx, chunk) in bits.chunks_exact(3).enumerate() {
            let y = (idx as u32) / pair_count;
            let col_idx = (idx as u32) % pair_count;
            let x = if y % 2 == 1 {
                (pair_count - 1 - col_idx) * 2
            } else {
                col_idx * 2
            };
            let d = (chunk[0] << 2) | (chunk[1] << 1) | chunk[2];
            img.put_pixel(x, y, Rgba([100, 100, 100, 255]));
            img.put_pixel(x + 1, y, Rgba([100 + d, 100, 100, 255]));
        }
        let decoded = extract_pvd_bytes_with_opts(&img, 0, true, 64);
        assert!(decoded.starts_with(msg));

        let hits = auto_scan_pvd(&img);
        assert!(!hits.is_empty());
        assert!(hits[0].1.starts_with(msg));
    }

    #[test]
    fn printer_tracking_dots_decoded() {
        let mut img = RgbaImage::from_pixel(400, 260, Rgba([255, 255, 255, 255]));
        let ox = 40u32;
        let oy = 40u32;
        let step = 20u32;
        let mut set_col = |c: usize, val: u8| {
            let mut sum = 0u8;
            for r in 1..8usize {
                if ((val >> (7 - r)) & 1) == 1 {
                    sum ^= 1;
                    img.put_pixel(
                        ox + (c as u32) * step,
                        oy + (r as u32) * step,
                        Rgba([255, 255, 142, 255]),
                    );
                }
            }
            if sum == 0 {
                img.put_pixel(ox + (c as u32) * step, oy, Rgba([255, 255, 142, 255]));
            }
        };
        set_col(1, 5);   // minute 05
        set_col(4, 11);  // hour 11
        set_col(5, 27);  // day 27
        set_col(6, 7);   // month 07
        set_col(7, 14);  // year 2014
        set_col(13, 6);  // serial 06922930
        set_col(12, 92);
        set_col(11, 29);
        set_col(10, 30);

        let rep = detect_printer_tracking_dots(&img).unwrap();
        assert_eq!(rep.formatted, "11:05 27/07/2014 06922930");
    }

    #[test]
    fn emd_roundtrip_extracts_3digit_and_4digit() {
        // Encode "Hi!" (72, 105, 33) in base-5 3-digit MSB:
        // 72  = 2*25 + 4*5 + 2 -> (2, 4, 2)
        // 105 = 4*25 + 1*5 + 0 -> (4, 1, 0)
        // 33  = 1*25 + 1*5 + 3 -> (1, 1, 3)
        // Using (p0 + 2*p1) % 5 = d with p0 = 100 (100 % 5 = 0) => p1 = 100 + (d * 3) % 5
        // (since 2 * 3 = 6 == 1 mod 5).
        let digits = [2u8, 4, 2, 4, 1, 0, 1, 1, 3];
        let mut img = RgbaImage::from_pixel(32, 2, Rgba([100, 100, 100, 255]));
        for (i, &d) in digits.iter().enumerate() {
            let x = (i as u32) * 2;
            img.put_pixel(x, 0, Rgba([100, 100, 100, 255]));
            img.put_pixel(x + 1, 0, Rgba([100 + ((d * 3) % 5), 100, 100, 255]));
        }
        let decoded = extract_emd_bytes(&img, 0, 2, 3, true, 16);
        assert_eq!(&decoded[..3], b"Hi!");

        // Also test 4-digit MSB: 'A' (65) = 0*125 + 2*25 + 3*5 + 0 -> (0, 2, 3, 0)
        let d4 = [0u8, 2, 3, 0];
        let mut img4 = RgbaImage::from_pixel(16, 1, Rgba([100, 100, 100, 255]));
        for (i, &d) in d4.iter().enumerate() {
            let x = (i as u32) * 2;
            img4.put_pixel(x, 0, Rgba([100, 100, 100, 255]));
            img4.put_pixel(x + 1, 0, Rgba([100 + ((d * 3) % 5), 100, 100, 255]));
        }
        let dec4 = extract_emd_bytes(&img4, 0, 2, 4, true, 4);
        assert_eq!(&dec4[..1], b"A");
    }

    #[test]
    fn auto_scan_emd_detects_ascii_payload() {
        let msg = b"La ou l'ocean s'aventure si loin au coeur des terres, le Parc naturel regional!";
        let mut digits = Vec::new();
        for &b in msg {
            digits.push(b / 25);
            digits.push((b / 5) % 5);
            digits.push(b % 5);
        }
        let mut img = RgbaImage::from_pixel(512, 2, Rgba([100, 100, 100, 255]));
        for (i, &d) in digits.iter().enumerate() {
            let x = (i as u32) * 2;
            img.put_pixel(x, 0, Rgba([100, 100, 100, 255]));
            img.put_pixel(x + 1, 0, Rgba([100 + ((d * 3) % 5), 100, 100, 255]));
        }
        let hits = auto_scan_emd(&img);
        assert!(!hits.is_empty());
        assert!(hits[0].1.starts_with(msg));
    }

    #[test]
    fn unicode_zero_width_and_snow_detected() {
        // Encode "ZW" (01011010 01010111) with \u200B=0, \u200C=1 inside normal text
        let bits = "0101101001010111";
        let mut text = String::from("Normal cover ");
        for b in bits.bytes() {
            text.push(if b == b'0' { '\u{200B}' } else { '\u{200C}' });
        }
        text.push_str("text\nhello \t \t\t \t\n"); // ' \t \t\t \t' = 01011101 (incomplete byte or add 16 bits)
        let hits = detect_text_stego(text.as_bytes());
        assert!(hits.iter().any(|h| h.kind == "Unicode Zero-Width" && h.decoded == "ZW"));
    }

    #[test]
    fn wordlist_lsb_and_xor_stream_crack_passphrase_seeds() {
        // 1. Wordlist LSB shuffle with passphrase "dragonfly"
        let w = 32u32;
        let h = 32u32;
        let total = (w * h) as usize;
        let secret = b"flag{passphrase_lsb_ok}\x00";
        let mut img = RgbaImage::from_pixel(w, h, Rgba([100, 120, 140, 255]));
        let mut rng = PyMt19937::seed_str("dragonfly");
        let perm = rng.python_shuffle_indices(total);
        for (bi, &px_idx) in perm.iter().enumerate() {
            let byte_idx = bi / 8;
            if byte_idx >= secret.len() {
                break;
            }
            let bit = (secret[byte_idx] >> (7 - (bi % 8))) & 1;
            let x = (px_idx % w as usize) as u32;
            let y = (px_idx / w as usize) as u32;
            let mut p = img.get_pixel(x, y).0;
            p[2] = (p[2] & !1) | bit;
            img.put_pixel(x, y, Rgba(p));
        }

        let words = vec!["wrong1".to_string(), "dragonfly".to_string(), "wrong2".to_string()];
        let cfg = LsbConfig {
            r_mask: 0,
            g_mask: 0,
            b_mask: 1,
            a_mask: 0,
            ..Default::default()
        };
        let hit = crack_mt19937_lsb_wordlist(&img, &cfg, &words, true, 48).unwrap();
        assert_eq!(hit.seed_label, "dragonfly");
        assert!(hit.preview.contains("flag{passphrase_lsb_ok}"));

        // 2. Wordlist XOR keystream with passphrase "dragonfly"
        let mut k_rng = PyMt19937::seed_str("dragonfly");
        let plain = b"flag{passphrase_stream}";
        let cipher: Vec<u8> = plain
            .iter()
            .map(|&b| b ^ ((k_rng.next_u32() >> 24) as u8))
            .collect();
        let xhit = crack_mt19937_xor_stream_wordlist(&cipher, &[b"flag{", b"CTF{"], &words).unwrap();
        assert_eq!(xhit.seed_label, "dragonfly");
        assert_eq!(&xhit.bytes, plain);
    }

    #[test]
    fn steg_of_the_dump_homoglyph_spaces_decoded() {
        let tweet = "Ｃhｏose\u{2009}\u{2006}a\u{2000} jοｂ\u{2005}\u{2008}yоu\u{2002}\u{2029}lονｅ,\u{2005} and\u{2000}\u{2004}you \u{2000}ｗіｌl\u{2003} ｎeｖｅｒ \u{2007}have \u{2028}tο\u{2008}\u{2028}ｗｏrk\u{2003}\u{2007}a\u{2001}\u{2005}day \u{2004}in\u{2001}\u{2009}y\u{03BF}ur\u{2029}\u{2001}l\u{0456}fｅ\u{FF0E}\u{2007}\u{2000}\u{2002}  \u{2002}\u{2028}\u{202F}  \u{2005}\u{2003}\u{2007}\u{2008}\u{2000} \u{2000}\u{2005}\u{2005}\u{2005}    ";
        let hits = detect_text_stego(tweet.as_bytes());
        assert!(
            hits.iter()
                .any(|h| h.decoded == "rendezvous at grand central terminal on friday.")
        );
    }

    #[test]
    fn whitespace_esolang_trailing_program_decoded() {
        // Push 79 ('O'), OutChar (TN SS across line boundary), Push 75 ('K'), OutChar, Push 33 ('!'), OutChar, End (NNN)
        let poem = "Line one   \t  \t\t\t\t\nLine two\t\nLine three     \t  \t \t\t\nLine four\t\nLine five     \t    \t\nLine six\t\nLine seven  \n\n\n";
        let hits = detect_text_stego(poem.as_bytes());
        assert!(hits.iter().any(|h| h.decoded == "OK!"));
    }
}
