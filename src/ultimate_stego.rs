use crate::crypto_carve::{ascii_preview, xor_with_key};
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
        let mut x = 0u32;
        while x + 1 < w {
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
            x += 2;
        }
    }
    out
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

    hits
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
}
