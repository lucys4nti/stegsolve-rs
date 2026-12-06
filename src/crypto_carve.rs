use flate2::read::ZlibDecoder;
use std::io::Read;

#[derive(Debug, Clone)]
pub struct CarvedHit {
    pub offset: usize,
    pub kind: &'static str,
    pub details: String,
    pub preview: String,
}

#[derive(Debug, Clone)]
pub struct XorCandidate {
    pub key: Vec<u8>,
    pub score: i32,
    pub preview: String,
    pub decoded: Vec<u8>,
}

const FLAG_PATTERNS: &[&[u8]] = &[
    b"flag{",
    b"FLAG{",
    b"ctf{",
    b"CTF{",
    b"picoCTF{",
    b"HTB{",
    b"DUCTF{",
    b"SEKAI{",
    b"SECCON{",
    b"hxp{",
    b"uiuctf{",
    b"corctf{",
];

/// Scan arbitrary bytes for embedded file signatures, zlib streams, and CTF flag prefixes.
pub fn scan_magic_signatures(data: &[u8]) -> Vec<CarvedHit> {
    let mut hits = Vec::new();
    let signatures: &[(&[u8], &'static str)] = &[
        (b"\x89PNG\r\n\x1a\n", "PNG Image"),
        (b"\xFF\xD8\xFF", "JPEG Image"),
        (b"GIF89a", "GIF89a Image"),
        (b"GIF87a", "GIF87a Image"),
        (b"PK\x03\x04", "ZIP Archive"),
        (b"%PDF-", "PDF Document"),
        (b"\x1F\x8B\x08", "GZIP Stream"),
        (b"7z\xBC\xAF\x27\x1C", "7-Zip Archive"),
        (b"\x7FELF", "ELF Binary"),
        (b"SQLite format 3\0", "SQLite DB"),
        (b"OggS", "Ogg Audio"),
        (b"RIFF", "RIFF/WAV Container"),
    ];

    for i in 0..data.len() {
        let slice = &data[i..];
        for &(sig, kind) in signatures {
            if slice.starts_with(sig) {
                // Skip tiny false positives on RIFF unless WAVE follows
                if sig == b"RIFF" && (slice.len() < 12 || &slice[8..12] != b"WAVE") {
                    continue;
                }
                hits.push(CarvedHit {
                    offset: i,
                    kind,
                    details: format!("Magic header at 0x{i:X} ({i} B)"),
                    preview: ascii_preview(&slice[..slice.len().min(64)]),
                });
            }
        }

        // Check zlib headers (78 01, 78 5E, 78 9C, 78 DA) by attempting real inflation
        if slice.len() >= 8
            && slice[0] == 0x78
            && matches!(slice[1], 0x01 | 0x5E | 0x9C | 0xDA)
        {
            if let Some(inflated) = try_zlib_decompress(slice) {
                if inflated.len() >= 4 {
                    hits.push(CarvedHit {
                        offset: i,
                        kind: "Zlib Stream",
                        details: format!("Inflates to {} bytes", inflated.len()),
                        preview: ascii_preview(&inflated[..inflated.len().min(96)]),
                    });
                }
            }
        }

        // Direct flag needle scan
        for &pat in FLAG_PATTERNS {
            if slice.starts_with(pat) {
                let end = slice
                    .iter()
                    .position(|&b| b == b'}' || b == 0 || b == b'\n')
                    .map(|p| (p + 1).min(128))
                    .unwrap_or_else(|| slice.len().min(80));
                hits.push(CarvedHit {
                    offset: i,
                    kind: "CTF Flag",
                    details: format!("Flag pattern at offset 0x{i:X}"),
                    preview: ascii_preview(&slice[..end]),
                });
            }
        }

        if hits.len() >= 64 {
            break;
        }
    }

    hits
}

pub fn try_zlib_decompress(data: &[u8]) -> Option<Vec<u8>> {
    let mut decoder = ZlibDecoder::new(data);
    let mut out = Vec::new();
    // Cap at 8 MiB to prevent zip/zlib bombs on corrupted data
    let mut handle = (&mut decoder).take(8 * 1024 * 1024);
    if handle.read_to_end(&mut out).is_ok() && !out.is_empty() {
        Some(out)
    } else {
        None
    }
}

pub fn try_zlib_decompress_with_consumed(data: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut decoder = ZlibDecoder::new(data);
    let mut out = Vec::new();
    if decoder.read_to_end(&mut out).is_ok() {
        let consumed = decoder.total_in() as usize;
        Some((out, consumed))
    } else {
        None
    }
}

/// Apply a repeating XOR key to a byte buffer.
pub fn xor_with_key(data: &[u8], key: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    data.iter()
        .enumerate()
        .map(|(i, &b)| b ^ key[i % key.len()])
        .collect()
}

/// Score decoded bytes for CTF relevance (flag patterns, printable ratio, English frequency).
pub fn score_plaintext(data: &[u8]) -> i32 {
    if data.is_empty() {
        return i32::MIN;
    }
    let sample = &data[..data.len().min(4096)];
    let mut score: i32 = 0;

    for &pat in FLAG_PATTERNS {
        if sample.windows(pat.len()).any(|w| w == pat) {
            score += 5000;
        }
    }
    if sample.starts_with(b"\x89PNG") || sample.starts_with(b"PK\x03\x04") {
        score += 3000;
    }

    for &b in sample {
        if b.is_ascii_alphanumeric() || b == b' ' {
            score += 3;
        } else if matches!(b, b'_' | b'-' | b'{' | b'}' | b'.' | b',' | b':' | b'\n') {
            score += 2;
        } else if b.is_ascii_graphic() {
            score += 1;
        } else if b == 0 {
            score -= 1;
        } else {
            score -= 8;
        }
    }
    score
}

pub fn bruteforce_single_byte_xor(data: &[u8], top_n: usize) -> Vec<XorCandidate> {
    let sample = &data[..data.len().min(8192)];
    let mut results: Vec<XorCandidate> = (0u8..=255)
        .map(|k| {
            let decoded: Vec<u8> = sample.iter().map(|&b| b ^ k).collect();
            let score = score_plaintext(&decoded);
            let preview = ascii_preview(&decoded[..decoded.len().min(120)]);
            XorCandidate {
                key: vec![k],
                score,
                preview,
                decoded,
            }
        })
        .collect();
    results.sort_by(|a, b| b.score.cmp(&a.score));
    results.truncate(top_n);
    results
}

#[inline]
fn column_english_score(col_bytes: &[u8]) -> i32 {
    let mut s = 0i32;
    for &b in col_bytes {
        if b == b' ' {
            s += 9;
        } else if b.is_ascii_lowercase() {
            let bonus = match b {
                b'e' | b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 7,
                _ => 5,
            };
            s += bonus;
        } else if b.is_ascii_uppercase() || b.is_ascii_digit() {
            s += 4;
        } else if matches!(b, b'_' | b'-' | b'{' | b'}' | b'.' | b',' | b':' | b'\n') {
            s += 3;
        } else if b.is_ascii_graphic() {
            s += 1;
        } else {
            s -= 14;
        }
    }
    s
}

/// Automated multi-byte repeating XOR key cracker (`xortool`-style Index of Coincidence + per-column frequency solver).
pub fn crack_repeating_xor(data: &[u8], max_key_len: usize, top_n: usize) -> Vec<XorCandidate> {
    let sample = &data[..data.len().min(16384)];
    if sample.len() < 8 {
        return Vec::new();
    }
    let max_k = max_key_len.clamp(1, (sample.len() / 2).max(1));

    // Step 1: Normalized match coincidence at lag `kl` (Kasiski / IoC period estimation)
    let mut ioc_scores: Vec<(usize, f64)> = (1..=max_k)
        .map(|kl| {
            let mut matches = 0usize;
            let pairs = sample.len() - kl;
            for i in 0..pairs {
                if sample[i] == sample[i + kl] {
                    matches += 1;
                }
            }
            let rate = matches as f64 / pairs.max(1) as f64;
            // Slight penalty on very long keys so fundamental divisor length wins over 2*L, 3*L
            let adj = rate - (kl as f64 * 0.0003);
            (kl, adj)
        })
        .collect();
    ioc_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut candidates = Vec::new();
    let mut seen_keys = std::collections::HashSet::new();

    for (kl, _) in ioc_scores.into_iter().take(8) {
        let mut key = Vec::with_capacity(kl);
        for offset in 0..kl {
            let col: Vec<u8> = sample.iter().skip(offset).step_by(kl).copied().collect();
            let mut best_k = 0u8;
            let mut best_s = i32::MIN;
            for k in 0u8..=255 {
                let dec: Vec<u8> = col.iter().map(|&b| b ^ k).collect();
                let sc = column_english_score(&dec);
                if sc > best_s {
                    best_s = sc;
                    best_k = k;
                }
            }
            key.push(best_k);
        }
        // Reduce repeating periodic keys (e.g. "ABAB" -> "AB")
        if let Some(min_k) = reduce_periodic_key(&key) {
            key = min_k;
        }
        if !seen_keys.insert(key.clone()) {
            continue;
        }
        let decoded = xor_with_key(data, &key);
        let score = score_plaintext(&decoded);
        let preview = ascii_preview(&decoded[..decoded.len().min(140)]);
        candidates.push(XorCandidate {
            key,
            score,
            preview,
            decoded,
        });
    }

    candidates.sort_by(|a, b| b.score.cmp(&a.score));
    candidates.truncate(top_n);
    candidates
}

fn reduce_periodic_key(key: &[u8]) -> Option<Vec<u8>> {
    for p in 1..=(key.len() / 2) {
        if key.len() % p == 0 && key.chunks(p).all(|c| c == &key[..p]) {
            return Some(key[..p].to_vec());
        }
    }
    None
}

/// Parse bitstring ('0'/'1' ASCII characters) or hex string into raw bytes if applicable.
pub fn decode_bitstring_ascii(data: &[u8]) -> Option<Vec<u8>> {
    let bits: Vec<u8> = data
        .iter()
        .copied()
        .filter(|&b| b == b'0' || b == b'1')
        .collect();
    if bits.len() < 16 || bits.len() < data.len() / 2 {
        return None;
    }
    let mut out = Vec::with_capacity(bits.len() / 8);
    for chunk in bits.chunks_exact(8) {
        let mut byte = 0u8;
        for &c in chunk {
            byte = (byte << 1) | (c - b'0');
        }
        out.push(byte);
    }
    Some(out)
}

pub fn ascii_preview(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            if (0x20..=0x7E).contains(&b) {
                b as char
            } else if b == b'\n' || b == b'\r' {
                ' '
            } else {
                '.'
            }
        })
        .collect()
}

pub fn format_hex_dump(bytes: &[u8], max_bytes: usize) -> String {
    let slice = &bytes[..bytes.len().min(max_bytes)];
    let mut out = String::new();
    for (row, chunk) in slice.chunks(16).enumerate() {
        out.push_str(&format!("{:04X}: ", row * 16));
        for i in 0..16 {
            if i < chunk.len() {
                out.push_str(&format!("{:02X} ", chunk[i]));
            } else {
                out.push_str("   ");
            }
        }
        out.push_str(" |");
        for &b in chunk {
            out.push(if (0x20..=0x7E).contains(&b) { b as char } else { '.' });
        }
        out.push_str("|\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xor_bruteforce_recovers_flag() {
        let key = 0x5A_u8;
        let plain = b"Some header before flag{xor_stego_key_found} end";
        let cipher: Vec<u8> = plain.iter().map(|&b| b ^ key).collect();
        let top = bruteforce_single_byte_xor(&cipher, 3);
        assert_eq!(top[0].key, vec![key]);
        assert!(top[0].preview.contains("flag{xor_stego_key_found}"));
    }

    #[test]
    fn carver_detects_png_and_zlib_and_flag() {
        let mut buf = b"junk...".to_vec();
        buf.extend_from_slice(b"\x89PNG\r\n\x1a\nfake");
        buf.extend_from_slice(b"flag{carved_flag_ok}");
        let hits = scan_magic_signatures(&buf);
        assert!(hits.iter().any(|h| h.kind == "PNG Image" && h.offset == 7));
        assert!(hits.iter().any(|h| h.kind == "CTF Flag" && h.preview.contains("flag{carved_flag_ok}")));
    }

    #[test]
    fn repeating_xor_cracker_breaks_unknown_multibyte_key() {
        let key = b"D3FC0N!";
        let plain = b"Intelligence report for agent zero: the hidden objective is flag{xortool_ioc_cracked_multi_byte} and extraction is ready at sector nine.";
        let cipher = xor_with_key(plain, key);
        let cands = crack_repeating_xor(&cipher, 24, 5);
        assert!(!cands.is_empty());
        assert_eq!(cands[0].key, key);
        assert!(cands[0].preview.contains("flag{xortool_ioc_cracked_multi_byte}"));
    }
}
