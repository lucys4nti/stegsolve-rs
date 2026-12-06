use crate::audio::{WavLoaded, build_transformed_wav, split_interleaved_public};
use crate::crypto_carve::xor_with_key;
use crate::ctf_image::{PyMt19937, generate_traversal_coords};
use crate::engine::LsbConfig;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use image::{Rgba, RgbaImage};
use std::io::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageEncodeMethod {
    LsbTraversal,
    LsbPrngSeed,
    PngTextChunk,
    PngZtxtChunk,
    TrailingEof,
}

impl ImageEncodeMethod {
    pub const ALL: [Self; 5] = [
        Self::LsbTraversal,
        Self::LsbPrngSeed,
        Self::PngTextChunk,
        Self::PngZtxtChunk,
        Self::TrailingEof,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::LsbTraversal => "Pixel LSB (Row / Snake / Spiral / Hilbert)",
            Self::LsbPrngSeed => "Pixel LSB + Python MT19937 Shuffle",
            Self::PngTextChunk => "PNG Metadata Chunk (tEXt)",
            Self::PngZtxtChunk => "PNG Compressed Metadata (zTXt)",
            Self::TrailingEof => "Trailing Bytes After EOF (IEND/EOI)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEncodeMethod {
    ZeroWidth,
    SnowWhitespace,
    StegOfTheDump,
}

impl TextEncodeMethod {
    pub const ALL: [Self; 3] = [
        Self::ZeroWidth,
        Self::SnowWhitespace,
        Self::StegOfTheDump,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::ZeroWidth => "Unicode Zero-Width (U+200B / U+200C)",
            Self::SnowWhitespace => "Trailing Whitespace (SNOW space/tab)",
            Self::StegOfTheDump => "Unicode Homoglyphs (Steg-of-the-Dump)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioEncodeMethod {
    SpectrogramText,
    MorseTone,
    DtmfTones,
    WavPcmLsb,
}

impl AudioEncodeMethod {
    pub const ALL: [Self; 4] = [
        Self::SpectrogramText,
        Self::MorseTone,
        Self::DtmfTones,
        Self::WavPcmLsb,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::SpectrogramText => "Spectrogram Visual Text Painting",
            Self::MorseTone => "Morse Code Sine Audio",
            Self::DtmfTones => "DTMF Telephone Tones (0-9, A-D, *, #)",
            Self::WavPcmLsb => "WAV 16-bit PCM LSB Embedding",
        }
    }
}

/// Generate a smooth procedural gradient + geometric cover image when no cover is loaded.
pub fn generate_cover_image(width: u32, height: u32) -> RgbaImage {
    let w = width.max(32);
    let h = height.max(32);
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let wave = ((fx * 10.0).sin() * (fy * 10.0).cos() * 20.0) as i32;
            let r = ((40.0 + 140.0 * fx) as i32 + wave).clamp(0, 255) as u8;
            let g = ((50.0 + 130.0 * fy) as i32 - wave).clamp(0, 255) as u8;
            let b = ((95.0 + 110.0 * (1.0 - fx * 0.5)) as i32 + wave / 2).clamp(0, 255) as u8;
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    img
}

/// Write payload bits into pixel channels in the exact mirror order of `extract_lsb_bytes`
/// and `extract_lsb_with_rng`.
pub fn embed_image_lsb(
    cover: &RgbaImage,
    payload: &[u8],
    cfg: &LsbConfig,
    prng_seed: Option<&str>,
    xor_key: Option<u8>,
    append_null: bool,
) -> Result<RgbaImage, String> {
    let (w, h) = cover.dimensions();
    let total_px = (w as usize).saturating_mul(h as usize);
    let masks = [cfg.r_mask, cfg.g_mask, cfg.b_mask, cfg.a_mask];
    let bits_per_pixel: usize = masks.iter().map(|m| m.count_ones() as usize).sum();
    if bits_per_pixel == 0 {
        return Err("Select at least one RGB/Alpha bit plane in Extractor config".to_string());
    }

    let mut data = payload.to_vec();
    if append_null && !data.ends_with(&[0]) {
        data.push(0);
    }
    if let Some(k) = xor_key.filter(|&k| k != 0) {
        data = xor_with_key(&data, &[k]);
    }

    let need_bits = data.len() * 8;
    let max_bits = total_px.saturating_mul(bits_per_pixel);
    if need_bits > max_bits {
        return Err(format!(
            "Payload too large: needs {need_bits} bits ({} B), cover holds {max_bits} bits ({} B)",
            data.len(),
            max_bits / 8
        ));
    }

    let mut bit_slots: Vec<u8> = Vec::with_capacity(need_bits);
    for &byte in &data {
        for i in 0..8 {
            let bit = if cfg.msb_first_bytes {
                (byte >> (7 - i)) & 1
            } else {
                (byte >> i) & 1
            };
            bit_slots.push(bit);
        }
    }

    let mut out = cover.clone();
    let raw = out.as_mut();
    let mut bit_cursor = 0usize;

    let mut write_pixel = |px_idx: usize| -> bool {
        let base = px_idx * 4;
        for &ch in &cfg.channel_order {
            let mask = masks[ch];
            if mask == 0 {
                continue;
            }
            for b in 0..8 {
                let bit_pos = if cfg.msb_first_bits { 7 - b } else { b };
                if ((mask >> bit_pos) & 1) == 1 {
                    if bit_cursor >= bit_slots.len() {
                        return false;
                    }
                    let bit = bit_slots[bit_cursor];
                    bit_cursor += 1;
                    raw[base + ch] = (raw[base + ch] & !(1u8 << bit_pos)) | (bit << bit_pos);
                }
            }
        }
        bit_cursor < bit_slots.len()
    };

    if let Some(seed_str) = prng_seed.filter(|s| !s.trim().is_empty()) {
        let mut rng = match seed_str.trim().parse::<u64>() {
            Ok(n) => PyMt19937::seed_u64(n),
            Err(_) => PyMt19937::seed_str(seed_str.trim()),
        };
        let perm = rng.python_shuffle_indices(total_px);
        for px_idx in perm {
            if !write_pixel(px_idx) {
                break;
            }
        }
    } else {
        let coords = generate_traversal_coords(w, h, cfg.traversal, Some(total_px));
        for (x, y) in coords {
            let px_idx = (y as usize) * (w as usize) + (x as usize);
            if !write_pixel(px_idx) {
                break;
            }
        }
    }

    Ok(out)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn build_png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(12 + payload.len());
    chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    chunk.extend_from_slice(chunk_type);
    chunk.extend_from_slice(payload);
    let mut crc_input = Vec::with_capacity(4 + payload.len());
    crc_input.extend_from_slice(chunk_type);
    crc_input.extend_from_slice(payload);
    chunk.extend_from_slice(&crc32_ieee(&crc_input).to_be_bytes());
    chunk
}

/// Encode an `RgbaImage` as PNG bytes if `source_png` isn't already a PNG, and inject `tEXt` or `zTXt`.
pub fn embed_png_metadata_chunk(
    cover_img: &RgbaImage,
    existing_png_bytes: Option<&[u8]>,
    keyword: &str,
    text: &str,
    compressed_ztxt: bool,
) -> Result<Vec<u8>, String> {
    let base_png = if let Some(raw) = existing_png_bytes.filter(|b| b.starts_with(b"\x89PNG\r\n\x1a\n")) {
        raw.to_vec()
    } else {
        let mut cursor = std::io::Cursor::new(Vec::new());
        cover_img
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| format!("PNG encoding failed: {e}"))?;
        cursor.into_inner()
    };

    let iend_pos = base_png
        .windows(8)
        .position(|w| w == [0, 0, 0, 0, b'I', b'E', b'N', b'D'])
        .ok_or_else(|| "Valid PNG IEND marker not found".to_string())?;

    let kw = if keyword.trim().is_empty() {
        "Secret"
    } else {
        keyword.trim()
    };
    let mut chunk_data = Vec::new();
    chunk_data.extend_from_slice(kw.as_bytes());
    chunk_data.push(0);

    let chunk = if compressed_ztxt {
        chunk_data.push(0); // compression method = zlib deflate
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(text.as_bytes())
            .map_err(|e| format!("zlib error: {e}"))?;
        let comp = enc.finish().map_err(|e| format!("zlib finish error: {e}"))?;
        chunk_data.extend_from_slice(&comp);
        build_png_chunk(b"zTXt", &chunk_data)
    } else {
        chunk_data.extend_from_slice(text.as_bytes());
        build_png_chunk(b"tEXt", &chunk_data)
    };

    let mut out = Vec::with_capacity(base_png.len() + chunk.len());
    out.extend_from_slice(&base_png[..iend_pos]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&base_png[iend_pos..]);
    Ok(out)
}

/// Append hidden bytes directly after image EOF (valid IEND/EOI/GIF trailer).
pub fn embed_trailing_payload(
    cover_img: &RgbaImage,
    existing_raw: Option<&[u8]>,
    payload: &[u8],
) -> Result<Vec<u8>, String> {
    let mut out = if let Some(raw) = existing_raw.filter(|b| !b.is_empty()) {
        raw.to_vec()
    } else {
        let mut cursor = std::io::Cursor::new(Vec::new());
        cover_img
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| format!("PNG encoding failed: {e}"))?;
        cursor.into_inner()
    };
    out.extend_from_slice(payload);
    Ok(out)
}

/// Hide secret text invisibly using Unicode Zero-Width characters (`\u{200B}` = 0, `\u{200C}` = 1).
pub fn encode_text_zero_width(cover_text: &str, secret: &str) -> String {
    let mut zw = String::with_capacity(secret.len() * 8);
    for &b in secret.as_bytes() {
        for bit_idx in (0..8).rev() {
            zw.push(if ((b >> bit_idx) & 1) == 1 {
                '\u{200C}'
            } else {
                '\u{200B}'
            });
        }
    }
    let cover = if cover_text.is_empty() {
        "Normal readable cover message."
    } else {
        cover_text
    };
    if let Some(sp) = cover.find(' ') {
        let mut out = String::with_capacity(cover.len() + zw.len());
        out.push_str(&cover[..=sp]);
        out.push_str(&zw);
        out.push_str(&cover[sp + 1..]);
        out
    } else {
        format!("{cover}{zw}")
    }
}

/// Hide secret bytes in SNOW-compatible trailing whitespace (`' '` = 0, `'\t'` = 1, 8-bit MSB).
pub fn encode_text_snow(cover_text: &str, secret: &str) -> String {
    let bytes = secret.as_bytes();
    let base_lines: Vec<&str> = if cover_text.is_empty() {
        vec!["First ordinary line of text.", "Second normal line here."]
    } else {
        cover_text.lines().collect()
    };
    let mut out_lines: Vec<String> = Vec::new();
    let mut byte_idx = 0usize;
    let mut line_idx = 0usize;

    while byte_idx < bytes.len() || line_idx < base_lines.len() {
        let line_base = base_lines
            .get(line_idx)
            .copied()
            .unwrap_or("")
            .trim_end_matches([' ', '\t']);
        let mut line = line_base.to_string();
        if byte_idx < bytes.len() {
            let b = bytes[byte_idx];
            for shift in (0..8).rev() {
                line.push(if ((b >> shift) & 1) == 1 { '\t' } else { ' ' });
            }
            byte_idx += 1;
        }
        out_lines.push(line);
        line_idx += 1;
    }
    out_lines.join("\n")
}

/// Encode `secret` using `holloway/steg-of-the-dump` (Unicode homoglyphs + exotic spaces)
/// so `detect_text_stego` decodes it automatically.
pub fn encode_text_steg_of_the_dump(secret: &str, custom_cover: Option<&str>) -> Result<String, String> {
    const SECRET_ALPHABET: &[u8] = b" abcdefghijklmnopqrstuvwxyz123456789'0.:/\\%-_?&;";
    const SPACE_HOMOGLYPHS: [char; 15] = [
        '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}',
        '\u{2007}', '\u{2008}', '\u{2009}', '\u{200A}', '\u{2028}', '\u{2029}', '\u{202F}',
        '\u{205F}',
    ];
    const MULTI: &[(char, [char; 3])] = &[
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

    let mut bits: Vec<u8> = Vec::new();
    for ch in secret.to_ascii_lowercase().bytes() {
        let Some(idx) = SECRET_ALPHABET.iter().position(|&c| c == ch) else {
            return Err(format!(
                "Unsupported char '{}' for Steg-of-the-Dump (allowed: a-z 0-9 '.:/\\%-_?&; space)",
                ch as char
            ));
        };
        for shift in (0..6).rev() {
            bits.push(((idx as u8) >> shift) & 1);
        }
    }
    if bits.is_empty() {
        return Err("Secret message cannot be empty".to_string());
    }

    let default_cover = "A quick brown fox visits modern European cities via train while checking cool weather updates and morning coffee notes across local avenues. ".repeat(6);
    let source = custom_cover
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&default_cover);

    let mut out = String::new();
    let mut cursor = 0usize;
    let take_bits = |bits: &[u8], cursor: &mut usize, n: usize| -> u8 {
        let mut val = 0u8;
        for _ in 0..n {
            let b = bits.get(*cursor).copied().unwrap_or(0);
            val = (val << 1) | b;
            *cursor += 1;
        }
        val
    };

    let mut used_homoglyph = false;
    for ch in source.chars() {
        if cursor >= bits.len() && used_homoglyph {
            break;
        }
        if ch == ' ' {
            let val = take_bits(&bits, &mut cursor, 4);
            if val == 0 {
                out.push(' ');
            } else {
                out.push(SPACE_HOMOGLYPHS[(val - 1) as usize]);
                used_homoglyph = true;
            }
            continue;
        }
        if let Some((_, alts)) = MULTI.iter().find(|&&(base, _)| base == ch) {
            let val = take_bits(&bits, &mut cursor, 2);
            if val == 0 {
                out.push(ch);
            } else {
                out.push(alts[(val - 1) as usize]);
                used_homoglyph = true;
            }
            continue;
        }
        let code = ch as u32;
        if (0x21..=0x7E).contains(&code) && code != 0x23 {
            let bit = take_bits(&bits, &mut cursor, 1);
            if bit == 1 {
                let fw = char::from_u32(code - 0x21 + 0xFF01).unwrap_or(ch);
                out.push(fw);
                used_homoglyph = true;
            } else {
                out.push(ch);
            }
            continue;
        }
        out.push(ch);
    }

    if cursor < bits.len() {
        return Err(format!(
            "Cover text too short: encoded {cursor}/{} bits (provide a longer cover text or leave default)",
            bits.len()
        ));
    }
    Ok(out)
}

fn audio_from_mono(mono: Vec<f32>, sample_rate: u32, label: &str) -> WavLoaded {
    let n = mono.len();
    WavLoaded {
        sample_rate,
        channels: 1,
        bits_per_sample: 16,
        container_format: label.to_string(),
        raw_findings: Vec::new(),
        raw_bytes: Vec::new(),
        left: mono.clone(),
        right: mono.clone(),
        diff_lr: vec![0.0; n],
        mono,
        raw_int_samples: Vec::new(),
    }
}

fn char_to_morse(c: char) -> Option<&'static str> {
    match c.to_ascii_uppercase() {
        'A' => Some(".-"),
        'B' => Some("-..."),
        'C' => Some("-.-."),
        'D' => Some("-.."),
        'E' => Some("."),
        'F' => Some("..-."),
        'G' => Some("--."),
        'H' => Some("...."),
        'I' => Some(".."),
        'J' => Some(".---"),
        'K' => Some("-.-"),
        'L' => Some(".-.."),
        'M' => Some("--"),
        'N' => Some("-."),
        'O' => Some("---"),
        'P' => Some(".--."),
        'Q' => Some("--.-"),
        'R' => Some(".-."),
        'S' => Some("..."),
        'T' => Some("-"),
        'U' => Some("..-"),
        'V' => Some("...-"),
        'W' => Some(".--"),
        'X' => Some("-..-"),
        'Y' => Some("-.--"),
        'Z' => Some("--.."),
        '0' => Some("-----"),
        '1' => Some(".----"),
        '2' => Some("..---"),
        '3' => Some("...--"),
        '4' => Some("....-"),
        '5' => Some("....."),
        '6' => Some("-...."),
        '7' => Some("--..."),
        '8' => Some("---.."),
        '9' => Some("----."),
        ',' => Some("--..--"),
        '.' => Some(".-.-.-"),
        '?' => Some("..--.."),
        '/' => Some("-..-."),
        '-' => Some("-....-"),
        '_' => Some("..--.-"),
        _ => None,
    }
}

/// Generate a crisp sine-wave Morse code `WavLoaded` buffer (decodable by `decode_wav_morse`).
pub fn generate_morse_audio(text: &str, tone_hz: f32, dot_ms: u32, sample_rate: u32) -> WavLoaded {
    let sr = sample_rate.max(8000);
    let dot_samples = ((sr as usize) * (dot_ms.max(20) as usize)) / 1000;
    let mut mono = vec![0.0_f32; dot_samples * 2];

    let push_tone = |buf: &mut Vec<f32>, on: bool, units: usize| {
        let total = dot_samples * units;
        for i in 0..total {
            if on {
                let t = i as f32 / sr as f32;
                let ramp = (i.min(40) as f32 / 40.0).min((total - 1 - i).min(40) as f32 / 40.0);
                buf.push(0.65 * ramp * (2.0 * std::f32::consts::PI * tone_hz * t).sin());
            } else {
                buf.push(0.0);
            }
        }
    };

    for word in text.split_whitespace() {
        if mono.len() > dot_samples * 2 {
            push_tone(&mut mono, false, 7);
        }
        let chars: Vec<char> = word.chars().filter(|c| char_to_morse(*c).is_some()).collect();
        for (ci, &ch) in chars.iter().enumerate() {
            if ci > 0 {
                push_tone(&mut mono, false, 3);
            }
            if let Some(code) = char_to_morse(ch) {
                for (si, sym) in code.bytes().enumerate() {
                    if si > 0 {
                        push_tone(&mut mono, false, 1);
                    }
                    push_tone(&mut mono, true, if sym == b'-' { 3 } else { 1 });
                }
            }
        }
    }
    mono.extend(std::iter::repeat_n(0.0_f32, dot_samples * 2));
    audio_from_mono(mono, sr, "Generated Morse Audio (RIFF/WAVE 16-bit)")
}

/// Generate DTMF keypad dual-tone audio (decodable by `decode_wav_dtmf`).
pub fn generate_dtmf_audio(digits: &str, tone_ms: u32, gap_ms: u32, sample_rate: u32) -> WavLoaded {
    const LOW: [f32; 4] = [697.0, 770.0, 852.0, 941.0];
    const HIGH: [f32; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
    const KEYS: [[char; 4]; 4] = [
        ['1', '2', '3', 'A'],
        ['4', '5', '6', 'B'],
        ['7', '8', '9', 'C'],
        ['*', '0', '#', 'D'],
    ];

    let sr = sample_rate.max(8000);
    let tone_n = ((sr as usize) * (tone_ms.max(40) as usize)) / 1000;
    let gap_n = ((sr as usize) * (gap_ms.max(20) as usize)) / 1000;
    let mut mono = vec![0.0_f32; gap_n];

    for ch in digits.to_ascii_uppercase().chars() {
        let mut freqs = None;
        for (r, row) in KEYS.iter().enumerate() {
            if let Some(c) = row.iter().position(|&k| k == ch) {
                freqs = Some((LOW[r], HIGH[c]));
                break;
            }
        }
        if let Some((fl, fh)) = freqs {
            for i in 0..tone_n {
                let t = i as f32 / sr as f32;
                let v = 0.4 * (2.0 * std::f32::consts::PI * fl * t).sin()
                    + 0.4 * (2.0 * std::f32::consts::PI * fh * t).sin();
                mono.push(v);
            }
            mono.extend(std::iter::repeat_n(0.0_f32, gap_n));
        }
    }
    audio_from_mono(mono, sr, "Generated DTMF Audio (RIFF/WAVE 16-bit)")
}

fn glyph_5x7(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        'A' => [0x7E, 0x09, 0x09, 0x09, 0x7E],
        'B' => [0x7F, 0x49, 0x49, 0x49, 0x36],
        'C' => [0x3E, 0x41, 0x41, 0x41, 0x22],
        'D' => [0x7F, 0x41, 0x41, 0x22, 0x1C],
        'E' => [0x7F, 0x49, 0x49, 0x49, 0x41],
        'F' => [0x7F, 0x09, 0x09, 0x09, 0x01],
        'G' => [0x3E, 0x41, 0x49, 0x49, 0x7A],
        'H' => [0x7F, 0x08, 0x08, 0x08, 0x7F],
        'I' => [0x00, 0x41, 0x7F, 0x41, 0x00],
        'J' => [0x20, 0x40, 0x41, 0x3F, 0x01],
        'K' => [0x7F, 0x08, 0x14, 0x22, 0x41],
        'L' => [0x7F, 0x40, 0x40, 0x40, 0x40],
        'M' => [0x7F, 0x02, 0x0C, 0x02, 0x7F],
        'N' => [0x7F, 0x04, 0x08, 0x10, 0x7F],
        'O' => [0x3E, 0x41, 0x41, 0x41, 0x3E],
        'P' => [0x7F, 0x09, 0x09, 0x09, 0x06],
        'Q' => [0x3E, 0x41, 0x51, 0x21, 0x5E],
        'R' => [0x7F, 0x09, 0x19, 0x29, 0x46],
        'S' => [0x46, 0x49, 0x49, 0x49, 0x31],
        'T' => [0x01, 0x01, 0x7F, 0x01, 0x01],
        'U' => [0x3F, 0x40, 0x40, 0x40, 0x3F],
        'V' => [0x1F, 0x20, 0x40, 0x20, 0x1F],
        'W' => [0x3F, 0x40, 0x38, 0x40, 0x3F],
        'X' => [0x63, 0x14, 0x08, 0x14, 0x63],
        'Y' => [0x07, 0x08, 0x70, 0x08, 0x07],
        'Z' => [0x61, 0x51, 0x49, 0x45, 0x43],
        '0' => [0x3E, 0x51, 0x49, 0x45, 0x3E],
        '1' => [0x00, 0x42, 0x7F, 0x40, 0x00],
        '2' => [0x42, 0x61, 0x51, 0x49, 0x46],
        '3' => [0x21, 0x41, 0x45, 0x4B, 0x31],
        '4' => [0x18, 0x14, 0x12, 0x7F, 0x10],
        '5' => [0x27, 0x45, 0x45, 0x45, 0x39],
        '6' => [0x3C, 0x4A, 0x49, 0x49, 0x30],
        '7' => [0x01, 0x71, 0x09, 0x05, 0x03],
        '8' => [0x36, 0x49, 0x49, 0x49, 0x36],
        '9' => [0x06, 0x49, 0x49, 0x29, 0x1E],
        '{' => [0x00, 0x08, 0x36, 0x41, 0x00],
        '}' => [0x00, 0x41, 0x36, 0x08, 0x00],
        '_' => [0x40, 0x40, 0x40, 0x40, 0x40],
        '-' => [0x08, 0x08, 0x08, 0x08, 0x08],
        '!' => [0x00, 0x00, 0x5F, 0x00, 0x00],
        '?' => [0x02, 0x01, 0x51, 0x09, 0x06],
        ':' => [0x00, 0x36, 0x36, 0x00, 0x00],
        '.' => [0x00, 0x60, 0x60, 0x00, 0x00],
        _ => [0x00; 5],
    }
}

/// Synthesize readable text across the frequency-time spectrogram (`3000..15000 Hz`).
pub fn generate_spectrogram_text_audio(
    text: &str,
    sample_rate: u32,
    reverse_audio: bool,
) -> WavLoaded {
    let sr = sample_rate.max(22050);
    let chars: Vec<char> = if text.is_empty() {
        "CTF{SPEC}".chars().collect()
    } else {
        text.chars().take(48).collect()
    };

    let mut cols: Vec<[bool; 7]> = vec![[false; 7]; 4];
    for ch in chars {
        let g = glyph_5x7(ch);
        for &col_mask in &g {
            let mut bits = [false; 7];
            for r in 0..7 {
                // Bit 0 is top of glyph -> highest frequency row 0
                bits[r] = ((col_mask >> r) & 1) == 1;
            }
            cols.push(bits);
        }
        cols.push([false; 7]);
        cols.push([false; 7]);
    }
    cols.extend(std::iter::repeat_n([false; 7], 4));

    let samples_per_col = ((sr as usize) * 35) / 1000;
    let total_samples = cols.len() * samples_per_col;
    let mut mono = vec![0.0_f32; total_samples];

    // 7 evenly spaced high-band frequencies so linear spectrogram displays crisp letters
    let min_hz = 4000.0_f32;
    let step_hz = 1300.0_f32;
    let row_freqs: [f32; 7] = std::array::from_fn(|r| min_hz + (6 - r) as f32 * step_hz);

    for (ci, col) in cols.iter().enumerate() {
        let start = ci * samples_per_col;
        let active_rows: Vec<f32> = col
            .iter()
            .enumerate()
            .filter_map(|(r, &on)| if on { Some(row_freqs[r]) } else { None })
            .collect();
        if active_rows.is_empty() {
            continue;
        }
        let scale = 0.7 / active_rows.len() as f32;
        for i in 0..samples_per_col {
            let t = (start + i) as f32 / sr as f32;
            let env = (i.min(30) as f32 / 30.0)
                .min((samples_per_col - 1 - i).min(30) as f32 / 30.0);
            let mut sum = 0.0_f32;
            for &f in &active_rows {
                sum += (2.0 * std::f32::consts::PI * f * t).sin();
            }
            mono[start + i] = sum * scale * env;
        }
    }

    let wav = audio_from_mono(mono, sr, "Generated Spectrogram Painting (RIFF/WAVE 16-bit)");
    if reverse_audio {
        build_transformed_wav(&wav, true, 1.0)
    } else {
        wav
    }
}

/// Embed payload bytes (optionally null-terminated) into 1..=4 LSBs of 16-bit integer PCM samples.
/// If `cover_opt` is `None` or has no `raw_int_samples`, generates a pleasant 440 Hz ambient tone carrier.
pub fn embed_wav_lsb(
    cover_opt: Option<&WavLoaded>,
    payload: &[u8],
    bits_per_sample: usize,
) -> Result<WavLoaded, String> {
    let bps = bits_per_sample.clamp(1, 4);
    let mut data = payload.to_vec();
    if !data.ends_with(&[0]) {
        data.push(0);
    }

    let (sr, channels, mut ints): (u32, u16, Vec<i32>) = if let Some(wav) = cover_opt {
        if !wav.raw_int_samples.is_empty() {
            (wav.sample_rate, wav.channels.max(1), wav.raw_int_samples.clone())
        } else {
            let ints: Vec<i32> = if wav.channels <= 1 {
                wav.mono
                    .iter()
                    .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i32)
                    .collect()
            } else {
                wav.left
                    .iter()
                    .zip(wav.right.iter())
                    .flat_map(|(&l, &r)| {
                        [
                            (l.clamp(-1.0, 1.0) * i16::MAX as f32) as i32,
                            (r.clamp(-1.0, 1.0) * i16::MAX as f32) as i32,
                        ]
                    })
                    .collect()
            };
            (wav.sample_rate, wav.channels.clamp(1, 2), ints)
        }
    } else {
        let sr = 44100u32;
        let needed_samples = (data.len() * 8).div_ceil(bps).max(44100 * 2);
        let ints: Vec<i32> = (0..needed_samples)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() * i16::MAX as f32) as i32
            })
            .collect();
        (sr, 1, ints)
    };

    let capacity_bits = ints.len().saturating_mul(bps);
    let need_bits = data.len() * 8;
    if need_bits > capacity_bits {
        return Err(format!(
            "WAV carrier too small: needs {need_bits} bits ({} B), carrier holds {capacity_bits} bits",
            data.len()
        ));
    }

    let mut bit_idx = 0usize;
    'outer: for sample in &mut ints {
        for b in 0..bps {
            let byte_pos = bit_idx / 8;
            if byte_pos >= data.len() {
                break 'outer;
            }
            let in_byte = 7 - (bit_idx % 8);
            let bit = ((data[byte_pos] >> in_byte) & 1) as i32;
            *sample = (*sample & !(1 << b)) | (bit << b);
            bit_idx += 1;
        }
    }

    let floats: Vec<f32> = ints.iter().map(|&s| s as f32 / 32768.0).collect();
    let (mono, left, right, diff_lr) = split_interleaved_public(&floats, channels as usize);
    Ok(WavLoaded {
        sample_rate: sr,
        channels,
        bits_per_sample: 16,
        container_format: "Generated WAV LSB (RIFF/WAVE 16-bit)".to_string(),
        raw_findings: Vec::new(),
        raw_bytes: Vec::new(),
        mono,
        left,
        right,
        diff_lr,
        raw_int_samples: ints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{decode_wav_dtmf, decode_wav_morse, extract_wav_lsb};
    use crate::engine::extract_lsb_bytes;
    use crate::png_forensics::analyze_png;
    use crate::ultimate_stego::{detect_text_stego, extract_lsb_with_rng};

    #[test]
    fn image_lsb_and_prng_roundtrip_match_extractors() {
        let cover = generate_cover_image(64, 64);
        let cfg = LsbConfig::default();
        let secret = b"flag{generated_lsb_123}";

        let stego = embed_image_lsb(&cover, secret, &cfg, None, None, true).unwrap();
        let got = extract_lsb_bytes(&stego, &cfg);
        assert!(got.starts_with(secret));

        let prng_stego =
            embed_image_lsb(&cover, secret, &cfg, Some("myseed"), Some(0x2A), true).unwrap();
        let mut rng = PyMt19937::seed_str("myseed");
        let raw_got = extract_lsb_with_rng(&prng_stego, &cfg, &mut rng, 64);
        let xored = xor_with_key(&raw_got, &[0x2A]);
        assert!(xored.starts_with(secret));
    }

    #[test]
    fn png_chunk_and_text_stego_roundtrip_detect_cleanly() {
        let cover = generate_cover_image(32, 32);
        let png = embed_png_metadata_chunk(&cover, None, "Flag", "flag{ztxt_chunk}", true).unwrap();
        let rep = analyze_png(&png).expect("valid PNG");
        assert!(rep.text_notes.iter().any(|c| c.contains("flag{ztxt_chunk}")));

        let zw = encode_text_zero_width("Hello world example", "flag{zw_enc}");
        let zw_hits = detect_text_stego(zw.as_bytes());
        assert!(zw_hits.iter().any(|h| h.decoded.contains("flag{zw_enc}")));

        let snow = encode_text_snow("Line one\nLine two", "flag{snow}");
        let snow_hits = detect_text_stego(snow.as_bytes());
        assert!(snow_hits.iter().any(|h| h.decoded.contains("flag{snow}")));

        let dump = encode_text_steg_of_the_dump("meet at noon.", None).unwrap();
        let dump_hits = detect_text_stego(dump.as_bytes());
        assert!(dump_hits.iter().any(|h| h.decoded.contains("meet at noon.")));
    }

    #[test]
    fn audio_generators_roundtrip_through_decoders() {
        let morse = generate_morse_audio("CTF", 800.0, 60, 8000);
        let (_, text) = decode_wav_morse(&morse.mono, morse.sample_rate);
        assert_eq!(text, "CTF");

        let dtmf = generate_dtmf_audio("1337#", 100, 80, 8000);
        assert_eq!(decode_wav_dtmf(&dtmf.mono, dtmf.sample_rate), "1337#");

        let wav_lsb = embed_wav_lsb(None, b"flag{wav_gen}", 1).unwrap();
        let got = extract_wav_lsb(&wav_lsb.raw_int_samples, 1, true, None, 32);
        assert!(got.starts_with(b"flag{wav_gen}"));
    }
}
