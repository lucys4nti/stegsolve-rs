use crate::crypto_carve::{ascii_preview, try_zlib_decompress, try_zlib_decompress_with_consumed};
use crate::exif_parser::{ExifSummary, extract_xmp_notes, format_exif_highlights, parse_exif_bytes};
use flate2::read::ZlibDecoder;
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use std::io::Read;

/// Standard IEEE 802.3 CRC32 (matches PNG chunk CRC).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[inline]
fn crc32_update_u32_be(mut crc: u32, val: u32) -> u32 {
    for b in val.to_be_bytes() {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

#[derive(Debug, Clone)]
pub struct PngChunkInfo {
    pub index: usize,
    pub offset: usize,
    pub kind: String,
    pub length: usize,
    pub crc_valid: bool,
    pub decoded_note: Option<String>,
    pub raw_data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct PngIhdr {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: u8,
    pub interlace: u8,
    pub stored_crc: u32,
    pub computed_crc: u32,
}

#[derive(Debug, Clone)]
pub struct PngForensicsReport {
    pub ihdr: Option<PngIhdr>,
    pub chunks: Vec<PngChunkInfo>,
    pub plte_entries: Vec<[u8; 3]>,
    pub plte_lsb_preview: String,
    pub idat_total_bytes: usize,
    pub idat_slack_bytes: Vec<u8>,
    pub idat_decompressed_bytes: usize,
    pub idat_zlib_failed: bool,
    pub scanline_filter_bytes: Vec<u8>,
    pub filter_bitstream_ascii: Option<String>,
    pub filter_raw_ascii: Option<String>,
    pub apng_frames_count: usize,
    pub apng_delay_candidates: Vec<String>,
    pub exif: Option<ExifSummary>,
    pub text_notes: Vec<String>,
}

pub fn is_png(raw: &[u8]) -> bool {
    raw.starts_with(b"\x89PNG\r\n\x1a\n")
}

pub fn analyze_png(raw: &[u8]) -> Option<PngForensicsReport> {
    if !is_png(raw) {
        return None;
    }

    let mut pos = 8usize;
    let mut index = 0usize;
    let mut chunks = Vec::new();
    let mut ihdr: Option<PngIhdr> = None;
    let mut plte_entries = Vec::new();
    let mut idat_concat = Vec::new();
    let mut apng_frames_count = 0usize;
    let mut apng_delay_nums: Vec<u32> = Vec::new();
    let mut apng_delay_dens: Vec<u32> = Vec::new();
    let mut exif: Option<ExifSummary> = None;
    let mut text_notes = Vec::new();

    while pos + 12 <= raw.len() {
        let length = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let kind_bytes = &raw[pos + 4..pos + 8];
        let kind = String::from_utf8_lossy(kind_bytes).to_string();
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(length);
        if data_end + 4 > raw.len() {
            break;
        }
        let data = &raw[data_start..data_end];
        let stored_crc = u32::from_be_bytes([
            raw[data_end],
            raw[data_end + 1],
            raw[data_end + 2],
            raw[data_end + 3],
        ]);
        let computed_crc = crc32_ieee(&raw[pos + 4..data_end]);
        let crc_valid = stored_crc == computed_crc;

        let mut decoded_note = None;
        match kind.as_str() {
            "IHDR" if data.len() == 13 => {
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                ihdr = Some(PngIhdr {
                    width,
                    height,
                    bit_depth: data[8],
                    color_type: data[9],
                    interlace: data[12],
                    stored_crc,
                    computed_crc,
                });
                decoded_note = Some(format!(
                    "{}x{}, depth={}, color_type={}",
                    width, height, data[8], data[9]
                ));
            }
            "PLTE" => {
                for tri in data.chunks_exact(3) {
                    plte_entries.push([tri[0], tri[1], tri[2]]);
                }
                decoded_note = Some(format!("{} palette colors", plte_entries.len()));
            }
            "IDAT" => {
                idat_concat.extend_from_slice(data);
            }
            "tEXt" => {
                let s = ascii_preview(data).replace('\0', " = ");
                text_notes.push(format!("tEXt: {s}"));
                decoded_note = Some(s);
            }
            "zTXt" => {
                if let Some(nul) = data.iter().position(|&b| b == 0) {
                    let kw = String::from_utf8_lossy(&data[..nul]);
                    if data.len() > nul + 2 {
                        if let Some(inflated) = try_zlib_decompress(&data[nul + 2..]) {
                            let s = format!("{kw} = {}", ascii_preview(&inflated));
                            if !kw.starts_with("Raw profile type ") {
                                text_notes.push(format!("zTXt: {s}"));
                            }
                            decoded_note = Some(s);
                        } else {
                            decoded_note = Some(format!("{kw} (zlib failed)"));
                        }
                    }
                }
            }
            "iTXt" => {
                if let Some(nul) = data.iter().position(|&b| b == 0) {
                    let kw = String::from_utf8_lossy(&data[..nul]);
                    if data.len() > nul + 3 && data[nul + 1] == 1 {
                        // compressed iTXt: skip comp_flag, comp_method, lang_tag\0, trans_kw\0
                        let rest = &data[nul + 3..];
                        if let Some(n1) = rest.iter().position(|&b| b == 0) {
                            let rest2 = &rest[n1 + 1..];
                            if let Some(n2) = rest2.iter().position(|&b| b == 0) {
                                if let Some(inflated) = try_zlib_decompress(&rest2[n2 + 1..]) {
                                    decoded_note =
                                        Some(format!("{kw} = {}", ascii_preview(&inflated)));
                                }
                            }
                        }
                    }
                    if decoded_note.is_none() {
                        let s = format!("{kw}: {}", ascii_preview(data));
                        decoded_note = Some(s);
                    }
                    for xnote in extract_xmp_notes(data) {
                        text_notes.push(format!("iTXt XMP: {xnote}"));
                    }
                    if let Some(ref dn) = decoded_note {
                        if !kw.starts_with("XML:com.adobe.xmp") {
                            text_notes.push(format!("iTXt: {dn}"));
                        }
                    }
                }
            }
            "eXIf" => {
                if let Some(parsed) = parse_exif_bytes(data) {
                    let hi = format_exif_highlights(&parsed);
                    let summary = if hi.is_empty() {
                        format!("{} EXIF tags", parsed.tags.len())
                    } else {
                        hi.iter()
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect::<Vec<_>>()
                            .join(" | ")
                    };
                    decoded_note = Some(summary);
                    exif = Some(parsed);
                } else {
                    decoded_note = Some(format!("EXIF preview: {}", ascii_preview(data)));
                }
            }
            "fcTL" => {
                apng_frames_count += 1;
                if data.len() >= 24 {
                    let dn = u16::from_be_bytes([data[20], data[21]]) as u32;
                    let dd = u16::from_be_bytes([data[22], data[23]]) as u32;
                    apng_delay_nums.push(dn);
                    apng_delay_dens.push(dd);
                }
            }
            _ => {
                let is_standard = matches!(
                    kind.as_str(),
                    "IHDR" | "PLTE" | "IDAT" | "IEND" | "tRNS" | "cHRM" | "gAMA" | "iCCP"
                        | "sBIT" | "sRGB" | "tEXt" | "zTXt" | "iTXt" | "bKGD" | "hIST"
                        | "pHYs" | "sPLT" | "tIME" | "acTL" | "fcTL" | "fdAT" | "eXIf"
                );
                if !is_standard {
                    decoded_note = Some(format!(
                        "CUSTOM CHUNK! preview={}",
                        ascii_preview(&data[..data.len().min(96)])
                    ));
                }
            }
        }

        chunks.push(PngChunkInfo {
            index,
            offset: pos,
            kind: kind.clone(),
            length,
            crc_valid,
            decoded_note,
            raw_data: if length <= 65536 && !matches!(kind.as_str(), "IDAT") {
                data.to_vec()
            } else {
                Vec::new()
            },
        });

        index += 1;
        pos = data_end + 4;
        if kind == "IEND" {
            break;
        }
    }

    // PLTE LSB extraction (R bits, G bits, B bits, and interleaved RGB LSBs)
    let plte_lsb_preview = extract_palette_lsb_hint(&plte_entries);

    // Decompress concatenated IDAT stream to inspect zlib slack + scanline filter bytes
    let idat_total_bytes = idat_concat.len();
    let mut idat_slack_bytes = Vec::new();
    let mut idat_decompressed_bytes = 0usize;
    let mut idat_zlib_failed = false;
    let mut scanline_filter_bytes = Vec::new();
    let mut filter_bitstream_ascii = None;
    let mut filter_raw_ascii = None;

    if !idat_concat.is_empty() {
        if let Some((decompressed, consumed)) = try_zlib_decompress_with_consumed(&idat_concat) {
            idat_decompressed_bytes = decompressed.len();
            if consumed < idat_concat.len() {
                idat_slack_bytes = idat_concat[consumed..].to_vec();
            }
            if let Some(ref info) = ihdr {
                if info.interlace == 0 && info.width > 0 && info.height > 0 {
                    let channels = match info.color_type {
                        0 => 1usize,
                        2 => 3,
                        3 => 1,
                        4 => 2,
                        6 => 4,
                        _ => 0,
                    };
                    if channels > 0 {
                        let scanline_payload = (info.width as usize * info.bit_depth as usize * channels + 7) / 8;
                        let stride = 1 + scanline_payload;
                        for row in 0..info.height as usize {
                            let idx = row * stride;
                            if idx < decompressed.len() {
                                scanline_filter_bytes.push(decompressed[idx]);
                            }
                        }
                        if !scanline_filter_bytes.is_empty() {
                            // Check direct ASCII in filter bytes (custom non-standard filter bytes)
                            let printable_count = scanline_filter_bytes
                                .iter()
                                .filter(|&&b| (0x20..=0x7E).contains(&b))
                                .count();
                            if printable_count * 2 >= scanline_filter_bytes.len() && printable_count >= 6 {
                                filter_raw_ascii = Some(ascii_preview(&scanline_filter_bytes));
                            }
                            // Check packed LSB bitstreams inside scanline filter bytes (0/1 or even/odd)
                            let packed: Vec<u8> = scanline_filter_bytes
                                .chunks_exact(8)
                                .map(|c| {
                                    let mut byte = 0u8;
                                    for &fb in c {
                                        byte = (byte << 1) | (fb & 1);
                                    }
                                    byte
                                })
                                .collect();
                            let packed_print = packed
                                .iter()
                                .filter(|&&b| (0x20..=0x7E).contains(&b))
                                .count();
                            if packed_print >= 4 && packed_print * 2 >= packed.len() {
                                filter_bitstream_ascii = Some(ascii_preview(&packed));
                            }
                        }
                    }
                }
            }
        } else {
            idat_zlib_failed = true;
        }
    }

    let apng_delay_candidates = decode_apng_delays(&apng_delay_nums, &apng_delay_dens);

    Some(PngForensicsReport {
        ihdr,
        chunks,
        plte_entries,
        plte_lsb_preview,
        idat_total_bytes,
        idat_slack_bytes,
        idat_decompressed_bytes,
        idat_zlib_failed,
        scanline_filter_bytes,
        filter_bitstream_ascii,
        filter_raw_ascii,
        apng_frames_count,
        apng_delay_candidates,
        exif,
        text_notes,
    })
}

fn extract_palette_lsb_hint(entries: &[[u8; 3]]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut notes = Vec::new();
    for (name, extractor) in [
        ("R_lsb", Box::new(|p: &[u8; 3]| p[0] & 1) as Box<dyn Fn(&[u8; 3]) -> u8>),
        ("G_lsb", Box::new(|p: &[u8; 3]| p[1] & 1)),
        ("B_lsb", Box::new(|p: &[u8; 3]| p[2] & 1)),
    ] {
        let bits: Vec<u8> = entries.iter().map(extractor).collect();
        let bytes: Vec<u8> = bits
            .chunks_exact(8)
            .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b))
            .collect();
        let p_cnt = bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count();
        if p_cnt >= 4 && p_cnt * 2 >= bytes.len() {
            notes.push(format!("{name}: {}", ascii_preview(&bytes)));
        }
    }
    // Check raw interleaved RGB bytes from palette
    let flat: Vec<u8> = entries.iter().flat_map(|p| p.iter().copied()).collect();
    let flat_print = flat.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count();
    if flat_print >= 6 && flat_print * 2 >= flat.len() {
        notes.push(format!("RawRGB: {}", ascii_preview(&flat[..flat.len().min(120)])));
    }
    notes.join(" | ")
}

/// Brute-force corrupted IHDR width & height against the stored CRC32.
/// Returns `Some((width, height))` if found within `1..=max_single` (1D search first) or `1..=max_joint` (2D parallel search).
pub fn bruteforce_ihdr_dimensions(
    raw: &[u8],
    max_single: u32,
    max_joint: u32,
) -> Option<(u32, u32)> {
    if !is_png(raw) || raw.len() < 33 || &raw[12..16] != b"IHDR" {
        return None;
    }
    let stored_crc = u32::from_be_bytes([raw[29], raw[30], raw[31], raw[32]]);
    let orig_w = u32::from_be_bytes([raw[16], raw[17], raw[18], raw[19]]);
    let orig_h = u32::from_be_bytes([raw[20], raw[21], raw[22], raw[23]]);
    let tail = [raw[24], raw[25], raw[26], raw[27], raw[28]];

    let check = |w: u32, h: u32| -> bool {
        let mut buf = [0u8; 17];
        buf[0..4].copy_from_slice(b"IHDR");
        buf[4..8].copy_from_slice(&w.to_be_bytes());
        buf[8..12].copy_from_slice(&h.to_be_bytes());
        buf[12..17].copy_from_slice(&tail);
        crc32_ieee(&buf) == stored_crc
    };

    if check(orig_w, orig_h) {
        return Some((orig_w, orig_h));
    }

    // Pass 1: fix height keeping width
    if let Some(h) = (1..=max_single).into_par_iter().find_first(|&h| check(orig_w, h)) {
        return Some((orig_w, h));
    }
    // Pass 2: fix width keeping height
    if let Some(w) = (1..=max_single).into_par_iter().find_first(|&w| check(w, orig_h)) {
        return Some((w, orig_h));
    }
    // Pass 3: full 2D search up to max_joint x max_joint (pre-compute CRC up to "IHDR")
    let ihdr_crc_prefix = !crc32_ieee(b"IHDR");
    (1..=max_joint).into_par_iter().find_map_first(|w| {
        let w_crc = crc32_update_u32_be(ihdr_crc_prefix, w);
        for h in 1..=max_joint {
            let mut c = crc32_update_u32_be(w_crc, h);
            for &b in &tail {
                c ^= b as u32;
                for _ in 0..8 {
                    let mask = (c & 1).wrapping_neg();
                    c = (c >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            if !c == stored_crc {
                return Some((w, h));
            }
        }
        None
    })
}

/// Write updated width & height into IHDR and recompute IHDR CRC so any viewer can open it.
pub fn repair_png_ihdr(raw: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if !is_png(raw) || raw.len() < 33 || &raw[12..16] != b"IHDR" {
        return Err("Not a valid PNG with IHDR at offset 8".to_string());
    }
    let mut out = raw.to_vec();
    out[16..20].copy_from_slice(&width.to_be_bytes());
    out[20..24].copy_from_slice(&height.to_be_bytes());
    let new_crc = crc32_ieee(&out[12..29]);
    out[29..33].copy_from_slice(&new_crc.to_be_bytes());
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct GifDelayAudit {
    pub delays_ms: Vec<u32>,
    pub distinct_ms: Vec<u32>,
    pub decoded_candidates: Vec<String>,
}

/// Extract per-frame delays directly from raw GIF Graphic Control Extension (`21 F9 04 ...`) blocks.
pub fn audit_gif_delays(raw: &[u8]) -> Option<GifDelayAudit> {
    if !(raw.starts_with(b"GIF89a") || raw.starts_with(b"GIF87a")) {
        return None;
    }
    let mut delays_ms = Vec::new();
    let mut i = 0usize;
    while i + 8 <= raw.len() {
        if raw[i] == 0x21 && raw[i + 1] == 0xF9 && raw[i + 2] == 0x04 && raw[i + 7] == 0x00 {
            let cs = u16::from_le_bytes([raw[i + 4], raw[i + 5]]) as u32;
            delays_ms.push(cs * 10);
            i += 8;
        } else {
            i += 1;
        }
    }
    if delays_ms.is_empty() {
        return None;
    }

    let mut distinct_ms = delays_ms.clone();
    distinct_ms.sort_unstable();
    distinct_ms.dedup();

    let mut decoded_candidates = Vec::new();

    // Candidate 1: direct ASCII / ASCII-centiseconds if delays are printable values
    let as_bytes: Vec<u8> = delays_ms
        .iter()
        .filter_map(|&ms| u8::try_from(ms / 10).ok())
        .collect();
    if as_bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count() >= 4 {
        decoded_candidates.push(format!("Centiseconds as ASCII: {}", ascii_preview(&as_bytes)));
    }
    let as_ms_bytes: Vec<u8> = delays_ms
        .iter()
        .filter_map(|&ms| u8::try_from(ms).ok())
        .collect();
    if as_ms_bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count() >= 4 {
        decoded_candidates.push(format!("Milliseconds as ASCII: {}", ascii_preview(&as_ms_bytes)));
    }

    // Candidate 2: Binary decoding if exactly 2 distinct delays (classic GIF timing stego!)
    if distinct_ms.len() == 2 {
        let (a, b) = (distinct_ms[0], distinct_ms[1]);
        for (zero_val, label) in [(a, format!("{a}ms=0, {b}ms=1")), (b, format!("{b}ms=0, {a}ms=1"))]
        {
            let bits: Vec<u8> = delays_ms
                .iter()
                .map(|&d| if d == zero_val { 0 } else { 1 })
                .collect();
            let msb_bytes: Vec<u8> = bits
                .chunks_exact(8)
                .map(|c| c.iter().fold(0u8, |acc, &bit| (acc << 1) | bit))
                .collect();
            if msb_bytes.iter().filter(|&&x| (0x20..=0x7E).contains(&x)).count() >= 2 {
                decoded_candidates.push(format!("{label} (MSB): {}", ascii_preview(&msb_bytes)));
            }
            let lsb_bytes: Vec<u8> = bits
                .chunks_exact(8)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u8, |acc, (idx, &bit)| acc | (bit << idx))
                })
                .collect();
            if lsb_bytes.iter().filter(|&&x| (0x20..=0x7E).contains(&x)).count() >= 2 {
                decoded_candidates.push(format!("{label} (LSB): {}", ascii_preview(&lsb_bytes)));
            }
        }
    }

    Some(GifDelayAudit {
        delays_ms,
        distinct_ms,
        decoded_candidates,
    })
}

fn decode_two_value_delays(delays: &[u32], unit: &str) -> Vec<String> {
    let mut distinct = delays.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let (a, b) = (distinct[0], distinct[1]);
    for (zero_val, label) in [
        (a, format!("{a}{unit}=0, {b}{unit}=1")),
        (b, format!("{b}{unit}=0, {a}{unit}=1")),
    ] {
        let bits: Vec<u8> = delays.iter().map(|&d| if d == zero_val { 0 } else { 1 }).collect();
        let msb_bytes: Vec<u8> = bits
            .chunks_exact(8)
            .map(|c| c.iter().fold(0u8, |acc, &bit| (acc << 1) | bit))
            .collect();
        if msb_bytes.iter().filter(|&&x| (0x20..=0x7E).contains(&x)).count() >= 2 {
            out.push(format!("{label} (MSB): {}", ascii_preview(&msb_bytes)));
        }
        let lsb_bytes: Vec<u8> = bits
            .chunks_exact(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |acc, (idx, &bit)| acc | (bit << idx))
            })
            .collect();
        if lsb_bytes.iter().filter(|&&x| (0x20..=0x7E).contains(&x)).count() >= 2 {
            out.push(format!("{label} (LSB): {}", ascii_preview(&lsb_bytes)));
        }
    }
    out
}

fn decode_apng_delays(delay_nums: &[u32], delay_dens: &[u32]) -> Vec<String> {
    if delay_nums.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let num_bytes: Vec<u8> = delay_nums.iter().filter_map(|&v| u8::try_from(v).ok()).collect();
    if num_bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count() >= 4 {
        out.push(format!("fcTL delay_num as ASCII: {}", ascii_preview(&num_bytes)));
    }
    let den_bytes: Vec<u8> = delay_dens.iter().filter_map(|&v| u8::try_from(v).ok()).collect();
    if den_bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count() >= 4 {
        out.push(format!("fcTL delay_den as ASCII: {}", ascii_preview(&den_bytes)));
    }
    out.extend(decode_two_value_delays(delay_nums, ""));
    out
}
fn is_valid_zlib_header(data: &[u8]) -> bool {
    if data.len() < 2 {
        return false;
    }
    let (cmf, flg) = (data[0] as u16, data[1] as u16);
    (cmf & 0x0F) == 8 && ((cmf * 256 + flg) % 31) == 0
}

fn check_zlib_prefix_status(prefix: &[u8]) -> Result<usize, ()> {
    let mut dec = ZlibDecoder::new(prefix);
    let mut buf = Vec::new();
    match dec.read_to_end(&mut buf) {
        Ok(_) => Ok(buf.len()),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(0), // valid partial stream so far
        Err(_) => Err(()),
    }
}

/// Reorder shuffled PNG `IDAT` chunks using incremental zlib stream prefix pruning.
/// Returns `(rebuilt_png_bytes, recovered_chunk_indices)`.
pub fn reorder_shuffled_idat_png(raw: &[u8]) -> Result<(Vec<u8>, Vec<usize>), String> {
    if !is_png(raw) {
        return Err("Not a valid PNG signature".to_string());
    }
    let mut pos = 8usize;
    let mut pre_idat = Vec::new();
    let mut post_idat = Vec::new();
    let mut idat_chunks: Vec<Vec<u8>> = Vec::new();
    let mut ihdr_expected_bytes: Option<usize> = None;

    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let kind = &raw[pos + 4..pos + 8];
        let end = pos + 8 + len;
        if end + 4 > raw.len() {
            break;
        }
        let full_chunk = &raw[pos..end + 4];
        if kind == b"IHDR" && len == 13 {
            let d = &raw[pos + 8..end];
            let w = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) as usize;
            let h = u32::from_be_bytes([d[4], d[5], d[6], d[7]]) as usize;
            let depth = d[8] as usize;
            let ctype = d[9];
            let ch = match ctype {
                0 => 1usize,
                2 => 3,
                3 => 1,
                4 => 2,
                6 => 4,
                _ => 0,
            };
            if ch > 0 && w > 0 && h > 0 {
                let row_bytes = 1 + (w * depth * ch + 7) / 8;
                ihdr_expected_bytes = Some(h * row_bytes);
            }
        }
        if kind == b"IDAT" {
            idat_chunks.push(raw[pos + 8..end].to_vec());
        } else if idat_chunks.is_empty() {
            pre_idat.extend_from_slice(full_chunk);
        } else {
            post_idat.extend_from_slice(full_chunk);
        }
        pos = end + 4;
        if kind == b"IEND" {
            break;
        }
    }

    if idat_chunks.is_empty() {
        return Err("No IDAT chunks found".to_string());
    }
    let n = idat_chunks.len();
    if n > 12 {
        return Err(format!("Too many IDAT chunks ({n}) for permutation reordering"));
    }

    // Check if already valid
    let mut concat = Vec::new();
    for c in &idat_chunks {
        concat.extend_from_slice(c);
    }
    if let Some((dec, _)) = try_zlib_decompress_with_consumed(&concat) {
        if ihdr_expected_bytes.map_or(true, |exp| dec.len() >= exp) {
            return Ok((raw.to_vec(), (0..n).collect()));
        }
    }

    let mut used = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut stream_buf = Vec::new();
    let mut solution: Option<Vec<usize>> = None;

    fn dfs(
        chunks: &[Vec<u8>],
        used: &mut [bool],
        order: &mut Vec<usize>,
        stream_buf: &mut Vec<u8>,
        expected_len: Option<usize>,
        solution: &mut Option<Vec<usize>>,
    ) -> bool {
        if order.len() == chunks.len() {
            if let Ok(decompressed_len) = check_zlib_prefix_status(stream_buf) {
                if decompressed_len > 0 && expected_len.map_or(true, |exp| decompressed_len >= exp) {
                    *solution = Some(order.clone());
                    return true;
                }
            }
            return false;
        }

        for i in 0..chunks.len() {
            if used[i] {
                continue;
            }
            if order.is_empty() && !is_valid_zlib_header(&chunks[i]) {
                continue;
            }
            let prev_len = stream_buf.len();
            stream_buf.extend_from_slice(&chunks[i]);
            if check_zlib_prefix_status(stream_buf).is_ok() {
                used[i] = true;
                order.push(i);
                if dfs(chunks, used, order, stream_buf, expected_len, solution) {
                    return true;
                }
                order.pop();
                used[i] = false;
            }
            stream_buf.truncate(prev_len);
        }
        false
    }

    dfs(
        &idat_chunks,
        &mut used,
        &mut order,
        &mut stream_buf,
        ihdr_expected_bytes,
        &mut solution,
    );

    let best = solution.ok_or("Could not find a valid zlib permutation of IDAT chunks")?;
    let mut rebuilt = b"\x89PNG\r\n\x1a\n".to_vec();
    rebuilt.extend_from_slice(&pre_idat);
    for &idx in &best {
        let data = &idat_chunks[idx];
        rebuilt.extend_from_slice(&(data.len() as u32).to_be_bytes());
        rebuilt.extend_from_slice(b"IDAT");
        rebuilt.extend_from_slice(data);
        let mut crc_in = Vec::with_capacity(4 + data.len());
        crc_in.extend_from_slice(b"IDAT");
        crc_in.extend_from_slice(data);
        rebuilt.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
    }
    rebuilt.extend_from_slice(&post_idat);
    Ok((rebuilt, best))
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Defilter an 8-bit indexed (`color_type == 3`) PNG and render raw palette index visualizations:
/// `(index_grayscale, index_lsb_bit0)` — defeats swapped/camouflaged `PLTE` palettes!
pub fn recover_indexed_png_views(raw: &[u8]) -> Option<(RgbaImage, RgbaImage)> {
    let report = analyze_png(raw)?;
    let ihdr = report.ihdr?;
    if ihdr.color_type != 3 || ihdr.bit_depth != 8 || ihdr.interlace != 0 {
        return None;
    }

    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let kind = &raw[pos + 4..pos + 8];
        let end = pos + 8 + len;
        if end + 4 > raw.len() {
            break;
        }
        if kind == b"IDAT" {
            idat.extend_from_slice(&raw[pos + 8..end]);
        }
        pos = end + 4;
        if kind == b"IEND" {
            break;
        }
    }

    let decompressed = try_zlib_decompress(&idat)?;
    let w = ihdr.width as usize;
    let h = ihdr.height as usize;
    let stride = 1 + w;
    if decompressed.len() < h * stride {
        return None;
    }

    let mut prev_row = vec![0u8; w];
    let mut cur_row = vec![0u8; w];
    let mut gray_img = RgbaImage::new(ihdr.width, ihdr.height);
    let mut lsb_img = RgbaImage::new(ihdr.width, ihdr.height);

    for y in 0..h {
        let ftype = decompressed[y * stride];
        let src = &decompressed[y * stride + 1..(y + 1) * stride];
        for x in 0..w {
            let a = if x > 0 { cur_row[x - 1] } else { 0 };
            let b = prev_row[x];
            let c = if x > 0 { prev_row[x - 1] } else { 0 };
            let val = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => src[x],
            };
            cur_row[x] = val;
            gray_img.put_pixel(x as u32, y as u32, Rgba([val, val, val, 255]));
            let bitv = if (val & 1) == 1 { 255 } else { 0 };
            lsb_img.put_pixel(x as u32, y as u32, Rgba([bitv, bitv, bitv, 255]));
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Some((gray_img, lsb_img))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[4..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    #[test]
    fn ihdr_height_crc_bruteforce_repairs_cropped_png() {
        let true_w = 128u32;
        let true_h = 97u32;
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&true_w.to_be_bytes());
        ihdr.extend_from_slice(&true_h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&make_chunk(b"IEND", &[]));

        // Corrupt height from 97 -> 10 WITHOUT updating CRC (classic CTF cropped PNG!)
        png[20..24].copy_from_slice(&10u32.to_be_bytes());

        let found = bruteforce_ihdr_dimensions(&png, 2000, 300);
        assert_eq!(found, Some((128, 97)));

        let fixed = repair_png_ihdr(&png, 128, 97).unwrap();
        let report = analyze_png(&fixed).unwrap();
        assert!(report.chunks[0].crc_valid);
        assert_eq!(report.ihdr.unwrap().height, 97);
    }

    #[test]
    fn png_ztxt_and_filter_byte_stego_detected() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&4u32.to_be_bytes()); // w=4
        ihdr.extend_from_slice(&6u32.to_be_bytes()); // h=6 scanlines
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB => stride = 1 + 12 = 13

        // Put ASCII "FILTER" in each row's filter byte!
        let mut scanlines = Vec::new();
        for &fb in b"FILTER" {
            scanlines.push(fb);
            scanlines.extend_from_slice(&[0u8; 12]);
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&scanlines).unwrap();
        let mut idat = enc.finish().unwrap();
        // Append hidden zlib slack!
        idat.extend_from_slice(b"SLACK_FLAG");

        // Compressed zTXt chunk
        let mut z_enc = ZlibEncoder::new(Vec::new(), Compression::default());
        z_enc.write_all(b"flag{ztxt_hidden}").unwrap();
        let mut ztxt = b"Author\0\x00".to_vec();
        ztxt.extend_from_slice(&z_enc.finish().unwrap());

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&make_chunk(b"zTXt", &ztxt));
        png.extend_from_slice(&make_chunk(b"IDAT", &idat));
        png.extend_from_slice(&make_chunk(b"IEND", &[]));

        let report = analyze_png(&png).unwrap();
        assert_eq!(report.filter_raw_ascii.as_deref(), Some("FILTER"));
        assert_eq!(report.idat_slack_bytes, b"SLACK_FLAG");
        assert!(
            report
                .chunks
                .iter()
                .any(|c| c.decoded_note.as_deref().unwrap_or("").contains("flag{ztxt_hidden}"))
        );
    }

    #[test]
    fn gif_delay_binary_decoder_finds_ascii() {
        // Encode ASCII "OK" = 0x4F 0x4B -> 01001111 01001011
        let bits = "0100111101001011";
        let mut gif = b"GIF89a".to_vec();
        for ch in bits.bytes() {
            let cs: u16 = if ch == b'0' { 5 } else { 10 }; // 50ms vs 100ms
            gif.extend_from_slice(&[0x21, 0xF9, 0x04, 0x00]);
            gif.extend_from_slice(&cs.to_le_bytes());
            gif.extend_from_slice(&[0x00, 0x00]);
        }
        let audit = audit_gif_delays(&gif).unwrap();
        assert!(audit.decoded_candidates.iter().any(|s| s.contains("OK")));
    }

    #[test]
    fn shuffled_idat_chunks_reordered_cleanly() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&16u32.to_be_bytes());
        ihdr.extend_from_slice(&16u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let mut scanlines = Vec::new();
        for y in 0..16u8 {
            scanlines.push(0);
            for x in 0..48u8 {
                scanlines.push(x.wrapping_mul(y.wrapping_add(3)));
            }
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&scanlines).unwrap();
        let full_idat = enc.finish().unwrap();
        let third = (full_idat.len() / 3).max(1);
        let c0 = &full_idat[..third];
        let c1 = &full_idat[third..third * 2];
        let c2 = &full_idat[third * 2..];

        // Deliberately shuffle IDAT chunks: [c2, c0, c1]
        let mut broken = b"\x89PNG\r\n\x1a\n".to_vec();
        broken.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        broken.extend_from_slice(&make_chunk(b"IDAT", c2));
        broken.extend_from_slice(&make_chunk(b"IDAT", c0));
        broken.extend_from_slice(&make_chunk(b"IDAT", c1));
        broken.extend_from_slice(&make_chunk(b"IEND", &[]));

        let (rebuilt, order) = reorder_shuffled_idat_png(&broken).unwrap();
        assert_eq!(order, vec![1, 2, 0]);
        assert!(image::load_from_memory(&rebuilt).is_ok());
    }

    #[test]
    fn palette_swap_index_map_recovers_hidden_shape() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 3, 0, 0, 0]); // color_type 3 = Indexed

        // Camouflaged PLTE where EVERY color is identical black [0,0,0]!
        let plte = vec![0u8; 256 * 3];
        let mut scan = Vec::new();
        for y in 0..4u8 {
            scan.push(0);
            for x in 0..4u8 {
                scan.push(if x == y { 1 } else { 0 });
            }
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&scan).unwrap();
        let idat = enc.finish().unwrap();

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&make_chunk(b"PLTE", &plte));
        png.extend_from_slice(&make_chunk(b"IDAT", &idat));
        png.extend_from_slice(&make_chunk(b"IEND", &[]));

        let (_, lsb_img) = recover_indexed_png_views(&png).unwrap();
        assert_eq!(lsb_img.get_pixel(0, 0).0[0], 255);
        assert_eq!(lsb_img.get_pixel(1, 0).0[0], 0);
    }

    #[test]
    fn apng_fctl_delay_ascii_decoded() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        png.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        for (i, &ch) in b"FLAG:TEST".iter().enumerate() {
            let mut fctl = vec![0u8; 26];
            fctl[0..4].copy_from_slice(&(i as u32).to_be_bytes());
            fctl[20..22].copy_from_slice(&(ch as u16).to_be_bytes());
            fctl[22..24].copy_from_slice(&10u16.to_be_bytes());
            png.extend_from_slice(&make_chunk(b"fcTL", &fctl));
        }
        png.extend_from_slice(&make_chunk(b"IEND", &[]));
        let rep = analyze_png(&png).unwrap();
        assert_eq!(rep.apng_frames_count, 9);
        assert!(
            rep.apng_delay_candidates
                .iter()
                .any(|c| c.contains("FLAG:TEST"))
        );
    }
}
