use crate::crypto_carve::{CarvedHit, ascii_preview, scan_magic_signatures};
use crate::exif_parser::{ExifSummary, extract_xmp_notes, parse_exif_bytes};
use crate::ultimate_stego::{TextStegoHit, detect_text_stego};

#[derive(Debug, Clone)]
pub struct JpegMarkerInfo {
    pub offset: usize,
    pub name: String,
    pub length: usize,
    pub note: String,
}

#[derive(Debug, Clone)]
pub struct EmbeddedJpegThumbnail {
    pub depth: usize,
    pub offset_in_parent: usize,
    pub com_comments: Vec<String>,
    pub exif_notes: Vec<String>,
    pub dimensions: Option<(u16, u16)>,
    pub raw_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct JpegForensicsReport {
    pub markers: Vec<JpegMarkerInfo>,
    pub com_comments: Vec<String>,
    pub dqt_tables_lsb_ascii: Option<String>,
    pub post_eoi_hits: Vec<CarvedHit>,
    pub text_stego_hits: Vec<TextStegoHit>,
    pub embedded_eoi_count: usize,
    pub exif: Option<ExifSummary>,
    pub xmp_notes: Vec<String>,
    pub embedded_thumbnails: Vec<EmbeddedJpegThumbnail>,
}

pub fn is_jpeg(raw: &[u8]) -> bool {
    raw.starts_with(b"\xFF\xD8")
}

fn marker_name(code: u8) -> String {
    match code {
        0xD8 => "SOI".to_string(),
        0xD9 => "EOI".to_string(),
        0xDA => "SOS".to_string(),
        0xDB => "DQT".to_string(),
        0xDC => "DNL".to_string(),
        0xDD => "DRI".to_string(),
        0xC0 => "SOF0 (Baseline)".to_string(),
        0xC1 => "SOF1".to_string(),
        0xC2 => "SOF2 (Progressive)".to_string(),
        0xC4 => "DHT (Huffman)".to_string(),
        0xFE => "COM (Comment)".to_string(),
        0xE0..=0xEF => format!("APP{}", code - 0xE0),
        0xD0..=0xD7 => format!("RST{}", code - 0xD0),
        _ => format!("FF {code:02X}"),
    }
}

pub fn analyze_jpeg(raw: &[u8]) -> Option<JpegForensicsReport> {
    analyze_jpeg_with_depth(raw, 0)
}

fn find_sof_dims(raw: &[u8]) -> Option<(u16, u16)> {
    let mut p = 2usize;
    while p + 9 <= raw.len() {
        if raw[p] != 0xFF {
            p += 1;
            continue;
        }
        let code = raw[p + 1];
        if (0xC0..=0xC2).contains(&code) && p + 9 <= raw.len() {
            let h = u16::from_be_bytes([raw[p + 5], raw[p + 6]]);
            let w = u16::from_be_bytes([raw[p + 7], raw[p + 8]]);
            return Some((w, h));
        }
        if matches!(code, 0xD8 | 0xD9 | 0x00) || (0xD0..=0xD7).contains(&code) {
            p += 2;
            continue;
        }
        if p + 4 > raw.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([raw[p + 2], raw[p + 3]]) as usize;
        if seg_len < 2 {
            break;
        }
        p += 2 + seg_len;
    }
    None
}

fn analyze_jpeg_with_depth(raw: &[u8], depth: usize) -> Option<JpegForensicsReport> {
    if !is_jpeg(raw) || depth > 5 {
        return None;
    }

    let mut markers = Vec::new();
    let mut com_comments = Vec::new();
    let mut dqt_raw_bytes = Vec::new();
    let mut text_stego_hits = Vec::new();
    let mut post_eoi_offset = None;
    let mut exif: Option<ExifSummary> = None;
    let mut xmp_notes = Vec::new();
    let mut embedded_thumbnails = Vec::new();

    markers.push(JpegMarkerInfo {
        offset: 0,
        name: "SOI".to_string(),
        length: 2,
        note: "Start of Image".to_string(),
    });

    let mut pos = 2usize;
    while pos + 1 < raw.len() {
        if raw[pos] != 0xFF {
            pos += 1;
            continue;
        }
        // Skip fill 0xFF bytes
        while pos + 1 < raw.len() && raw[pos + 1] == 0xFF {
            pos += 1;
        }
        if pos + 1 >= raw.len() {
            break;
        }
        let code = raw[pos + 1];
        if code == 0x00 || (0xD0..=0xD7).contains(&code) || code == 0xD8 {
            pos += 2;
            continue;
        }
        if code == 0xD9 {
            markers.push(JpegMarkerInfo {
                offset: pos,
                name: "EOI".to_string(),
                length: 2,
                note: "End of Image".to_string(),
            });
            if pos + 2 < raw.len() {
                post_eoi_offset = Some(pos + 2);
            }
            break;
        }

        if pos + 4 > raw.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > raw.len() {
            break;
        }
        let payload = &raw[pos + 4..pos + 2 + seg_len];
        let name = marker_name(code);
        let note: String;

        match code {
            0xFE => {
                let s = ascii_preview(payload);
                com_comments.push(s.clone());
                text_stego_hits.extend(detect_text_stego(payload));
                note = format!("Comment: {s}");
            }
            0xE0..=0xEF => {
                // Only inspect text-like APP segments to avoid binary ICC/EXIF homoglyph false positives
                if payload.iter().filter(|&&b| b >= 0x20 || matches!(b, b'\n' | b'\r' | b'\t')).count() * 4 >= payload.len().saturating_mul(3) {
                    text_stego_hits.extend(detect_text_stego(payload));
                }
                if payload.starts_with(b"Exif\0\0") || payload.starts_with(b"II*\0") || payload.starts_with(b"MM\0*") {
                    if let Some(parsed) = parse_exif_bytes(payload) {
                        note = format!("EXIF ({} tags)", parsed.tags.len());
                        // Extract nested EXIF thumbnail (0x0201 offset, 0x0202 length) relative to TIFF header
                        let tiff_base = if payload.starts_with(b"Exif\0\0") { 6usize } else { 0usize };
                        let thumb_off = parsed
                            .tags
                            .iter()
                            .find(|t| t.tag_id == 0x0201)
                            .and_then(|t| t.value.trim().parse::<usize>().ok());
                        let thumb_len = parsed
                            .tags
                            .iter()
                            .find(|t| t.tag_id == 0x0202)
                            .and_then(|t| t.value.trim().parse::<usize>().ok());
                        let thumb_slice_opt = match (thumb_off, thumb_len) {
                            (Some(off), Some(len))
                                if tiff_base + off + len <= payload.len()
                                    && payload[tiff_base + off..].starts_with(b"\xFF\xD8\xFF") =>
                            {
                                Some((tiff_base + off, &payload[tiff_base + off..tiff_base + off + len]))
                            }
                            _ => payload
                                .windows(3)
                                .position(|w| w == b"\xFF\xD8\xFF")
                                .map(|s| (s, &payload[s..])),
                        };
                        if depth < 5 {
                            if let Some((rel_off, sub)) = thumb_slice_opt {
                                if let Some(nested) = analyze_jpeg_with_depth(sub, depth + 1) {
                                    let mut exif_notes = Vec::new();
                                    if let Some(ref nex) = nested.exif {
                                        for (k, v) in crate::exif_parser::format_exif_highlights(nex) {
                                            exif_notes.push(format!("{k}: {v}"));
                                        }
                                    }
                                    for xn in &nested.xmp_notes {
                                        exif_notes.push(format!("XMP: {xn}"));
                                    }
                                    let nested_children = nested.embedded_thumbnails.clone();
                                    embedded_thumbnails.push(EmbeddedJpegThumbnail {
                                        depth: depth + 1,
                                        offset_in_parent: pos + 4 + rel_off,
                                        com_comments: nested.com_comments,
                                        exif_notes,
                                        dimensions: find_sof_dims(sub),
                                        raw_bytes: sub.to_vec(),
                                    });
                                    embedded_thumbnails.extend(nested_children);
                                }
                            }
                        }
                        if exif.is_none() {
                            exif = Some(parsed);
                        }
                    } else {
                        note = format!("EXIF payload ({} B)", payload.len());
                    }
                } else if payload.starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
                    let xnotes = extract_xmp_notes(payload);
                    note = if xnotes.is_empty() {
                        format!("XMP ({} B)", payload.len())
                    } else {
                        let joined = xnotes.join(" | ");
                        xmp_notes.extend(xnotes);
                        format!("XMP: {joined}")
                    };
                } else {
                    let txt = ascii_preview(&payload[..payload.len().min(96)]);
                    note = format!("Payload: {txt}");
                }
            }
            0xDB => {
                // DQT: precision_id byte + 64 or 128 table entries
                let mut tpos = 0usize;
                let mut table_cnt = 0usize;
                while tpos < payload.len() {
                    let pq_tq = payload[tpos];
                    let prec = (pq_tq >> 4) & 0x0F;
                    let sz = if prec == 0 { 64 } else { 128 };
                    tpos += 1;
                    if tpos + sz <= payload.len() {
                        dqt_raw_bytes.extend_from_slice(&payload[tpos..tpos + sz]);
                        tpos += sz;
                        table_cnt += 1;
                    } else {
                        break;
                    }
                }
                note = format!("{table_cnt} quantization table(s) ({} B)", payload.len());
            }
            0xC0..=0xC2 if payload.len() >= 6 => {
                let prec = payload[0];
                let h = u16::from_be_bytes([payload[1], payload[2]]);
                let w = u16::from_be_bytes([payload[3], payload[4]]);
                let comps = payload[5];
                note = format!("{w}x{h}, {prec}-bit, {comps} components");
            }
            0xDA => {
                // SOS is immediately followed by entropy-coded scan until EOI or next unstuffed marker
                note = format!("Scan header ({} B) -> entropy stream", seg_len);
                markers.push(JpegMarkerInfo {
                    offset: pos,
                    name,
                    length: seg_len,
                    note,
                });
                pos += 2 + seg_len;
                // Walk scan until unstuffed 0xFF 0xD9 (EOI) or another marker (excluding RST0..7 & 00)
                while pos + 1 < raw.len() {
                    if raw[pos] == 0xFF && raw[pos + 1] != 0x00 && !(0xD0..=0xD7).contains(&raw[pos + 1]) && raw[pos + 1] != 0xFF {
                        break;
                    }
                    pos += 1;
                }
                continue;
            }
            _ => {
                note = format!("{} B", payload.len());
            }
        }

        markers.push(JpegMarkerInfo {
            offset: pos,
            name,
            length: seg_len,
            note,
        });

        pos += 2 + seg_len;
    }

    // Check DQT LSBs (check for printable runs or CTF flags anywhere inside DQT LSB stream)
    let mut dqt_tables_lsb_ascii = None;
    if dqt_raw_bytes.len() >= 64 {
        let bits: Vec<u8> = dqt_raw_bytes.iter().map(|&b| b & 1).collect();
        let bytes: Vec<u8> = bits
            .chunks_exact(8)
            .map(|c| c.iter().fold(0u8, |acc, &bit| (acc << 1) | bit))
            .collect();
        let flag_hits = scan_magic_signatures(&bytes);
        let p_cnt = bytes.iter().filter(|&&b| (0x20..=0x7E).contains(&b)).count();
        if !flag_hits.is_empty() || (p_cnt >= 5 && p_cnt * 2 >= bytes.len().max(1)) {
            dqt_tables_lsb_ascii = Some(ascii_preview(&bytes));
        }
    }

    let post_eoi_hits = if let Some(off) = post_eoi_offset {
        scan_magic_signatures(&raw[off..])
    } else {
        Vec::new()
    };
    let embedded_eoi_count = raw.windows(2).filter(|w| *w == b"\xFF\xD9").count();

    Some(JpegForensicsReport {
        markers,
        com_comments,
        dqt_tables_lsb_ascii,
        post_eoi_hits,
        text_stego_hits,
        embedded_eoi_count,
        exif,
        xmp_notes,
        embedded_thumbnails,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_com_and_dqt_lsb_and_post_eoi_detected() {
        let mut jpg = vec![0xFF, 0xD8];
        // COM marker hiding a flag
        let com = b"flag{jpeg_com_marker}";
        jpg.extend_from_slice(&[0xFF, 0xFE]);
        jpg.extend_from_slice(&((com.len() + 2) as u16).to_be_bytes());
        jpg.extend_from_slice(com);

        // DQT table (64 entries) whose LSBs encode "DQTL" (4 bytes = 32 bits, padded) -> use 128 entries for 16 bytes
        // Wait 64 bits = 8 bytes! "DQT_FLAG" = 8 ASCII bytes = 64 bits -> exact 1 quantization table!
        let dqt_secret = b"DQT_FLAG";
        let mut dqt_vals = Vec::with_capacity(64);
        for &ch in dqt_secret {
            for b in (0..8).rev() {
                dqt_vals.push((16 & !1) | ((ch >> b) & 1));
            }
        }
        jpg.extend_from_slice(&[0xFF, 0xDB]);
        jpg.extend_from_slice(&((67) as u16).to_be_bytes());
        jpg.push(0x00); // 8-bit prec, id=0
        jpg.extend_from_slice(&dqt_vals);

        // EOI + trailing payload
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg.extend_from_slice(b"flag{post_eoi_jpeg}");

        let rep = analyze_jpeg(&jpg).unwrap();
        assert_eq!(rep.com_comments, vec!["flag{jpeg_com_marker}"]);
        assert_eq!(rep.dqt_tables_lsb_ascii.as_deref(), Some("DQT_FLAG"));
        assert!(rep.post_eoi_hits.iter().any(|h| h.preview.contains("flag{post_eoi_jpeg}")));
    }
}
