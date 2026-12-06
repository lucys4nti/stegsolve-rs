use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct ExifTag {
    pub ifd: &'static str,
    pub tag_id: u16,
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone)]
pub struct ExifSummary {
    pub tags: Vec<ExifTag>,
    pub gps_decimal: Option<(f64, f64)>,
}

fn read_u16(buf: &[u8], off: usize, big_endian: bool) -> Option<u16> {
    let s = buf.get(off..off + 2)?;
    Some(if big_endian {
        u16::from_be_bytes([s[0], s[1]])
    } else {
        u16::from_le_bytes([s[0], s[1]])
    })
}

fn read_u32(buf: &[u8], off: usize, big_endian: bool) -> Option<u32> {
    let s = buf.get(off..off + 4)?;
    Some(if big_endian {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_i32(buf: &[u8], off: usize, big_endian: bool) -> Option<i32> {
    let s = buf.get(off..off + 4)?;
    Some(if big_endian {
        i32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        i32::from_le_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn tag_display_name(ifd: &str, tag_id: u16) -> String {
    if ifd == "GPS" {
        return match tag_id {
            0x0000 => "GPSVersionID",
            0x0001 => "GPSLatitudeRef",
            0x0002 => "GPSLatitude",
            0x0003 => "GPSLongitudeRef",
            0x0004 => "GPSLongitude",
            0x0005 => "GPSAltitudeRef",
            0x0006 => "GPSAltitude",
            0x0007 => "GPSTimeStamp",
            0x001B => "GPSProcessingMethod",
            0x001C => "GPSAreaInformation",
            0x001D => "GPSDateStamp",
            _ => return format!("0x{tag_id:04X}"),
        }
        .to_string();
    }

    match tag_id {
        0x0100 => "ImageWidth",
        0x0101 => "ImageLength",
        0x010E => "ImageDescription",
        0x010F => "Make",
        0x0110 => "Model",
        0x0112 => "Orientation",
        0x0128 => "ResolutionUnit",
        0x0131 => "Software",
        0x0132 => "DateTime",
        0x013B => "Artist",
        0x013E => "WhitePoint",
        0x0213 => "YCbCrPositioning",
        0x02BC => "XMP",
        0x8298 => "Copyright",
        0x829A => "ExposureTime",
        0x829D => "FNumber",
        0x83BB => "IPTC-NAA",
        0x8769 => "ExifIFDPointer",
        0x8825 => "GPSInfoIFDPointer",
        0x8827 => "ISO",
        0x9000 => "ExifVersion",
        0x9003 => "DateTimeOriginal",
        0x9004 => "CreateDate",
        0x9101 => "ComponentsConfiguration",
        0x920A => "FocalLength",
        0x927C => "MakerNote",
        0x9286 => "UserComment",
        0x9C9B => "XPTitle",
        0x9C9C => "XPComment",
        0x9C9D => "XPAuthor",
        0x9C9E => "XPKeywords",
        0x9C9F => "XPSubject",
        0xA000 => "FlashpixVersion",
        0xA002 => "ExifImageWidth",
        0xA003 => "ExifImageHeight",
        0xA005 => "InteropIFDPointer",
        0xA420 => "ImageUniqueID",
        0xA430 => "CameraOwnerName",
        0xA431 => "BodySerialNumber",
        0xA432 => "LensSpecification",
        0xA433 => "LensMake",
        0xA434 => "LensModel",
        _ => return format!("0x{tag_id:04X}"),
    }
    .to_string()
}

fn decode_utf16le_trim(bytes: &[u8]) -> String {
    let mut u16s = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 {
            break;
        }
        u16s.push(ch);
    }
    String::from_utf16_lossy(&u16s)
}

fn decode_ascii_trim(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

fn decode_undefined_bytes(tag_id: u16, bytes: &[u8]) -> String {
    if (0x9C9B..=0x9C9F).contains(&tag_id) {
        return decode_utf16le_trim(bytes);
    }
    if tag_id == 0x9286 {
        // UserComment has an 8-byte character code header: "ASCII\0\0\0", "UNICODE\0", or zeros
        let body = if bytes.len() >= 8 { &bytes[8..] } else { bytes };
        if bytes.starts_with(b"UNICODE\0") {
            return decode_utf16le_trim(body);
        }
        return decode_ascii_trim(body);
    }
    let printable = bytes
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\t')
        .count();
    if !bytes.is_empty() && printable * 4 >= bytes.len() * 3 {
        decode_ascii_trim(&bytes[..bytes.len().min(200)])
    } else {
        bytes[..bytes.len().min(16)]
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn dms_to_deg(rats: &[(u32, u32)]) -> Option<f64> {
    if rats.len() < 3 {
        return None;
    }
    let f = |(num, den): (u32, u32)| -> Option<f64> {
        if den == 0 {
            None
        } else {
            Some(num as f64 / den as f64)
        }
    };
    Some(f(rats[0])? + f(rats[1])? / 60.0 + f(rats[2])? / 3600.0)
}

struct GpsScratch {
    lat_ref: Option<String>,
    lon_ref: Option<String>,
    lat_dms: Option<Vec<(u32, u32)>>,
    lon_dms: Option<Vec<(u32, u32)>>,
}

fn parse_ifd(
    tiff: &[u8],
    ifd_offset: usize,
    ifd_name: &'static str,
    big_endian: bool,
    depth: usize,
    visited: &mut HashSet<usize>,
    tags: &mut Vec<ExifTag>,
    gps: &mut GpsScratch,
) {
    if depth > 4 || ifd_offset + 2 > tiff.len() || !visited.insert(ifd_offset) {
        return;
    }
    let Some(count) = read_u16(tiff, ifd_offset, big_endian) else {
        return;
    };
    let count = (count as usize).min(256);

    for i in 0..count {
        let entry_off = ifd_offset + 2 + i * 12;
        if entry_off + 12 > tiff.len() {
            break;
        }
        let Some(tag_id) = read_u16(tiff, entry_off, big_endian) else {
            break;
        };
        let Some(field_type) = read_u16(tiff, entry_off + 2, big_endian) else {
            break;
        };
        let Some(val_count) = read_u32(tiff, entry_off + 4, big_endian) else {
            break;
        };
        let elem_size = match field_type {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2usize,
            4 | 9 | 11 => 4usize,
            5 | 10 | 12 => 8usize,
            _ => 1usize,
        };
        let total_bytes = (val_count as usize).saturating_mul(elem_size);
        if total_bytes > 65536 {
            continue;
        }
        let inline_bytes = &tiff[entry_off + 8..entry_off + 12];
        let val_u32 = read_u32(tiff, entry_off + 8, big_endian).unwrap_or(0);

        let value_slice: &[u8] = if total_bytes <= 4 {
            &inline_bytes[..total_bytes]
        } else {
            let vo = val_u32 as usize;
            let Some(end) = vo.checked_add(total_bytes) else {
                continue;
            };
            let Some(sl) = tiff.get(vo..end) else {
                continue;
            };
            sl
        };

        // Follow sub-IFD pointers
        match tag_id {
            0x8769 if field_type == 4 => {
                parse_ifd(
                    tiff,
                    val_u32 as usize,
                    "ExifIFD",
                    big_endian,
                    depth + 1,
                    visited,
                    tags,
                    gps,
                );
                continue;
            }
            0x8825 if field_type == 4 => {
                parse_ifd(
                    tiff,
                    val_u32 as usize,
                    "GPS",
                    big_endian,
                    depth + 1,
                    visited,
                    tags,
                    gps,
                );
                continue;
            }
            0xA005 if field_type == 4 => {
                parse_ifd(
                    tiff,
                    val_u32 as usize,
                    "InteropIFD",
                    big_endian,
                    depth + 1,
                    visited,
                    tags,
                    gps,
                );
                continue;
            }
            _ => {}
        }

        let formatted = match field_type {
            2 => decode_ascii_trim(value_slice),
            1 | 7 => decode_undefined_bytes(tag_id, value_slice),
            3 => {
                let nums: Vec<String> = (0..(val_count as usize).min(8))
                    .filter_map(|k| read_u16(value_slice, k * 2, big_endian).map(|v| v.to_string()))
                    .collect();
                nums.join(", ")
            }
            4 => {
                let nums: Vec<String> = (0..(val_count as usize).min(8))
                    .filter_map(|k| read_u32(value_slice, k * 4, big_endian).map(|v| v.to_string()))
                    .collect();
                nums.join(", ")
            }
            9 => {
                let nums: Vec<String> = (0..(val_count as usize).min(8))
                    .filter_map(|k| read_i32(value_slice, k * 4, big_endian).map(|v| v.to_string()))
                    .collect();
                nums.join(", ")
            }
            5 => {
                let mut rats = Vec::new();
                for k in 0..(val_count as usize).min(8) {
                    if let (Some(n), Some(d)) = (
                        read_u32(value_slice, k * 8, big_endian),
                        read_u32(value_slice, k * 8 + 4, big_endian),
                    ) {
                        rats.push((n, d));
                    }
                }
                if ifd_name == "GPS" && tag_id == 0x0002 {
                    gps.lat_dms = Some(rats.clone());
                } else if ifd_name == "GPS" && tag_id == 0x0004 {
                    gps.lon_dms = Some(rats.clone());
                }
                rats.iter()
                    .map(|&(n, d)| {
                        if d == 1 {
                            format!("{n}")
                        } else if d != 0 {
                            format!("{:.4}", n as f64 / d as f64)
                        } else {
                            "0".to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            }
            10 => (0..(val_count as usize).min(8))
                .filter_map(|k| {
                    let n = read_i32(value_slice, k * 8, big_endian)?;
                    let d = read_i32(value_slice, k * 8 + 4, big_endian)?;
                    Some(if d != 0 {
                        format!("{:.4}", n as f64 / d as f64)
                    } else {
                        "0".to_string()
                    })
                })
                .collect::<Vec<_>>()
                .join(", "),
            _ => continue,
        };

        if ifd_name == "GPS" && tag_id == 0x0001 {
            gps.lat_ref = Some(formatted.clone());
        } else if ifd_name == "GPS" && tag_id == 0x0003 {
            gps.lon_ref = Some(formatted.clone());
        }

        if !formatted.is_empty() {
            tags.push(ExifTag {
                ifd: ifd_name,
                tag_id,
                name: tag_display_name(ifd_name, tag_id),
                value: formatted,
            });
        }
    }

    // Follow IFD chain (e.g., IFD0 -> IFD1 thumbnail) only on top level
    if depth == 0 {
        let next_ptr_off = ifd_offset + 2 + count * 12;
        if let Some(next_ifd) = read_u32(tiff, next_ptr_off, big_endian) {
            if next_ifd != 0 {
                parse_ifd(
                    tiff,
                    next_ifd as usize,
                    "IFD1",
                    big_endian,
                    depth + 1,
                    visited,
                    tags,
                    gps,
                );
            }
        }
    }
}

/// Parse TIFF/EXIF metadata from either JPEG APP1 (`Exif\0\0...`) or raw PNG `eXIf` chunk bytes.
pub fn parse_exif_bytes(raw: &[u8]) -> Option<ExifSummary> {
    let tiff = raw.strip_prefix(b"Exif\0\0").unwrap_or(raw);
    if tiff.len() < 8 {
        return None;
    }
    let big_endian = match &tiff[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return None,
    };
    if read_u16(tiff, 2, big_endian)? != 0x002A {
        return None;
    }
    let first_ifd = read_u32(tiff, 4, big_endian)? as usize;

    let mut visited = HashSet::new();
    let mut tags = Vec::new();
    let mut gps = GpsScratch {
        lat_ref: None,
        lon_ref: None,
        lat_dms: None,
        lon_dms: None,
    };

    parse_ifd(
        tiff,
        first_ifd,
        "IFD0",
        big_endian,
        0,
        &mut visited,
        &mut tags,
        &mut gps,
    );

    let gps_decimal = if let (Some(lat_v), Some(lon_v)) = (
        gps.lat_dms.as_deref().and_then(dms_to_deg),
        gps.lon_dms.as_deref().and_then(dms_to_deg),
    ) {
        let lat_sign = if gps
            .lat_ref
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("S"))
        {
            -1.0
        } else {
            1.0
        };
        let lon_sign = if gps
            .lon_ref
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("W"))
        {
            -1.0
        } else {
            1.0
        };
        Some((lat_sign * lat_v, lon_sign * lon_v))
    } else {
        None
    };

    if tags.is_empty() && gps_decimal.is_none() {
        return None;
    }

    Some(ExifSummary { tags, gps_decimal })
}

/// Format an interesting highlight list (text/user strings + GPS coordinates) for quick UI display.
pub fn format_exif_highlights(summary: &ExifSummary) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for t in &summary.tags {
        let interesting_tag = matches!(
            t.tag_id,
            0x010E
                | 0x010F
                | 0x0110
                | 0x0131
                | 0x0132
                | 0x013B
                | 0x8298
                | 0x9003
                | 0x9004
                | 0x9286
                | 0x9C9B..=0x9C9F
                | 0xA420
                | 0xA430
                | 0xA431
                | 0xA434
        ) || t.value.to_ascii_lowercase().contains("flag")
            || t.value.to_ascii_lowercase().contains("ctf");

        if interesting_tag {
            out.push((format!("[{}] {}", t.ifd, t.name), t.value.clone()));
        }
    }
    if let Some((lat, lon)) = summary.gps_decimal {
        out.push((
            "[GPS] Coordinates".to_string(),
            format!("{lat:.6}, {lon:.6}"),
        ));
    }
    out
}

/// Extract compact text entries & RDF fields from an XMP XML packet (`APP1` or PNG `iTXt`).
pub fn extract_xmp_notes(raw: &[u8]) -> Vec<String> {
    let body = raw
        .strip_prefix(b"http://ns.adobe.com/xap/1.0/\0")
        .unwrap_or(raw);
    let txt = String::from_utf8_lossy(body);
    let mut out = Vec::new();
    for tag in [
        "dc:description",
        "dc:title",
        "dc:creator",
        "dc:rights",
        "xmp:CreatorTool",
        "photoshop:AuthorsPosition",
        "exif:UserComment",
    ] {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        if let Some(s) = txt.find(&open) {
            let after = &txt[s + open.len()..];
            if let Some(e) = after.find(&close) {
                let inner = after[..e]
                    .replace("<rdf:Alt>", "")
                    .replace("</rdf:Alt>", "")
                    .replace("<rdf:Seq>", "")
                    .replace("</rdf:Seq>", "")
                    .replace("<rdf:Bag>", "")
                    .replace("</rdf:Bag>", "")
                    .replace("<rdf:li xml:lang=\"x-default\">", "")
                    .replace("<rdf:li>", "")
                    .replace("</rdf:li>", "")
                    .trim()
                    .to_string();
                if !inner.is_empty() {
                    out.push(format!("{tag} = {inner}"));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_big_endian_exif_description_and_gps() {
        // Construct a minimal Big-Endian TIFF/EXIF payload with ImageDescription + GPSInfoIFD
        let desc = b"flag{exif_gps_parsed}\0";
        let mut tiff = Vec::new();
        // Header: MM 0x002A, IFD0 @ 8
        tiff.extend_from_slice(b"MM\x00\x2A\x00\x00\x00\x08");
        // IFD0: 2 entries -> ImageDescription (0x010E) & GPSInfo (0x8825)
        let ifd0_len = 2 + 2 * 12 + 4; // 30 bytes (offsets 8..38)
        let desc_off = 8 + ifd0_len; // 38
        let gps_ifd_off = desc_off + desc.len(); // aligned fine for test
        let gps_ifd_len = 2 + 4 * 12 + 4; // 54 bytes
        let lat_off = gps_ifd_off + gps_ifd_len;
        let lon_off = lat_off + 24;

        tiff.extend_from_slice(&2u16.to_be_bytes());
        // Entry 0: ImageDescription (0x010E), ASCII (2), count, offset
        tiff.extend_from_slice(&0x010Eu16.to_be_bytes());
        tiff.extend_from_slice(&2u16.to_be_bytes());
        tiff.extend_from_slice(&(desc.len() as u32).to_be_bytes());
        tiff.extend_from_slice(&(desc_off as u32).to_be_bytes());
        // Entry 1: GPSInfo (0x8825), LONG (4), count 1, offset
        tiff.extend_from_slice(&0x8825u16.to_be_bytes());
        tiff.extend_from_slice(&4u16.to_be_bytes());
        tiff.extend_from_slice(&1u32.to_be_bytes());
        tiff.extend_from_slice(&(gps_ifd_off as u32).to_be_bytes());
        tiff.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0

        tiff.extend_from_slice(desc);

        // GPS IFD: 4 entries (LatRef, Lat, LonRef, Lon)
        tiff.extend_from_slice(&4u16.to_be_bytes());
        // GPSLatitudeRef = "N\0\0\0"
        tiff.extend_from_slice(&0x0001u16.to_be_bytes());
        tiff.extend_from_slice(&2u16.to_be_bytes());
        tiff.extend_from_slice(&2u32.to_be_bytes());
        tiff.extend_from_slice(b"N\0\0\0");
        // GPSLatitude = 3 RATIONALs @ lat_off
        tiff.extend_from_slice(&0x0002u16.to_be_bytes());
        tiff.extend_from_slice(&5u16.to_be_bytes());
        tiff.extend_from_slice(&3u32.to_be_bytes());
        tiff.extend_from_slice(&(lat_off as u32).to_be_bytes());
        // GPSLongitudeRef = "E\0\0\0"
        tiff.extend_from_slice(&0x0003u16.to_be_bytes());
        tiff.extend_from_slice(&2u16.to_be_bytes());
        tiff.extend_from_slice(&2u32.to_be_bytes());
        tiff.extend_from_slice(b"E\0\0\0");
        // GPSLongitude = 3 RATIONALs @ lon_off
        tiff.extend_from_slice(&0x0004u16.to_be_bytes());
        tiff.extend_from_slice(&5u16.to_be_bytes());
        tiff.extend_from_slice(&3u32.to_be_bytes());
        tiff.extend_from_slice(&(lon_off as u32).to_be_bytes());
        tiff.extend_from_slice(&0u32.to_be_bytes());

        // 48° 51' 29" N -> 48.858056
        for (n, d) in [(48u32, 1u32), (51, 1), (29, 1)] {
            tiff.extend_from_slice(&n.to_be_bytes());
            tiff.extend_from_slice(&d.to_be_bytes());
        }
        // 2° 17' 40" E -> 2.294444
        for (n, d) in [(2u32, 1u32), (17, 1), (40, 1)] {
            tiff.extend_from_slice(&n.to_be_bytes());
            tiff.extend_from_slice(&d.to_be_bytes());
        }

        let summary = parse_exif_bytes(&tiff).expect("valid EXIF");
        assert!(
            summary
                .tags
                .iter()
                .any(|t| t.name == "ImageDescription" && t.value == "flag{exif_gps_parsed}")
        );
        let (lat, lon) = summary.gps_decimal.expect("GPS coordinates");
        assert!((lat - 48.858056).abs() < 0.001);
        assert!((lon - 2.294444).abs() < 0.001);
    }

    #[test]
    fn parses_xmp_notes() {
        let xmp = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:RDF><rdf:Description><dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">flag{xmp_note}</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>";
        let notes = extract_xmp_notes(xmp);
        assert_eq!(notes, vec!["dc:description = flag{xmp_note}"]);
    }
}
