use crate::crypto_carve::{ascii_preview, bruteforce_single_byte_xor, scan_magic_signatures};
use crate::ctf_image::{
    ChannelChiSquare, PixelTraversal, chi_square_lsb_report, generate_traversal_coords,
};
use crate::jpeg_forensics::{JpegForensicsReport, analyze_jpeg};
use crate::png_forensics::{GifDelayAudit, PngForensicsReport, analyze_png, audit_gif_delays};
use crate::ultimate_stego::{
    LsbMatchingStat, TextStegoHit, auto_scan_emd, auto_scan_pvd, detect_lsb_matching_pm1,
    detect_text_stego, render_block_entropy_heatmap, render_pvd_heatmap,
};
use image::{AnimationDecoder, DynamicImage, ImageFormat, Rgba, RgbaImage, codecs::gif::GifDecoder};
use rayon::prelude::*;
use std::io::Cursor;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneMode {
    Normal,
    Inverted,
    RandomColorMap(u64),
    Grayscale,
    FullRed,
    FullGreen,
    FullBlue,
    FullAlpha,
    RgbParity,
    ChannelDiffRg,
    ChannelDiffRb,
    ChannelDiffGb,
    AlphaOnBlack,
    AlphaOnWhite,
    NeighborXorDiff,
    PvdHeatmap,
    BlockEntropyMap,
    RedBit(u8),
    GreenBit(u8),
    BlueBit(u8),
    AlphaBit(u8),
}

impl PlaneMode {
    pub fn all() -> Vec<Self> {
        let mut modes = vec![
            Self::Normal,
            Self::Inverted,
            Self::RandomColorMap(0x57E6_5017_u64),
            Self::Grayscale,
            Self::FullRed,
            Self::FullGreen,
            Self::FullBlue,
            Self::FullAlpha,
            Self::RgbParity,
            Self::ChannelDiffRg,
            Self::ChannelDiffRb,
            Self::ChannelDiffGb,
            Self::AlphaOnBlack,
            Self::AlphaOnWhite,
            Self::NeighborXorDiff,
            Self::PvdHeatmap,
            Self::BlockEntropyMap,
        ];
        for b in (0..8).rev() {
            modes.push(Self::RedBit(b));
        }
        for b in (0..8).rev() {
            modes.push(Self::GreenBit(b));
        }
        for b in (0..8).rev() {
            modes.push(Self::BlueBit(b));
        }
        for b in (0..8).rev() {
            modes.push(Self::AlphaBit(b));
        }
        modes
    }

    pub fn label(&self) -> String {
        match self {
            Self::Normal => "Normal (Original RGBA)".to_string(),
            Self::Inverted => "Colour Inversion (XOR 0xFF)".to_string(),
            Self::RandomColorMap(seed) => format!("Random Colour Map (#{:04X})", seed & 0xFFFF),
            Self::Grayscale => "Grayscale (Luminance)".to_string(),
            Self::FullRed => "Full Red Channel".to_string(),
            Self::FullGreen => "Full Green Channel".to_string(),
            Self::FullBlue => "Full Blue Channel".to_string(),
            Self::FullAlpha => "Full Alpha Channel".to_string(),
            Self::RgbParity => "RGB LSB Parity ((R^G^B) & 1)".to_string(),
            Self::ChannelDiffRg => "Channel Diff |R - G| x8".to_string(),
            Self::ChannelDiffRb => "Channel Diff |R - B| x8".to_string(),
            Self::ChannelDiffGb => "Channel Diff |G - B| x8".to_string(),
            Self::AlphaOnBlack => "Alpha Composited on Black".to_string(),
            Self::AlphaOnWhite => "Alpha Composited on White".to_string(),
            Self::NeighborXorDiff => "Horizontal Neighbor Diff x8".to_string(),
            Self::PvdHeatmap => "PVD Horizontal Edge Diff x6".to_string(),
            Self::BlockEntropyMap => "8x8 Block Shannon Entropy Map".to_string(),
            Self::RedBit(b) => format!("Red plane {b}"),
            Self::GreenBit(b) => format!("Green plane {b}"),
            Self::BlueBit(b) => format!("Blue plane {b}"),
            Self::AlphaBit(b) => format!("Alpha plane {b}"),
        }
    }

    pub fn slug(&self) -> String {
        match self {
            Self::Normal => "normal".to_string(),
            Self::Inverted => "inverted".to_string(),
            Self::RandomColorMap(_) => "random_map".to_string(),
            Self::Grayscale => "grayscale".to_string(),
            Self::FullRed => "red_full".to_string(),
            Self::FullGreen => "green_full".to_string(),
            Self::FullBlue => "blue_full".to_string(),
            Self::FullAlpha => "alpha_full".to_string(),
            Self::RgbParity => "rgb_parity".to_string(),
            Self::ChannelDiffRg => "diff_rg".to_string(),
            Self::ChannelDiffRb => "diff_rb".to_string(),
            Self::ChannelDiffGb => "diff_gb".to_string(),
            Self::AlphaOnBlack => "alpha_black".to_string(),
            Self::AlphaOnWhite => "alpha_white".to_string(),
            Self::NeighborXorDiff => "neighbor_diff".to_string(),
            Self::PvdHeatmap => "pvd_heatmap".to_string(),
            Self::BlockEntropyMap => "entropy_map".to_string(),
            Self::RedBit(b) => format!("red_{b}"),
            Self::GreenBit(b) => format!("green_{b}"),
            Self::BlueBit(b) => format!("blue_{b}"),
            Self::AlphaBit(b) => format!("alpha_{b}"),
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn render_plane(src: &RgbaImage, mode: PlaneMode) -> RgbaImage {
    let (w, h) = src.dimensions();
    let raw = src.as_raw();
    let mut out = vec![0u8; raw.len()];

    if mode == PlaneMode::PvdHeatmap {
        return render_pvd_heatmap(src);
    }
    if mode == PlaneMode::BlockEntropyMap {
        return render_block_entropy_heatmap(src);
    }
    if mode == PlaneMode::NeighborXorDiff {
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let px = &raw[idx..idx + 4];
                if x == 0 {
                    out[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
                } else {
                    let prev = &raw[idx - 4..idx];
                    out[idx] = px[0].abs_diff(prev[0]).saturating_mul(8);
                    out[idx + 1] = px[1].abs_diff(prev[1]).saturating_mul(8);
                    out[idx + 2] = px[2].abs_diff(prev[2]).saturating_mul(8);
                    out[idx + 3] = 255;
                }
            }
        }
        return RgbaImage::from_raw(w, h, out).expect("dimensions match buffer");
    }

    out.par_chunks_mut(4)
        .zip(raw.par_chunks(4))
        .for_each(|(dst, px)| {
            let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
            match mode {
                PlaneMode::Normal
                | PlaneMode::NeighborXorDiff
                | PlaneMode::PvdHeatmap
                | PlaneMode::BlockEntropyMap => {
                    dst.copy_from_slice(px);
                }
                PlaneMode::Inverted => {
                    dst[0] = !r;
                    dst[1] = !g;
                    dst[2] = !b;
                    dst[3] = 255;
                }
                PlaneMode::RandomColorMap(seed) => {
                    let key = ((r as u64) << 16) | ((g as u64) << 8) | (b as u64);
                    let h = splitmix64(key ^ seed);
                    dst[0] = (h & 0xFF) as u8;
                    dst[1] = ((h >> 8) & 0xFF) as u8;
                    dst[2] = ((h >> 16) & 0xFF) as u8;
                    dst[3] = 255;
                }
                PlaneMode::Grayscale => {
                    let y = ((r as u16 * 77 + g as u16 * 150 + b as u16 * 29) >> 8) as u8;
                    dst[0] = y;
                    dst[1] = y;
                    dst[2] = y;
                    dst[3] = 255;
                }
                PlaneMode::FullRed => {
                    dst[0] = r;
                    dst[1] = 0;
                    dst[2] = 0;
                    dst[3] = 255;
                }
                PlaneMode::FullGreen => {
                    dst[0] = 0;
                    dst[1] = g;
                    dst[2] = 0;
                    dst[3] = 255;
                }
                PlaneMode::FullBlue => {
                    dst[0] = 0;
                    dst[1] = 0;
                    dst[2] = b;
                    dst[3] = 255;
                }
                PlaneMode::FullAlpha => {
                    dst[0] = a;
                    dst[1] = a;
                    dst[2] = a;
                    dst[3] = 255;
                }
                PlaneMode::RgbParity => {
                    let v = if ((r ^ g ^ b) & 1) == 1 { 255 } else { 0 };
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::ChannelDiffRg => {
                    let v = r.abs_diff(g).saturating_mul(8);
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::ChannelDiffRb => {
                    let v = r.abs_diff(b).saturating_mul(8);
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::ChannelDiffGb => {
                    let v = g.abs_diff(b).saturating_mul(8);
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::AlphaOnBlack => {
                    let af = a as u16;
                    dst[0] = ((r as u16 * af) / 255) as u8;
                    dst[1] = ((g as u16 * af) / 255) as u8;
                    dst[2] = ((b as u16 * af) / 255) as u8;
                    dst[3] = 255;
                }
                PlaneMode::AlphaOnWhite => {
                    let af = a as u16;
                    let inv = 255 - af;
                    dst[0] = (((r as u16 * af) + (255 * inv)) / 255) as u8;
                    dst[1] = (((g as u16 * af) + (255 * inv)) / 255) as u8;
                    dst[2] = (((b as u16 * af) + (255 * inv)) / 255) as u8;
                    dst[3] = 255;
                }
                PlaneMode::RedBit(bit) => {
                    let v = if ((r >> bit) & 1) == 1 { 255 } else { 0 };
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::GreenBit(bit) => {
                    let v = if ((g >> bit) & 1) == 1 { 255 } else { 0 };
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::BlueBit(bit) => {
                    let v = if ((b >> bit) & 1) == 1 { 255 } else { 0 };
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
                PlaneMode::AlphaBit(bit) => {
                    let v = if ((a >> bit) & 1) == 1 { 255 } else { 0 };
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                    dst[3] = 255;
                }
            }
        });

    RgbaImage::from_raw(w, h, out).expect("dimensions match buffer")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombineOp {
    Xor,
    AbsDiff,
    Add,
    Sub,
    And,
    Or,
    BitDiffAmplified,
}

impl CombineOp {
    pub const ALL: [Self; 7] = [
        Self::Xor,
        Self::AbsDiff,
        Self::Add,
        Self::Sub,
        Self::And,
        Self::Or,
        Self::BitDiffAmplified,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Xor => "XOR (A ^ B)",
            Self::AbsDiff => "Abs Diff |A - B|",
            Self::Add => "Add (A + B mod 256)",
            Self::Sub => "Sub (A - B mod 256)",
            Self::And => "AND (A & B)",
            Self::Or => "OR (A | B)",
            Self::BitDiffAmplified => "Amplified Diff (Any diff -> White)",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "xor" => Some(Self::Xor),
            "absdiff" | "abs" | "diff" => Some(Self::AbsDiff),
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "amp" | "amplified" => Some(Self::BitDiffAmplified),
            _ => None,
        }
    }
}

pub fn combine_images(a: &RgbaImage, b: &RgbaImage, op: CombineOp) -> RgbaImage {
    let w = a.width().min(b.width());
    let h = a.height().min(b.height());
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y).0;
            let pb = b.get_pixel(x, y).0;
            let res = match op {
                CombineOp::Xor => [pa[0] ^ pb[0], pa[1] ^ pb[1], pa[2] ^ pb[2], 255],
                CombineOp::AbsDiff => [
                    pa[0].abs_diff(pb[0]),
                    pa[1].abs_diff(pb[1]),
                    pa[2].abs_diff(pb[2]),
                    255,
                ],
                CombineOp::Add => [
                    pa[0].wrapping_add(pb[0]),
                    pa[1].wrapping_add(pb[1]),
                    pa[2].wrapping_add(pb[2]),
                    255,
                ],
                CombineOp::Sub => [
                    pa[0].wrapping_sub(pb[0]),
                    pa[1].wrapping_sub(pb[1]),
                    pa[2].wrapping_sub(pb[2]),
                    255,
                ],
                CombineOp::And => [pa[0] & pb[0], pa[1] & pb[1], pa[2] & pb[2], 255],
                CombineOp::Or => [pa[0] | pb[0], pa[1] | pb[1], pa[2] | pb[2], 255],
                CombineOp::BitDiffAmplified => {
                    if pa[0] != pb[0] || pa[1] != pb[1] || pa[2] != pb[2] || pa[3] != pb[3] {
                        [255, 255, 255, 255]
                    } else {
                        [0, 0, 0, 255]
                    }
                }
            };
            out.put_pixel(x, y, Rgba(res));
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct LsbConfig {
    pub r_mask: u8,
    pub g_mask: u8,
    pub b_mask: u8,
    pub a_mask: u8,
    pub channel_order: [usize; 4], // indices into [R, G, B, A]
    pub msb_first_bits: bool,
    pub msb_first_bytes: bool,
    pub traversal: PixelTraversal,
    pub rgb_parity_mode: bool,
    pub max_bytes: usize,
}

impl Default for LsbConfig {
    fn default() -> Self {
        Self {
            r_mask: 0x01,
            g_mask: 0x01,
            b_mask: 0x01,
            a_mask: 0x00,
            channel_order: [0, 1, 2, 3],
            msb_first_bits: false,
            msb_first_bytes: true,
            traversal: PixelTraversal::RowMajor,
            rgb_parity_mode: false,
            max_bytes: 65_536,
        }
    }
}

pub fn extract_lsb_bytes(img: &RgbaImage, cfg: &LsbConfig) -> Vec<u8> {
    let (w, h) = img.dimensions();
    let masks = [cfg.r_mask, cfg.g_mask, cfg.b_mask, cfg.a_mask];
    let bits_per_pixel: usize = if cfg.rgb_parity_mode {
        1
    } else {
        masks.iter().map(|m| m.count_ones() as usize).sum()
    };
    if bits_per_pixel == 0 {
        return Vec::new();
    }
    let pixel_limit = ((cfg.max_bytes * 8) / bits_per_pixel).saturating_add(8);
    let coords = generate_traversal_coords(w, h, cfg.traversal, Some(pixel_limit));

    let mut out = Vec::new();
    let mut cur_byte: u8 = 0;
    let mut bit_idx: u8 = 0;

    let mut push_bit = |bit: u8| -> bool {
        if cfg.msb_first_bytes {
            cur_byte = (cur_byte << 1) | (bit & 1);
        } else {
            cur_byte |= (bit & 1) << bit_idx;
        }
        bit_idx += 1;
        if bit_idx == 8 {
            out.push(cur_byte);
            cur_byte = 0;
            bit_idx = 0;
            if out.len() >= cfg.max_bytes {
                return false;
            }
        }
        true
    };

    'pixels: for (x, y) in coords {
        let px = img.get_pixel(x, y).0;
        if cfg.rgb_parity_mode {
            let bit = (px[0] ^ px[1] ^ px[2]) & 1;
            if !push_bit(bit) {
                break 'pixels;
            }
            continue;
        }
        for &ch in &cfg.channel_order {
            let mask = masks[ch];
            if mask == 0 {
                continue;
            }
            let val = px[ch];
            if cfg.msb_first_bits {
                for b in (0..8).rev() {
                    if ((mask >> b) & 1) == 1 && !push_bit((val >> b) & 1) {
                        break 'pixels;
                    }
                }
            } else {
                for b in 0..8 {
                    if ((mask >> b) & 1) == 1 && !push_bit((val >> b) & 1) {
                        break 'pixels;
                    }
                }
            }
        }
    }

    out
}

pub fn extract_printable_runs(bytes: &[u8], min_len: usize) -> Vec<String> {
    let mut runs = Vec::new();
    let mut cur = String::new();
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) || b == b'\t' {
            cur.push(b as char);
        } else {
            if cur.len() >= min_len {
                runs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= min_len {
        runs.push(cur);
    }
    runs
}

fn decode_b64_bytes(s: &str) -> Option<Vec<u8>> {
    let bytes = s.trim_end_matches('=').as_bytes();
    if bytes.len() < 8 || s.len() % 4 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for &b in bytes {
        buf = (buf << 6) | val(b)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    if out.len() >= 4 && out.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        Some(out)
    } else {
        None
    }
}

fn try_decode_base64_candidate(run: &str) -> Option<String> {
    let candidate = run
        .split_once(':')
        .map(|(_, rhs)| rhs)
        .unwrap_or(run)
        .trim();
    if candidate.len() >= 8 {
        if let Some(dec) = decode_b64_bytes(candidate) {
            return Some(String::from_utf8_lossy(&dec).to_string());
        }
    }
    None
}

pub fn auto_scan_lsb(img: &RgbaImage) -> Vec<(String, Vec<String>)> {
    let presets = [
        ("RGB bit0 (row)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, max_bytes: 16384, ..Default::default() }),
        ("RGBA bit0 (row)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 1, max_bytes: 16384, ..Default::default() }),
        ("R bit0 (row)", LsbConfig { r_mask: 1, g_mask: 0, b_mask: 0, a_mask: 0, max_bytes: 16384, ..Default::default() }),
        ("G bit0 (row)", LsbConfig { r_mask: 0, g_mask: 1, b_mask: 0, a_mask: 0, max_bytes: 16384, ..Default::default() }),
        ("B bit0 (row)", LsbConfig { r_mask: 0, g_mask: 0, b_mask: 1, a_mask: 0, max_bytes: 16384, ..Default::default() }),
        ("A bit0 (row)", LsbConfig { r_mask: 0, g_mask: 0, b_mask: 0, a_mask: 1, max_bytes: 16384, ..Default::default() }),
        ("BGR bit0 (row)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, channel_order: [2, 1, 0, 3], max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (step=2)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::RowStep2, max_bytes: 16384, ..Default::default() }),
        ("BGR bit0 (step=2)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, channel_order: [2, 1, 0, 3], traversal: PixelTraversal::RowStep2, max_bytes: 16384, ..Default::default() }),
        ("R bit0 (step=2)", LsbConfig { r_mask: 1, g_mask: 0, b_mask: 0, a_mask: 0, traversal: PixelTraversal::RowStep2, max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (step=3)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::RowStep3, max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (col)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::ColumnMajor, max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (zigzag)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::ZigZag, max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (spiral)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::SpiralInward, max_bytes: 16384, ..Default::default() }),
        ("R bit0 (hilbert)", LsbConfig { r_mask: 1, g_mask: 0, b_mask: 0, a_mask: 0, traversal: PixelTraversal::HilbertCurve, max_bytes: 16384, ..Default::default() }),
        ("RGB bit0 (hilbert)", LsbConfig { r_mask: 1, g_mask: 1, b_mask: 1, a_mask: 0, traversal: PixelTraversal::HilbertCurve, max_bytes: 16384, ..Default::default() }),
        ("RGB Parity (R^G^B)&1", LsbConfig { rgb_parity_mode: true, max_bytes: 16384, ..Default::default() }),
    ];

    let mut hits = Vec::new();
    for (label, cfg) in presets {
        let data = extract_lsb_bytes(img, &cfg);
        let interesting = summarize_extracted_findings(&data);
        if !interesting.is_empty() {
            hits.push((label.to_string(), interesting));
        }
    }

    for (label, data) in auto_scan_pit_raw(img) {
        let mut interesting = summarize_extracted_findings(&data);
        if interesting.is_empty() {
            interesting.push(ascii_preview(&data[..data.len().min(200)]));
        }
        hits.push((label, interesting));
    }

    for (label, data) in auto_scan_emd(img) {
        let mut interesting = summarize_extracted_findings(&data);
        if interesting.is_empty() {
            interesting.push(ascii_preview(&data[..data.len().min(200)]));
        }
        hits.push((label, interesting));
    }

    for (label, data) in auto_scan_pvd(img) {
        let mut interesting = summarize_extracted_findings(&data);
        if interesting.is_empty() {
            interesting.push(ascii_preview(&data[..data.len().min(200)]));
        }
        hits.push((label, interesting));
    }
    hits
}

fn summarize_extracted_findings(data: &[u8]) -> Vec<String> {
    let mut interesting: Vec<String> = Vec::new();
    for s in extract_printable_runs(data, 6)
        .into_iter()
        .filter(|s| {
            let low = s.to_ascii_lowercase();
            low.contains("flag")
                || low.contains("ctf")
                || low.contains("http")
                || low.contains("pass")
                || low.contains("key")
                || s.chars().filter(|c| c.is_ascii_alphanumeric()).count() >= 6
        })
        .take(6)
    {
        if let Some(b64) = try_decode_base64_candidate(&s) {
            interesting.push(format!("{s}  ->  [Base64]: {b64}"));
        } else {
            interesting.push(s);
        }
    }

    // Also check embedded magic headers / zlib / flags and top single-byte XOR hit!
    for magic in scan_magic_signatures(data).into_iter().take(2) {
        interesting.push(format!("[MAGIC: {}] {} ({})", magic.kind, magic.details, magic.preview));
    }
    if let Some(xor_best) = bruteforce_single_byte_xor(data, 1).into_iter().next() {
        if xor_best.key[0] != 0 && xor_best.score >= 4500 {
            interesting.push(format!(
                "[XOR key 0x{:02X}] {}",
                xor_best.key[0], xor_best.preview
            ));
        }
    }
    interesting
}

/// Configuration for Adnan Gutub's Pixel Indicator Technique (PIT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PitConfig {
    pub indicator_channel: usize,
    pub ch01: usize,
    pub ch10: usize,
    pub ch11_first: usize,
    pub ch11_second: usize,
    pub bits_per_channel: u8,
    pub start_pixel: usize,
    pub msb_first_bits: bool,
    pub msb_first_bytes: bool,
    pub max_bytes: usize,
}

impl Default for PitConfig {
    fn default() -> Self {
        Self {
            indicator_channel: 1,
            ch01: 0,
            ch10: 2,
            ch11_first: 2,
            ch11_second: 0,
            bits_per_channel: 2,
            start_pixel: 0,
            msb_first_bits: true,
            msb_first_bytes: true,
            max_bytes: 16384,
        }
    }
}

/// Detects an explicit 64-bit big-endian payload bit-length stored across the
/// first 8 raw RGB bytes of row 0 (pixels `(0,0)`, `(0,1)`, `(0,2)[R,G]`), as used
/// by Gutub PIT / Root-Me PIT encoders when reserving row 0 for metadata.
pub fn detect_pit_row0_bitlen(img: &RgbaImage) -> Option<usize> {
    let (w, h) = img.dimensions();
    if w < 3 || h < 2 {
        return None;
    }
    let p0 = img.get_pixel(0, 0).0;
    let p1 = img.get_pixel(1, 0).0;
    let p2 = img.get_pixel(2, 0).0;
    let hdr = [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1]];
    let bits = u64::from_be_bytes(hdr);
    if bits < 24 || bits % 8 != 0 {
        return None;
    }
    let max_cap_bits = (w as u64) * ((h - 1) as u64) * 4;
    if bits <= max_cap_bits {
        Some((bits / 8) as usize)
    } else {
        None
    }
}

/// Extracts hidden payload bytes using Pixel Indicator Technique (PIT).
pub fn extract_pit_bytes(img: &RgbaImage, cfg: &PitConfig) -> Vec<u8> {
    let (w, h) = img.dimensions();
    let total_pixels = (w as usize).saturating_mul(h as usize);
    if cfg.start_pixel >= total_pixels || cfg.max_bytes == 0 {
        return Vec::new();
    }
    let bpc = cfg.bits_per_channel.clamp(1, 4);
    let mut out = Vec::with_capacity(cfg.max_bytes.min(65536));
    let mut cur_byte: u8 = 0;
    let mut bit_count: u8 = 0;

    let mut push_bit = |bit: u8, out: &mut Vec<u8>| -> bool {
        if cfg.msb_first_bytes {
            cur_byte = (cur_byte << 1) | (bit & 1);
        } else {
            cur_byte |= (bit & 1) << bit_count;
        }
        bit_count += 1;
        if bit_count == 8 {
            out.push(cur_byte);
            cur_byte = 0;
            bit_count = 0;
            return out.len() >= cfg.max_bytes;
        }
        false
    };

    for px_idx in cfg.start_pixel..total_pixels {
        let x = (px_idx % w as usize) as u32;
        let y = (px_idx / w as usize) as u32;
        let px = img.get_pixel(x, y).0;
        let ind = px[cfg.indicator_channel.min(2)] & 3;
        let (n_ch, chs) = match ind {
            0 => (0usize, [0usize, 0usize]),
            1 => (1, [cfg.ch01.min(2), 0]),
            2 => (1, [cfg.ch10.min(2), 0]),
            _ => (2, [cfg.ch11_first.min(2), cfg.ch11_second.min(2)]),
        };
        for &ch in &chs[..n_ch] {
            let val = px[ch];
            if cfg.msb_first_bits {
                for bit_i in (0..bpc).rev() {
                    if push_bit((val >> bit_i) & 1, &mut out) {
                        return out;
                    }
                }
            } else {
                for bit_i in 0..bpc {
                    if push_bit((val >> bit_i) & 1, &mut out) {
                        return out;
                    }
                }
            }
        }
    }
    out
}

fn score_pit_payload(data: &[u8], has_header: bool) -> i64 {
    if data.is_empty() {
        return 0;
    }
    let printable_cnt = data
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\t' | b'\r' | b'\n'))
        .count();
    let ratio_pct = (printable_cnt * 100) / data.len();
    let runs = extract_printable_runs(data, 6);
    let max_run = runs.iter().map(|r| r.len()).max().unwrap_or(0);
    let has_keyword = runs.iter().any(|r| {
        let low = r.to_ascii_lowercase();
        low.contains("flag")
            || low.contains("ctf{")
            || low.contains("rootme")
            || low.contains("password")
            || low.contains("secret")
    });
    let magic_at_0 = scan_magic_signatures(data)
        .into_iter()
        .any(|m| m.offset == 0);

    if has_header {
        if ratio_pct >= 80 || (ratio_pct >= 65 && (has_keyword || max_run >= 20)) || magic_at_0 {
            return 10_000 + (ratio_pct as i64) * 50 + (max_run as i64) * 2
                + if has_keyword { 5_000 } else { 0 }
                + if magic_at_0 { 4_000 } else { 0 };
        }
        return 0;
    }

    let has_coherent_text = runs.iter().any(|r| {
        let spaces = r.bytes().filter(|&b| b == b' ').count();
        let alnum = r.bytes().filter(|b| b.is_ascii_alphanumeric()).count();
        (r.len() >= 24 && spaces >= 2 && alnum * 10 >= r.len() * 6)
            || (r.len() >= 14 && {
                let low = r.to_ascii_lowercase();
                low.contains("flag") || low.contains("ctf") || low.contains("root")
            })
    });

    if has_keyword || has_coherent_text || magic_at_0 {
        return 2_000 + (max_run as i64) * 10
            + if has_keyword { 5_000 } else { 0 }
            + if magic_at_0 { 4_000 } else { 0 };
    }
    0
}

/// Automatically scans common Pixel Indicator Technique (PIT) configurations
/// (including Row-0 64-bit bit-length headers and headerless R/G/B indicator layouts).
pub fn auto_scan_pit_raw(img: &RgbaImage) -> Vec<(String, Vec<u8>)> {
    const CH_NAMES: [&str; 3] = ["R", "G", "B"];
    let w = img.width() as usize;
    let h = img.height() as usize;
    if w < 4 || h < 2 {
        return Vec::new();
    }

    let row0_len = detect_pit_row0_bitlen(img);
    let mut start_modes: Vec<(usize, usize, bool)> = Vec::new();
    if let Some(hdr_bytes) = row0_len {
        start_modes.push((w, hdr_bytes.min(524_288), true));
    }
    start_modes.push((0, 8192, false));
    if row0_len.is_none() {
        start_modes.push((w, 8192, false));
    }

    let mut ranked: Vec<(i64, String, Vec<u8>)> = Vec::new();
    for &(start_px, limit, has_header) in &start_modes {
        for bpc in [2u8, 1u8] {
            for ind in 0..3usize {
                let c1 = (ind + 1) % 3;
                let c2 = (ind + 2) % 3;
                let mappings = [
                    (c2, c1, c1, c2), // cyclic Gutub Table 1 (01=Ch2, 10=Ch1, 11=Ch1+Ch2)
                    (c1, c2, c1, c2),
                    (c1, c2, c2, c1),
                    (c2, c1, c2, c1),
                ];
                for &(ch01, ch10, ch11_1, ch11_2) in &mappings {
                    let probe_cfg = PitConfig {
                        indicator_channel: ind,
                        ch01,
                        ch10,
                        ch11_first: ch11_1,
                        ch11_second: ch11_2,
                        bits_per_channel: bpc,
                        start_pixel: start_px,
                        msb_first_bits: true,
                        msb_first_bytes: true,
                        max_bytes: limit.min(256),
                    };
                    let probe = extract_pit_bytes(img, &probe_cfg);
                    let probe_score = score_pit_payload(&probe, has_header);
                    if probe_score <= 0 {
                        continue;
                    }

                    let full_cfg = PitConfig {
                        max_bytes: limit,
                        ..probe_cfg
                    };
                    let full = if limit <= 256 {
                        probe
                    } else {
                        extract_pit_bytes(img, &full_cfg)
                    };
                    let full_score = score_pit_payload(&full, has_header);
                    if full_score > 0 {
                        let start_lbl = if start_px == w { "row1" } else { "px0" };
                        let hdr_lbl = if has_header {
                            format!(", hdr={} B", full.len())
                        } else {
                            String::new()
                        };
                        let label = format!(
                            "PIT (ind={}, {}b, {}, 01={}/10={}/11={}{}{})",
                            CH_NAMES[ind],
                            bpc,
                            start_lbl,
                            CH_NAMES[ch01],
                            CH_NAMES[ch10],
                            CH_NAMES[ch11_1],
                            CH_NAMES[ch11_2],
                            hdr_lbl
                        );
                        ranked.push((full_score, label, full));
                    }
                }
            }
        }
        // If we already found a strong header-exact PIT match, don't add weaker headerless probes.
        if has_header && !ranked.is_empty() {
            break;
        }
    }

    ranked.sort_by(|a, b| b.0.cmp(&a.0));
    if let Some(&(best_score, _, _)) = ranked.first() {
        // When an exact high-confidence PIT hit matches (>= 90% printable or magic/flag), drop weak noisy swaps.
        if best_score >= 14_500 {
            ranked.retain(|&(s, _, _)| s + 1000 >= best_score);
        }
    }
    ranked
        .into_iter()
        .take(2)
        .map(|(_, label, bytes)| (label, bytes))
        .collect()
}

pub struct FileAudit {
    pub format_name: String,
    pub width: u32,
    pub height: u32,
    pub file_size: usize,
    pub trailing_bytes: usize,
    pub trailing_preview: String,
    pub raw_bytes: Vec<u8>,
    pub png_report: Option<PngForensicsReport>,
    pub jpeg_report: Option<JpegForensicsReport>,
    pub gif_delays: Option<GifDelayAudit>,
    pub chi_square: Vec<ChannelChiSquare>,
    pub lsb_matching: Vec<LsbMatchingStat>,
    pub text_stego: Vec<TextStegoHit>,
}

pub fn load_image_frames(path: &Path) -> Result<(Vec<RgbaImage>, FileAudit), String> {
    let raw_bytes = std::fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    load_image_frames_from_bytes(raw_bytes)
}

pub fn load_image_frames_from_bytes(raw_bytes: Vec<u8>) -> Result<(Vec<RgbaImage>, FileAudit), String> {
    let format = image::guess_format(&raw_bytes).ok();
    let format_name = format
        .map(|f| format!("{f:?}"))
        .unwrap_or_else(|| "Unknown".to_string());

    let mut frames = Vec::new();
    if format == Some(ImageFormat::Gif) {
        if let Ok(decoder) = GifDecoder::new(Cursor::new(raw_bytes.as_slice())) {
            if let Ok(decoded) = decoder.into_frames().collect_frames() {
                frames = decoded.into_iter().map(|f| f.into_buffer()).collect();
            }
        }
    }

    if frames.is_empty() {
        let dyn_img: DynamicImage = image::load_from_memory(&raw_bytes)
            .map_err(|e| format!("Failed decoding image: {e}"))?;
        frames.push(dyn_img.to_rgba8());
    }

    let (width, height) = frames[0].dimensions();
    let (_, trailing_bytes, trailing_preview) = inspect_container(&raw_bytes);
    let png_report = analyze_png(&raw_bytes);
    let jpeg_report = analyze_jpeg(&raw_bytes);
    let gif_delays = audit_gif_delays(&raw_bytes);
    let chi_square = chi_square_lsb_report(&frames[0]);
    let lsb_matching = detect_lsb_matching_pm1(&frames[0]);
    let mut text_stego = Vec::new();
    if trailing_bytes > 0 {
        let tail = &raw_bytes[raw_bytes.len().saturating_sub(trailing_bytes)..];
        text_stego.extend(detect_text_stego(tail));
    }

    Ok((
        frames,
        FileAudit {
            format_name,
            width,
            height,
            file_size: raw_bytes.len(),
            trailing_bytes,
            trailing_preview,
            raw_bytes,
            png_report,
            jpeg_report,
            gif_delays,
            chi_square,
            lsb_matching,
            text_stego,
        },
    ))
}

fn inspect_container(raw: &[u8]) -> (Vec<String>, usize, String) {
    let mut chunks = Vec::new();
    let mut trailing_start: Option<usize> = None;

    // PNG inspection (8-byte magic + chunks until IEND)
    if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut pos = 8;
        while pos + 12 <= raw.len() {
            let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            let kind = String::from_utf8_lossy(&raw[pos + 4..pos + 8]).to_string();
            let data_start = pos + 8;
            let data_end = data_start.saturating_add(len);
            if data_end + 4 > raw.len() {
                break;
            }
            if matches!(kind.as_str(), "tEXt" | "zTXt" | "iTXt") {
                let preview = String::from_utf8_lossy(&raw[data_start..data_end.min(data_start + 120)])
                    .replace('\0', " = ");
                chunks.push(format!("{kind} ({len} B): {preview}"));
            } else {
                chunks.push(format!("{kind} ({len} B)"));
            }
            pos = data_end + 4;
            if kind == "IEND" {
                trailing_start = Some(pos);
                break;
            }
        }
    } else if raw.starts_with(b"\xFF\xD8") {
        // Scan for JPEG EOI marker (FF D9) from end
        if let Some(idx) = raw.windows(2).rposition(|w| w == b"\xFF\xD9") {
            trailing_start = Some(idx + 2);
        }
    }

    if let Some(start) = trailing_start {
        if start < raw.len() {
            let extra = &raw[start..];
            let preview_slice = &extra[..extra.len().min(120)];
            let preview = String::from_utf8_lossy(preview_slice)
                .chars()
                .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { '.' })
                .collect();
            return (chunks, extra.len(), preview);
        }
    }

    (chunks, 0, String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_plane_and_lsb_roundtrip() {
        let mut img = RgbaImage::from_pixel(32, 8, Rgba([100, 150, 200, 255]));
        // Embed "flag{rust_steg}" into Red bit 0 (row-major, MSB byte order)
        let secret = b"flag{rust_steg}";
        let mut bit_pos = 0usize;
        for y in 0..8 {
            for x in 0..32 {
                let byte_idx = bit_pos / 8;
                if byte_idx >= secret.len() {
                    break;
                }
                let bit = (secret[byte_idx] >> (7 - (bit_pos % 8))) & 1;
                let mut px = img.get_pixel(x, y).0;
                px[0] = (px[0] & !1) | bit;
                img.put_pixel(x, y, Rgba(px));
                bit_pos += 1;
            }
        }

        let plane = render_plane(&img, PlaneMode::RedBit(0));
        assert_eq!(plane.dimensions(), (32, 8));

        let hits = auto_scan_lsb(&img);
        assert!(
            hits.iter()
                .any(|(_, runs)| runs.iter().any(|r| r.contains("flag{rust_steg}"))),
            "expected flag in auto_scan_lsb hits: {hits:?}"
        );
    }

    #[test]
    fn combine_xor_reveals_difference() {
        let a = RgbaImage::from_pixel(4, 4, Rgba([10, 20, 30, 255]));
        let mut b = a.clone();
        b.put_pixel(2, 1, Rgba([10 ^ 0xFF, 20, 30, 255]));
        let x = combine_images(&a, &b, CombineOp::Xor);
        assert_eq!(x.get_pixel(0, 0).0, [0, 0, 0, 255]);
        assert_eq!(x.get_pixel(2, 1).0, [255, 0, 0, 255]);
    }

    #[test]
    fn strided_step2_and_base64_autoscan() {
        let mut img = RgbaImage::from_pixel(128, 4, Rgba([255, 255, 255, 255]));
        let payload = b"16:TFdmMDdyc01iaUE2\0";
        let mut bit_idx = 0usize;
        for px_idx in (0..128 * 4).step_by(2) {
            let x = (px_idx % 128) as u32;
            let y = (px_idx / 128) as u32;
            let mut px = img.get_pixel(x, y).0;
            for ch in 0..3 {
                let byte_pos = bit_idx / 8;
                if byte_pos >= payload.len() {
                    break;
                }
                let bit = (payload[byte_pos] >> (7 - (bit_idx % 8))) & 1;
                px[ch] = (px[ch] & !1) | bit;
                bit_idx += 1;
            }
            img.put_pixel(x, y, Rgba(px));
        }
        let hits = auto_scan_lsb(&img);
        assert!(
            hits.iter().any(|(lbl, runs)| {
                lbl == "RGB bit0 (step=2)" && runs.iter().any(|r| r.contains("LWf07rsMbiA6"))
            }),
            "expected step=2 Base64 decode hit in: {hits:?}"
        );
    }

    #[test]
    fn pit_gutub_row0_header_auto_scan() {
        // Construct an image large enough for a Gutub PIT payload starting at row 1 (y = 1)
        let mut img = RgbaImage::from_pixel(128, 6, Rgba([120, 121, 122, 255]));
        let secret = b"The flag for this challenge is : \"PiTiSAls0aSteg4n0gr4ph1eM3thod\" (PIT test payload)!";
        let bit_len = (secret.len() * 8) as u64;
        let hdr = bit_len.to_be_bytes();
        img.put_pixel(0, 0, Rgba([hdr[0], hdr[1], hdr[2], 255]));
        img.put_pixel(1, 0, Rgba([hdr[3], hdr[4], hdr[5], 255]));
        img.put_pixel(2, 0, Rgba([hdr[6], hdr[7], 218, 255]));

        // Encode secret bits using Green indicator (00=none, 01=R, 10=B, 11=B then R), 2b per channel.
        let mut bits = Vec::with_capacity(secret.len() * 8);
        for &b in secret {
            for k in (0..8).rev() {
                bits.push((b >> k) & 1);
            }
        }
        let mut bi = 0usize;
        let mut px_i = 0usize;
        for y in 1..6u32 {
            for x in 0..128u32 {
                if bi >= bits.len() {
                    break;
                }
                let g_ind = ((px_i % 3) + 1) as u8; // cycles 1, 2, 3
                let mut px = img.get_pixel(x, y).0;
                px[1] = (px[1] & !3) | g_ind;
                let mut write_2b = |ch: usize| {
                    if bi + 1 < bits.len() {
                        let v2 = (bits[bi] << 1) | bits[bi + 1];
                        px[ch] = (px[ch] & !3) | v2;
                        bi += 2;
                    }
                };
                match g_ind {
                    1 => write_2b(0),
                    2 => write_2b(2),
                    3 => {
                        write_2b(2);
                        write_2b(0);
                    }
                    _ => {}
                }
                img.put_pixel(x, y, Rgba(px));
                px_i += 1;
            }
        }

        let hits = auto_scan_lsb(&img);
        assert!(
            hits.iter().any(|(lbl, runs)| {
                lbl.starts_with("PIT (") && runs.iter().any(|r| r.contains("PiTiSAls0aSteg4n0gr4ph1eM3thod"))
            }),
            "expected PIT auto_scan_lsb hit: {hits:?}"
        );
    }
}

