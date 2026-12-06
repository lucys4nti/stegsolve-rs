use crate::crypto_carve::scan_magic_signatures;
use crate::engine::extract_printable_runs;

const ZIGZAG_TO_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Debug, Clone)]
pub struct DctBlock {
    pub comp_idx: usize,
    pub coeffs_zz: [i16; 64],
}

#[derive(Debug, Clone)]
pub struct JpegDctDump {
    pub width: u16,
    pub height: u16,
    pub blocks: Vec<DctBlock>,
}

#[derive(Debug, Clone)]
pub struct JpegDctStats {
    pub total_blocks: usize,
    pub nonzero_ac_count: usize,
    pub abs1_count: usize,
    pub abs2_count: usize,
    pub f5_shrinkage_ratio: f64,
    pub jsteg_pov_ratio: f64,
    pub ac_hist_neg4_pos4: [usize; 9],
    pub verdict: String,
    pub auto_hits: Vec<String>,
}

#[derive(Clone, Default)]
struct HuffTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    huff_val: Vec<u8>,
    ready: bool,
}

impl HuffTable {
    fn build(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut t = Self {
            min_code: [0; 17],
            max_code: [-1; 17],
            val_ptr: [0; 17],
            huff_val: vals.to_vec(),
            ready: true,
        };
        let mut code: i32 = 0;
        let mut val_idx = 0usize;
        for l in 1..=16 {
            let cnt = bits[l - 1] as usize;
            if cnt == 0 {
                t.max_code[l] = -1;
            } else {
                t.val_ptr[l] = val_idx;
                t.min_code[l] = code;
                val_idx += cnt;
                code += cnt as i32;
                t.max_code[l] = code - 1;
            }
            code <<= 1;
        }
        t
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
    eof: bool,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_cnt: 0,
            eof: false,
        }
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        if self.pos >= self.data.len() {
            self.eof = true;
            return None;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                self.eof = true;
                return None;
            }
            let next = self.data[self.pos];
            self.pos += 1;
            if next == 0x00 {
                return Some(0xFF);
            }
            // Marker encountered (e.g. EOI 0xD9 or RSTn)
            self.pos -= 2;
            self.eof = true;
            return None;
        }
        Some(b)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_cnt == 0 {
            let b = self.next_byte()?;
            self.bit_buf = b as u32;
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Some((self.bit_buf >> self.bit_cnt) & 1)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<i32> {
        let mut v = 0i32;
        for _ in 0..n {
            let b = self.read_bit()? as i32;
            v = (v << 1) | b;
        }
        Some(v)
    }

    #[inline]
    fn decode_huff(&mut self, tbl: &HuffTable) -> Option<u8> {
        if !tbl.ready {
            return None;
        }
        let mut code: i32 = 0;
        for len in 1..=16 {
            let bit = self.read_bit()? as i32;
            code = (code << 1) | bit;
            if code <= tbl.max_code[len] {
                let idx = tbl.val_ptr[len] + (code - tbl.min_code[len]) as usize;
                return tbl.huff_val.get(idx).copied();
            }
        }
        None
    }

    fn consume_restart_marker(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        self.eof = false;
        while self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF {
            let m = self.data[self.pos + 1];
            if (0xD0..=0xD7).contains(&m) {
                self.pos += 2;
                return;
            } else if m == 0xFF {
                self.pos += 1;
            } else {
                break;
            }
        }
    }
}

#[inline]
fn extend_sign(v: i32, bits: u8) -> i16 {
    if bits == 0 {
        return 0;
    }
    let vt = 1i32 << (bits - 1);
    if v < vt {
        (v - ((1i32 << bits) - 1)) as i16
    } else {
        v as i16
    }
}

#[derive(Clone, Copy)]
struct CompSpec {
    id: u8,
    h_samp: u8,
    v_samp: u8,
}

/// Pure-Rust Baseline Sequential JPEG (`SOF0`) Huffman + ZigZag DCT coefficient decoder.
pub fn decode_jpeg_dct_coefficients(raw: &[u8]) -> Result<JpegDctDump, String> {
    if !raw.starts_with(b"\xFF\xD8") {
        return Err("Not a JPEG image (missing FF D8)".to_string());
    }

    let mut dc_tables = [HuffTable::default(), HuffTable::default(), HuffTable::default(), HuffTable::default()];
    let mut ac_tables = [HuffTable::default(), HuffTable::default(), HuffTable::default(), HuffTable::default()];
    let mut width = 0u16;
    let mut height = 0u16;
    let mut comps: Vec<CompSpec> = Vec::new();
    let mut restart_interval = 0u16;
    let mut sos_specs: Vec<(usize, usize, usize)> = Vec::new(); // (comp_idx, dc_id, ac_id)
    let mut scan_start: Option<usize> = None;

    let mut pos = 2usize;
    while pos + 1 < raw.len() {
        if raw[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos + 1 < raw.len() && raw[pos + 1] == 0xFF {
            pos += 1;
        }
        if pos + 1 >= raw.len() {
            break;
        }
        let code = raw[pos + 1];
        if code == 0xD8 || code == 0x00 || (0xD0..=0xD7).contains(&code) {
            pos += 2;
            continue;
        }
        if code == 0xD9 {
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

        match code {
            0xC0 => {
                if payload.len() >= 6 {
                    height = u16::from_be_bytes([payload[1], payload[2]]);
                    width = u16::from_be_bytes([payload[3], payload[4]]);
                    let nf = payload[5] as usize;
                    comps.clear();
                    for c in 0..nf {
                        let base = 6 + c * 3;
                        if base + 2 < payload.len() {
                            let hv = payload[base + 1];
                            comps.push(CompSpec {
                                id: payload[base],
                                h_samp: (hv >> 4).max(1),
                                v_samp: (hv & 0x0F).max(1),
                            });
                        }
                    }
                }
            }
            0xC2 => {
                return Err("Progressive JPEG (SOF2) multi-scan DCT decoding is not supported yet; baseline SOF0 required".to_string());
            }
            0xC4 => {
                let mut t = 0usize;
                while t + 17 <= payload.len() {
                    let info = payload[t];
                    let tc = (info >> 4) & 1;
                    let th = (info & 0x0F) as usize;
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&payload[t + 1..t + 17]);
                    let sym_cnt: usize = bits.iter().map(|&b| b as usize).sum();
                    t += 17;
                    if t + sym_cnt > payload.len() {
                        break;
                    }
                    let vals = &payload[t..t + sym_cnt];
                    t += sym_cnt;
                    if th < 4 {
                        let tbl = HuffTable::build(&bits, vals);
                        if tc == 0 {
                            dc_tables[th] = tbl;
                        } else {
                            ac_tables[th] = tbl;
                        }
                    }
                }
            }
            0xDD if payload.len() >= 2 => {
                restart_interval = u16::from_be_bytes([payload[0], payload[1]]);
            }
            0xDA => {
                if !payload.is_empty() {
                    let ns = payload[0] as usize;
                    for c in 0..ns {
                        let base = 1 + c * 2;
                        if base + 1 < payload.len() {
                            let cs = payload[base];
                            let td_ta = payload[base + 1];
                            if let Some(cidx) = comps.iter().position(|sp| sp.id == cs) {
                                sos_specs.push((
                                    cidx,
                                    ((td_ta >> 4) & 0x0F) as usize,
                                    (td_ta & 0x0F) as usize,
                                ));
                            }
                        }
                    }
                }
                scan_start = Some(pos + 2 + seg_len);
                break;
            }
            _ => {}
        }
        pos += 2 + seg_len;
    }

    let scan_off = scan_start.ok_or("No SOS scan marker found in JPEG")?;
    if width == 0 || height == 0 || comps.is_empty() || sos_specs.is_empty() {
        return Err("Missing SOF0 dimensions or components in JPEG".to_string());
    }

    let max_h = comps.iter().map(|c| c.h_samp as usize).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp as usize).max().unwrap_or(1);
    let mcu_cols = (width as usize + max_h * 8 - 1) / (max_h * 8);
    let mcu_rows = (height as usize + max_v * 8 - 1) / (max_v * 8);
    let total_mcus = mcu_cols * mcu_rows;

    let mut br = JpegBitReader::new(raw, scan_off);
    let mut prev_dc = vec![0i16; comps.len()];
    let mut blocks = Vec::with_capacity(total_mcus * sos_specs.len());

    for mcu in 0..total_mcus {
        if restart_interval > 0 && mcu > 0 && (mcu % restart_interval as usize) == 0 {
            br.consume_restart_marker();
            prev_dc.fill(0);
        }

        for &(cidx, dc_id, ac_id) in &sos_specs {
            let n_blocks = if sos_specs.len() == 1 {
                1usize
            } else {
                (comps[cidx].h_samp as usize) * (comps[cidx].v_samp as usize)
            };
            let dc_tbl = &dc_tables[dc_id.min(3)];
            let ac_tbl = &ac_tables[ac_id.min(3)];

            for _ in 0..n_blocks {
                let mut zz = [0i16; 64];
                let Some(ssss) = br.decode_huff(dc_tbl) else {
                    return Ok(JpegDctDump { width, height, blocks });
                };
                let ssss = ssss & 0x0F;
                let diff = if ssss > 0 {
                    let Some(v) = br.read_bits(ssss) else {
                        return Ok(JpegDctDump { width, height, blocks });
                    };
                    extend_sign(v, ssss)
                } else {
                    0
                };
                let dc = prev_dc[cidx].wrapping_add(diff);
                prev_dc[cidx] = dc;
                zz[0] = dc;

                let mut k = 1usize;
                while k < 64 {
                    let Some(rs) = br.decode_huff(ac_tbl) else {
                        break;
                    };
                    if rs == 0x00 {
                        break; // EOB
                    }
                    let run = (rs >> 4) as usize;
                    let size = rs & 0x0F;
                    if rs == 0xF0 {
                        k += 16;
                        continue;
                    }
                    k += run;
                    if k >= 64 {
                        break;
                    }
                    let val = if size > 0 {
                        let Some(bits) = br.read_bits(size) else {
                            break;
                        };
                        extend_sign(bits, size)
                    } else {
                        0
                    };
                    zz[k] = val;
                    k += 1;
                }

                blocks.push(DctBlock {
                    comp_idx: cidx,
                    coeffs_zz: zz,
                });
            }
        }
    }

    Ok(JpegDctDump {
        width,
        height,
        blocks,
    })
}

fn pack_bits(bits: &[u8], msb_first: bool, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((bits.len() / 8).min(max_bytes));
    for chunk in bits.chunks_exact(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            if msb_first {
                b = (b << 1) | (bit & 1);
            } else {
                b |= (bit & 1) << i;
            }
        }
        out.push(b);
        if out.len() >= max_bytes {
            break;
        }
    }
    out
}

/// Extract LSBs from non-zero quantized AC DCT coefficients (`JSteg`-style: skips `0`, optionally skips `±1`).
pub fn extract_jsteg_ac_lsb(
    dump: &JpegDctDump,
    skip_pm1: bool,
    msb_first_bytes: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let mut bits = Vec::with_capacity(max_bytes * 8);
    'outer: for blk in &dump.blocks {
        for &c in &blk.coeffs_zz[1..] {
            if c == 0 || (skip_pm1 && (c == 1 || c == -1)) {
                continue;
            }
            bits.push((c & 1) as u8);
            if bits.len() >= max_bytes * 8 {
                break 'outer;
            }
        }
    }
    pack_bits(&bits, msb_first_bytes, max_bytes)
}

/// Extract LSB (`coef & 1`) from a specific `(row, col)` spatial coordinate across all 8x8 DCT blocks of `comp`.
pub fn extract_dct_coord_lsb(
    dump: &JpegDctDump,
    comp_idx: usize,
    row: usize,
    col: usize,
    msb_first_bytes: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let target_pos = (row.min(7) * 8) + col.min(7);
    let zz_idx = ZIGZAG_TO_8X8
        .iter()
        .position(|&p| p == target_pos)
        .unwrap_or(0);
    let mut bits = Vec::with_capacity(max_bytes * 8);
    for blk in &dump.blocks {
        if blk.comp_idx != comp_idx {
            continue;
        }
        bits.push((blk.coeffs_zz[zz_idx] & 1) as u8);
        if bits.len() >= max_bytes * 8 {
            break;
        }
    }
    pack_bits(&bits, msb_first_bytes, max_bytes)
}

/// Inspect JPEG DCT coefficient distributions for JSteg PoV equalization, F5 shrinkage anomalies, & embedded flags.
pub fn analyze_jpeg_dct(dump: &JpegDctDump) -> JpegDctStats {
    let mut hist = [0usize; 9]; // -4..=+4
    let mut nonzero_ac = 0usize;
    let mut pos_hist = [0usize; 64];

    for blk in &dump.blocks {
        for &c in &blk.coeffs_zz[1..] {
            if c != 0 {
                nonzero_ac += 1;
            }
            if (-4..=4).contains(&c) {
                hist[(c + 4) as usize] += 1;
            }
            let ac_abs = c.unsigned_abs() as usize;
            if ac_abs < 64 {
                pos_hist[ac_abs] += 1;
            }
        }
    }

    let abs1 = hist[3] + hist[5];
    let abs2 = hist[2] + hist[6];
    let f5_shrinkage_ratio = abs1 as f64 / abs2.max(1) as f64;

    // JSteg Pair-of-Values equalization check for positive AC pairs (2,3), (4,5), ..., (14,15)
    let mut pov_diff_sum = 0.0_f64;
    let mut pov_total = 0.0_f64;
    for k in (2..16).step_by(2) {
        let a = pos_hist[k] as f64;
        let b = pos_hist[k + 1] as f64;
        if a + b >= 10.0 {
            pov_diff_sum += (a - b).abs();
            pov_total += a + b;
        }
    }
    let jsteg_pov_ratio = if pov_total > 0.0 {
        pov_diff_sum / pov_total
    } else {
        1.0
    };

    let mut auto_hits = Vec::new();
    for (label, skip_pm1, msb) in [
        ("JSteg AC (skip 0/+-1, MSB)", true, true),
        ("JSteg AC (skip 0, MSB)", false, true),
        ("JSteg AC (skip 0/+-1, LSB)", true, false),
        ("JSteg AC (skip 0, LSB)", false, false),
    ] {
        let bytes = extract_jsteg_ac_lsb(dump, skip_pm1, msb, 16384);
        for m in scan_magic_signatures(&bytes).into_iter().take(2) {
            auto_hits.push(format!("[{label} {}] {}: {}", m.kind, m.details, m.preview));
        }
        for run in extract_printable_runs(&bytes, 6).into_iter().take(3) {
            let low = run.to_ascii_lowercase();
            if low.contains("flag") || low.contains("ctf") || run.len() >= 10 {
                auto_hits.push(format!("[{label}] {run}"));
            }
        }
    }
    // Check high-frequency corner block[7][7] & [1][0] / [0][1] on Y component (comp 0)
    for (u, v) in [(7, 7), (0, 1), (1, 0), (3, 3)] {
        let bytes = extract_dct_coord_lsb(dump, 0, u, v, true, 4096);
        for m in scan_magic_signatures(&bytes).into_iter().take(2) {
            auto_hits.push(format!("[DCT Y({u},{v}) {}] {}: {}", m.kind, m.details, m.preview));
        }
        for run in extract_printable_runs(&bytes, 6).into_iter().take(2) {
            if run.to_ascii_lowercase().contains("flag") || run.to_ascii_lowercase().contains("ctf") {
                auto_hits.push(format!("[DCT Y({u},{v})] {run}"));
            }
        }
    }

    let verdict = if !auto_hits.is_empty() {
        "PAYLOAD FOUND IN DCT COEFFICIENTS!"
    } else if jsteg_pov_ratio < 0.08 && nonzero_ac > 200 {
        "SUSPICIOUS: JSteg-style PoV AC pairs closely equalized"
    } else if f5_shrinkage_ratio > 4.5 && abs1 > 500 {
        "SUSPICIOUS: High |AC|=1 vs |AC|=2 shrinkage spike (possible F5)"
    } else {
        "Normal AC DCT histogram"
    }
    .to_string();

    JpegDctStats {
        total_blocks: dump.blocks.len(),
        nonzero_ac_count: nonzero_ac,
        abs1_count: abs1,
        abs2_count: abs2,
        f5_shrinkage_ratio,
        jsteg_pov_ratio,
        ac_hist_neg4_pos4: hist,
        verdict,
        auto_hits,
    }
}

pub fn decode_and_audit_jpeg_dct(raw: &[u8]) -> Result<(JpegDctDump, JpegDctStats), String> {
    let dump = decode_jpeg_dct_coefficients(raw)?;
    let stats = analyze_jpeg_dct(&dump);
    Ok((dump, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid Baseline SOF0 JPEG containing quantized DCT blocks with a hidden JSteg flag!
    fn make_synthetic_jsteg_jpeg(secret: &[u8]) -> Vec<u8> {
        let mut bits = Vec::new();
        for &b in secret {
            for i in (0..8).rev() {
                bits.push((b >> i) & 1);
            }
        }
        // Build enough 8x8 blocks (30 blocks * 6 non-zero AC = 180 bits capacity)
        let n_blocks = (bits.len() / 6) + 2;
        let width = (n_blocks * 8) as u16;
        let height = 8u16;

        // Trivial canonical Huffman tables for DC & AC (4-bit lengths / fixed simple codes):
        // DC table 0: len 1 => sym 0 (code '0'); len 2 => sym 2 ('10') -> ssss=0 or ssss=2
        // Actually even simpler: DC uses sym 0 (1-bit '0' = diff 0)!
        // AC table 0: 1-bit '0' -> EOB (0x00), 2-bit '10' -> sym 0x02 (run=0, size=2 -> coeffs in {-3,-2,2,3})!
        let mut dc_bits = [0u8; 16];
        dc_bits[0] = 1; // 1 code of len 1: sym 0
        let dc_vals = [0u8];

        let mut ac_bits = [0u8; 16];
        ac_bits[0] = 1; // len 1: '0' -> sym 0x00 (EOB)
        ac_bits[1] = 1; // len 2: '10' -> sym 0x02 (run=0, size=2)
        let ac_vals = [0x00u8, 0x02];

        // Encode bitstream
        let mut scan_bytes = Vec::new();
        let mut cur_byte = 0u8;
        let mut bit_cnt = 0u8;
        let mut push_bit = |bit: u8| {
            cur_byte = (cur_byte << 1) | (bit & 1);
            bit_cnt += 1;
            if bit_cnt == 8 {
                scan_bytes.push(cur_byte);
                if cur_byte == 0xFF {
                    scan_bytes.push(0x00); // JPEG byte-stuffing
                }
                cur_byte = 0;
                bit_cnt = 0;
            }
        };

        let mut bi = 0usize;
        for _ in 0..n_blocks {
            // DC = 0 => huff '0'
            push_bit(0);
            // 6 non-zero AC coefficients per block (values 2 or 3 carry LSB!)
            for _ in 0..6 {
                let target_lsb = if bi < bits.len() { bits[bi] } else { 0 };
                bi += 1;
                // Huffman sym 0x02 = '1','0' (run=0, size=2)
                push_bit(1);
                push_bit(0);
                // size=2 positive value: 2 ('10', LSB=0) or 3 ('11', LSB=1)
                push_bit(1);
                push_bit(target_lsb);
            }
            // EOB = '0'
            push_bit(0);
        }
        if bit_cnt > 0 {
            cur_byte <<= 8 - bit_cnt;
            scan_bytes.push(cur_byte);
        }

        let mut jpg = vec![0xFF, 0xD8];
        // SOF0: 1 component (Y), width x height
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8]);
        jpg.extend_from_slice(&height.to_be_bytes());
        jpg.extend_from_slice(&width.to_be_bytes());
        jpg.extend_from_slice(&[1, 1, 0x11, 0]);
        // DHT DC 0
        jpg.extend_from_slice(&[0xFF, 0xC4]);
        jpg.extend_from_slice(&((19 + dc_vals.len()) as u16).to_be_bytes());
        jpg.push(0x00);
        jpg.extend_from_slice(&dc_bits);
        jpg.extend_from_slice(&dc_vals);
        // DHT AC 0
        jpg.extend_from_slice(&[0xFF, 0xC4]);
        jpg.extend_from_slice(&((19 + ac_vals.len()) as u16).to_be_bytes());
        jpg.push(0x10);
        jpg.extend_from_slice(&ac_bits);
        jpg.extend_from_slice(&ac_vals);
        // SOS
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 63, 0x00]);
        jpg.extend_from_slice(&scan_bytes);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn jpeg_dct_huffman_decoder_recovers_jsteg_flag() {
        let jpg = make_synthetic_jsteg_jpeg(b"flag{jpeg_dct_jsteg_rust}\x00");
        let (dump, stats) = decode_and_audit_jpeg_dct(&jpg).unwrap();
        assert!(dump.blocks.len() >= 30);
        let extracted = extract_jsteg_ac_lsb(&dump, true, true, 64);
        assert!(extracted.starts_with(b"flag{jpeg_dct_jsteg_rust}"));
        assert!(
            stats
                .auto_hits
                .iter()
                .any(|h| h.contains("flag{jpeg_dct_jsteg_rust}"))
        );
    }
}
