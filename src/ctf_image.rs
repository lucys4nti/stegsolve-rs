use image::{Rgba, RgbaImage};

/// Minimal bit-exact Python 3 `random.Random(seed: u64)` (MT19937 + init_by_array + _randbelow_with_getrandbits).
#[derive(Clone)]
pub struct PyMt19937 {
    mt: [u32; 624],
    index: usize,
}

impl PyMt19937 {
    pub fn seed_u64(seed: u64) -> Self {
        let mut s = Self {
            mt: [0u32; 624],
            index: 624,
        };
        let mut key = Vec::new();
        let mut v = seed;
        if v == 0 {
            key.push(0);
        } else {
            while v > 0 {
                key.push((v & 0xFFFF_FFFF) as u32);
                v >>= 32;
            }
        }
        s.init_by_array(&key);
        s
    }

    /// Exact CPython 3.x `random.seed(str)` / `random.seed(bytes)`: `a = int.from_bytes(a + sha512(a).digest(), 'big')`.
    pub fn seed_str(s: &str) -> Self {
        Self::seed_bytes(s.as_bytes())
    }

    pub fn seed_bytes(bytes: &[u8]) -> Self {
        let digest = sha512_digest(bytes);
        let mut combined = Vec::with_capacity(bytes.len() + 64 + 4);
        let rem = (bytes.len() + 64) % 4;
        if rem != 0 {
            combined.resize(4 - rem, 0);
        }
        combined.extend_from_slice(bytes);
        combined.extend_from_slice(&digest);

        let mut key: Vec<u32> = combined
            .chunks_exact(4)
            .rev()
            .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        while key.len() > 1 && key.last() == Some(&0) {
            key.pop();
        }
        if key.is_empty() {
            key.push(0);
        }

        let mut s = Self {
            mt: [0u32; 624],
            index: 624,
        };
        s.init_by_array(&key);
        s
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for mti in 1..624 {
            let prev = self.mt[mti - 1];
            self.mt[mti] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(mti as u32);
        }
        self.index = 624;
    }

    fn init_by_array(&mut self, init_key: &[u32]) {
        self.init_genrand(19650218);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = 624usize.max(init_key.len());
        while k > 0 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..623 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
        }
        self.mt[0] = 0x8000_0000;
    }

    pub fn next_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0, 0x9908_B0DF];
        if self.index >= 624 {
            for kk in 0..(624 - 397) {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] = self.mt[kk + 397] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            for kk in (624 - 397)..623 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] = self.mt[kk + 397 - 624] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            let y = (self.mt[623] & 0x8000_0000) | (self.mt[0] & 0x7FFF_FFFF);
            self.mt[623] = self.mt[396] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    /// Equivalent to Python's `_randbelow_with_getrandbits(n)` for `0 < n <= u32::MAX`.
    pub fn randbelow(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let k = (usize::BITS - n.leading_zeros()) as u32;
        loop {
            let r = if k <= 32 {
                (self.next_u32() >> (32 - k)) as usize
            } else {
                // Python packs getrandbits(>32) as little-endian 32-bit chunks, top chunk masked
                let lo = self.next_u32() as u64;
                let hi = (self.next_u32() >> (64 - k)) as u64;
                ((hi << 32) | lo) as usize
            };
            if r < n {
                return r;
            }
        }
    }

    /// Equivalent to Python `random.shuffle(0..len)` (Fisher-Yates from end to start).
    pub fn python_shuffle_indices(&mut self, len: usize) -> Vec<usize> {
        let mut arr: Vec<usize> = (0..len).collect();
        for i in (1..len).rev() {
            let j = self.randbelow(i + 1);
            arr.swap(i, j);
        }
        arr
    }
}

/// Convert Hilbert distance `d` on an `n x n` power-of-two grid to `(x, y)`.
#[inline]
pub fn hilbert_d2xy(n: u32, mut d: u32) -> (u32, u32) {
    let mut x = 0u32;
    let mut y = 0u32;
    let mut s = 1u32;
    while s < n {
        let rx = 1 & (d / 2);
        let ry = 1 & (d ^ rx);
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        d /= 4;
        s *= 2;
    }
    (x, y)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelTraversal {
    RowMajor,
    RowStep2,
    RowStep3,
    RowStep4,
    ColumnMajor,
    ZigZag,
    SpiralInward,
    HilbertCurve,
    PyRandomShuffle(u64),
    SplitMixShuffle(u64),
}

impl PixelTraversal {
    pub fn label(&self) -> String {
        match self {
            Self::RowMajor => "Row-Major (Top->Bottom)".to_string(),
            Self::RowStep2 => "Row-Major Stride 2 (Every 2nd Pixel)".to_string(),
            Self::RowStep3 => "Row-Major Stride 3 (Every 3rd Pixel)".to_string(),
            Self::RowStep4 => "Row-Major Stride 4 (Every 4th Pixel)".to_string(),
            Self::ColumnMajor => "Column-Major (Left->Right)".to_string(),
            Self::ZigZag => "Serpentine ZigZag (L->R, R->L)".to_string(),
            Self::SpiralInward => "Clockwise Inward Spiral".to_string(),
            Self::HilbertCurve => "Hilbert Space-Filling Curve".to_string(),
            Self::PyRandomShuffle(s) => format!("Python random.shuffle(seed={s})"),
            Self::SplitMixShuffle(s) => format!("SplitMix64 Shuffle(seed={s})"),
        }
    }

    pub fn from_name(name: &str, seed: u64) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "row" | "row-major" => Some(Self::RowMajor),
            "step2" | "stride2" => Some(Self::RowStep2),
            "step3" | "stride3" => Some(Self::RowStep3),
            "step4" | "stride4" => Some(Self::RowStep4),
            "col" | "col-major" | "column" => Some(Self::ColumnMajor),
            "zigzag" | "serpentine" => Some(Self::ZigZag),
            "spiral" => Some(Self::SpiralInward),
            "hilbert" => Some(Self::HilbertCurve),
            "mt19937" | "python" | "pyrandom" => Some(Self::PyRandomShuffle(seed)),
            "splitmix" | "prng" => Some(Self::SplitMixShuffle(seed)),
            _ => None,
        }
    }
}

pub fn generate_traversal_coords(
    w: u32,
    h: u32,
    traversal: PixelTraversal,
    limit: Option<usize>,
) -> Vec<(u32, u32)> {
    let total = (w as usize).saturating_mul(h as usize);
    let cap = limit.unwrap_or(total).min(total);
    let mut coords = Vec::with_capacity(cap);

    match traversal {
        PixelTraversal::RowMajor => {
            'outer: for y in 0..h {
                for x in 0..w {
                    coords.push((x, y));
                    if coords.len() >= cap {
                        break 'outer;
                    }
                }
            }
        }
        PixelTraversal::RowStep2 | PixelTraversal::RowStep3 | PixelTraversal::RowStep4 => {
            let step = match traversal {
                PixelTraversal::RowStep2 => 2usize,
                PixelTraversal::RowStep3 => 3usize,
                _ => 4usize,
            };
            for idx in (0..total).step_by(step).take(cap) {
                coords.push(((idx % w as usize) as u32, (idx / w as usize) as u32));
            }
        }
        PixelTraversal::ColumnMajor => {
            'outer: for x in 0..w {
                for y in 0..h {
                    coords.push((x, y));
                    if coords.len() >= cap {
                        break 'outer;
                    }
                }
            }
        }
        PixelTraversal::ZigZag => {
            'outer: for y in 0..h {
                for step in 0..w {
                    let x = if y % 2 == 0 { step } else { w - 1 - step };
                    coords.push((x, y));
                    if coords.len() >= cap {
                        break 'outer;
                    }
                }
            }
        }
        PixelTraversal::SpiralInward => {
            let (mut top, mut bottom) = (0i64, h as i64 - 1);
            let (mut left, mut right) = (0i64, w as i64 - 1);
            'outer: while top <= bottom && left <= right {
                for x in left..=right {
                    coords.push((x as u32, top as u32));
                    if coords.len() >= cap {
                        break 'outer;
                    }
                }
                top += 1;
                for y in top..=bottom {
                    coords.push((right as u32, y as u32));
                    if coords.len() >= cap {
                        break 'outer;
                    }
                }
                right -= 1;
                if top <= bottom {
                    for x in (left..=right).rev() {
                        coords.push((x as u32, bottom as u32));
                        if coords.len() >= cap {
                            break 'outer;
                        }
                    }
                    bottom -= 1;
                }
                if left <= right {
                    for y in (top..=bottom).rev() {
                        coords.push((left as u32, y as u32));
                        if coords.len() >= cap {
                            break 'outer;
                        }
                    }
                    left += 1;
                }
            }
        }
        PixelTraversal::HilbertCurve => {
            let max_dim = w.max(h).max(1);
            let n = max_dim.next_power_of_two();
            for d in 0..n.saturating_mul(n) {
                let (x, y) = hilbert_d2xy(n, d);
                if x < w && y < h {
                    coords.push((x, y));
                    if coords.len() >= cap {
                        break;
                    }
                }
            }
        }
        PixelTraversal::PyRandomShuffle(seed) => {
            let mut rng = PyMt19937::seed_u64(seed);
            let perm = rng.python_shuffle_indices(total);
            for idx in perm.into_iter().take(cap) {
                coords.push(((idx % w as usize) as u32, (idx / w as usize) as u32));
            }
        }
        PixelTraversal::SplitMixShuffle(seed) => {
            let mut arr: Vec<usize> = (0..total).collect();
            let mut state = seed;
            for i in (1..total).rev() {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let j = (z as usize) % (i + 1);
                arr.swap(i, j);
            }
            for idx in arr.into_iter().take(cap) {
                coords.push(((idx % w as usize) as u32, (idx / w as usize) as u32));
            }
        }
    }

    coords
}

#[derive(Debug, Clone)]
pub struct ChannelChiSquare {
    pub channel_name: &'static str,
    pub chi_sq_prefix25: f64,
    pub chi_sq_full: f64,
    pub lsb_bias_ratio: f64,
    pub verdict: &'static str,
}

/// Pair-of-Values (2k, 2k+1) Chi-Square test for spatial LSB steganography detection.
/// Natural images rarely equalize consecutive PoV pairs; sequential/uniform LSB replacement drives chi-square low (~< 130 over 127 dof).
pub fn chi_square_lsb_report(img: &RgbaImage) -> Vec<ChannelChiSquare> {
    let raw = img.as_raw();
    let total_px = raw.len() / 4;
    if total_px < 100 {
        return Vec::new();
    }

    let names = ["Red", "Green", "Blue", "Alpha"];
    let mut results = Vec::with_capacity(4);

    for (ch, &name) in names.iter().enumerate() {
        let compute_chi = |px_count: usize| -> (f64, f64) {
            let mut hist = [0u64; 256];
            let mut ones = 0u64;
            for i in 0..px_count {
                let v = raw[i * 4 + ch];
                hist[v as usize] += 1;
                ones += (v & 1) as u64;
            }
            let mut chi2 = 0.0_f64;
            let mut active_pairs = 0usize;
            for k in 0..128 {
                let c0 = hist[2 * k] as f64;
                let c1 = hist[2 * k + 1] as f64;
                let expected = (c0 + c1) * 0.5;
                if expected >= 4.0 {
                    let d = c0 - expected;
                    chi2 += (d * d) / expected;
                    active_pairs += 1;
                }
            }
            let reduced = if active_pairs > 0 {
                chi2 / active_pairs as f64
            } else {
                99.0
            };
            let ones_ratio = ones as f64 / px_count as f64;
            (reduced, ones_ratio)
        };

        let (chi25, _) = compute_chi((total_px / 4).max(64));
        let (chi_full, ones_ratio) = compute_chi(total_px);

        // Skip Alpha if completely constant (e.g. opaque 255)
        let is_const_alpha = ch == 3 && raw.chunks_exact(4).all(|p| p[3] == raw[3]);
        let verdict = if is_const_alpha {
            "Constant (Opaque)"
        } else if chi25 < 1.35 || chi_full < 1.35 {
            "SUSPICIOUS (PoV Equalized -> Likely LSB Stego!)"
        } else if chi25 < 2.2 {
            "Borderline (Possible partial LSB)"
        } else {
            "Clean / Unmodified pairs"
        };

        results.push(ChannelChiSquare {
            channel_name: name,
            chi_sq_prefix25: chi25,
            chi_sq_full: chi_full,
            lsb_bias_ratio: ones_ratio,
            verdict,
        });
    }
    results
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiFrameOp {
    XorAll,
    OrAll,
    AndAll,
    MaxDiff,
}

impl MultiFrameOp {
    pub const ALL: [Self; 4] = [Self::XorAll, Self::OrAll, Self::AndAll, Self::MaxDiff];

    pub fn label(&self) -> &'static str {
        match self {
            Self::XorAll => "XOR All Frames",
            Self::OrAll => "OR All Frames (Merge Split Masks/QRs)",
            Self::AndAll => "AND All Frames",
            Self::MaxDiff => "Highlight Changing Pixels Across Frames",
        }
    }
}

pub fn combine_all_frames(frames: &[RgbaImage], op: MultiFrameOp) -> Option<RgbaImage> {
    let first = frames.first()?;
    let (w, h) = first.dimensions();
    let mut out = first.clone();

    if frames.len() == 1 {
        return Some(out);
    }

    for y in 0..h {
        for x in 0..w {
            let mut acc = first.get_pixel(x, y).0;
            let mut changed = false;
            for f in &frames[1..] {
                if x < f.width() && y < f.height() {
                    let p = f.get_pixel(x, y).0;
                    match op {
                        MultiFrameOp::XorAll => {
                            acc[0] ^= p[0];
                            acc[1] ^= p[1];
                            acc[2] ^= p[2];
                            acc[3] = 255;
                        }
                        MultiFrameOp::OrAll => {
                            acc[0] |= p[0];
                            acc[1] |= p[1];
                            acc[2] |= p[2];
                            acc[3] = 255;
                        }
                        MultiFrameOp::AndAll => {
                            acc[0] &= p[0];
                            acc[1] &= p[1];
                            acc[2] &= p[2];
                            acc[3] = 255;
                        }
                        MultiFrameOp::MaxDiff => {
                            if p[0] != acc[0] || p[1] != acc[1] || p[2] != acc[2] {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if op == MultiFrameOp::MaxDiff {
                acc = if changed {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                };
            }
            out.put_pixel(x, y, Rgba(acc));
        }
    }
    Some(out)
}

/// Pure-Rust FIPS 180-4 SHA-512 (matches Python `hashlib.sha512` for string-seed MT19937 parity).
pub fn sha512_digest(data: &[u8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
        0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
        0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
        0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
        0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
        0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
        0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
        0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
        0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
        0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
        0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
        0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
        0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
        0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
    ];
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];

    let bit_len = (data.len() as u128) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 128) != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            let s = i * 8;
            w[i] = u64::from_be_bytes([
                block[s], block[s + 1], block[s + 2], block[s + 3],
                block[s + 4], block[s + 5], block[s + 6], block[s + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(next[i]);
        }
    }

    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_curve_covers_grid_uniquely() {
        let coords = generate_traversal_coords(16, 16, PixelTraversal::HilbertCurve, None);
        assert_eq!(coords.len(), 256);
        let mut seen = std::collections::HashSet::new();
        for c in coords {
            assert!(seen.insert(c));
        }
    }

    #[test]
    fn python_mt19937_seed_1337_matches_cpython() {
        // Exact CPython 3.x reference values for:
        // random.seed(1337); [random.getrandbits(32) for _ in range(4)]
        let mut r1 = PyMt19937::seed_u64(1337);
        assert_eq!(
            [r1.next_u32(), r1.next_u32(), r1.next_u32(), r1.next_u32()],
            [2653228291, 3975144315, 2290358181, 3048911309]
        );
        // Exact CPython 3.x reference values for:
        // a = list(range(16)); random.seed(1337); random.shuffle(a)
        let mut r2 = PyMt19937::seed_u64(1337);
        assert_eq!(
            r2.python_shuffle_indices(16),
            vec![13, 7, 0, 12, 1, 8, 3, 4, 10, 6, 5, 2, 15, 14, 9, 11]
        );
    }

    #[test]
    fn python_mt19937_string_seed_matches_cpython() {
        let mut r1 = PyMt19937::seed_str("ctf_secret");
        assert_eq!(
            [r1.next_u32(), r1.next_u32(), r1.next_u32(), r1.next_u32()],
            [1303696460, 1588293390, 545954254, 649011730]
        );
        let mut r2 = PyMt19937::seed_str("ctf_secret");
        assert_eq!(
            r2.python_shuffle_indices(16),
            vec![0, 6, 7, 1, 3, 12, 15, 11, 4, 10, 14, 8, 13, 2, 5, 9]
        );
    }

    #[test]
    fn chi_square_distinguishes_lsb_stego() {
        // Create synthetic image with equalized pairs (2k == 2k+1) -> chi2 near 0
        let mut stego = RgbaImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let idx = (y * 64 + x) as u8;
                stego.put_pixel(x, y, Rgba([idx, idx, idx, 255]));
            }
        }
        let report = chi_square_lsb_report(&stego);
        assert!(report[0].chi_sq_full < 1.35);
    }
}
