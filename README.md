# stegsolve-rs

A fast, battle-tested **Rust** replacement for `Stegsolve.jar` — engineered for **ultimate / insane CTF steganography & forensics challenges** where legacy viewers, `zsteg`, and basic CLI scripts fall short. Zero Java runtime required.

<p align="center">
  <img src="assets/demo.gif" alt="stegsolve-rs 6-tab GUI demo across bit planes, broken PNG CRC/IDAT repair, MT19937 cracking, JPEG DQT/DCT, multi-byte XOR, GIF combiner, and WAV L-R spectrogram" width="100%" />
</p>

## Download Prebuilt Binaries (Windows / Linux / macOS)

Grab standalone binaries (zero Rust or Java install required) from the [**Latest GitHub Release**](https://github.com/lucys4nti/stegsolve-rs/releases/latest):

- **Windows (x64):** `stegsolve-rs-windows-x86_64.zip` (`stegsolve-rs.exe` — double-click to launch GUI, or run CLI subcommands)
- **Linux (x64):** `stegsolve-rs-linux-x86_64.tar.gz` (`tar xzf ... && chmod +x stegsolve-rs`)
- **macOS (Apple Silicon M1/M2/M3/M4):** `stegsolve-rs-macos-arm64.tar.gz`
- **macOS (Intel x64):** `stegsolve-rs-macos-x86_64.tar.gz`

## Ultimate CTF Capabilities

| Challenge Vector | How `stegsolve-rs` Solves It |
| :--- | :--- |
| **Bit Planes & Spatial Views** | Parallel (`rayon`) rendering across **49 modes**: R/G/B/A bit planes, `RGB Parity ((R^G^B)&1)`, channel diffs (`|R-G|`, `|R-B|`, `|G-B|`), neighbor diff, **Wu-Tsai PVD Edge Map**, **8×8 Block Shannon Entropy Heatmap**, and Alpha-on-Black/White mattes. |
| **Shuffled PNG `IDAT` Reordering** | `reorder-png` reconstructs valid zlib chunk ordering via streaming prefix pruning across shuffled `IDAT` chunks. |
| **Corrupted PNG `IHDR` CRC Repair** | Multi-core **IHDR Width/Height CRC32 brute-force solver & repair** (`repair-png`) for clipped or tampered PNG headers. |
| **Swapped `PLTE` Palette Recovery** | `recover-palette` defilters raw `color_type == 3` PNG scanlines (`None/Sub/Up/Avg/Paeth`) to expose underlying index grayscale & LSB masks defeated by camouflaged palettes. |
| **Deep PNG & JPEG Forensics** | PNG CRC32 check per chunk, **`eXIf` / `tEXt` / `zTXt` / `iTXt` TIFF, EXIF, GPS & XMP tag decoder**, `IDAT` zlib slack + XOR scan, scanline filter-byte stego; **JPEG marker parser (`COM`, `APP0..15` EXIF/XMP/GPS tags, `DQT` quantization table LSBs, `DHT`, post-`FF D9` carving)**, **raw Baseline Sequential JPEG (`SOF0`) Huffman + ZigZag DCT coefficient decoder (`jpeg-dct`)** (JSteg AC LSBs, `(u,v)` coordinate DCT LSBs, JSteg PoV & F5 shrinkage stats), plus optional `crack-steghide` wrapper. |
| **Multi-Core CPython PRNG & XOR Crackers** | `crack-seed` breaks unknown CPython `random.seed(N)` MT19937 pixel-shuffled LSBs (+ differential 1-byte XOR); `crack-prng-xor` breaks `random.getrandbits(8)` XOR keystreams; **`crack-xor`** performs `xortool`-style Kasiski / Index-of-Coincidence key-length discovery + English column scoring to crack unknown multi-byte repeating XOR keys. |
| **Non-Linear Traversals & PVD** | **Hilbert Curve**, **Inward Spiral**, **Serpentine ZigZag**, **SplitMix64**, **CPython MT19937**, `RGB Parity`, and **Wu-Tsai Pixel Value Differencing (`pvd`)**. |
| **Statistical Steganalysis** | **Pair-of-Values Chi-Square** + **HCF-COM LSB Matching (±1)** detector + **sliding-window Shannon Entropy (`entropy`)**. |
| **Text & Whitespace Stego** | `text-stego` detects & decodes **Unicode Zero-Width (`\u{200B}/\u{200C}/\u{200D}/\u{FEFF}`)** and **SNOW trailing whitespace**. |
| **Animated GIF & Dual Images** | Raw GIF frame delay timing binary decoder + **Multi-Frame Combiner** (`XOR`/`OR`/`AND`/diff) + Dual-image combiners. |
| **Hard WAV Audio Stego** | Pure-Rust FFT Spectrogram (`Mono`, `Left`, `Right`, **`L - R` diff**, **Phase Spectrum**, **STFT Phase Diff**, log-freq), **WAV PCM LSB**, **Goertzel DTMF**, **Morse** (Mono & `L - R`), **SSTV image decoder (`Robot36`, `Martin M1`, `Scottie S1` via `sstv`)**, and **FSK / AFSK binary packet demodulator (`fsk`)**. |

---

## Quick Start

### Launch Native GUI (6 Tabs + Drag & Drop)
```bash
cargo run --release
# Or open any image, corrupted PNG, JPEG, or WAV directly:
cargo run --release -- challenge.png
```

---

## GUI Tutorial (6-Tab Interactive Suite)

Drag and drop any file (**PNG**, corrupted PNG, **JPEG**, **GIF**, **BMP/WebP/TGA**, or **WAV**) anywhere onto the window — or click **`Open File...`** in the top bar. Use **`Fit`** / **`Zoom`** (`0.25x–12.0x`) and hover the viewport to inspect pixel `(x, y)` coordinates and raw RGBA values in the bottom status bar; click **`Export PNG...`** anytime to save the current view.

| Tab | What It Shows & Main Controls | When to Use |
| :--- | :--- | :--- |
| **1. `Planes & Forensics`** | Flip through visual planes with **`< Prev`** / **`Next >`** or **`Left` / `Right` Arrow keys** (RGBA bits `7..0`, `RGB LSB Parity ((R^G^B) & 1)`, channel diffs, neighbor diff, PVD heatmap, `8x8` block entropy map, alpha mattes). Displays **Chi-Square PoV**, **LSB Matching (±1 HCF-COM)**, trailing EOF alerts (**`Send Trailing Bytes to Carver ->`**), and **Auto-LSB / Hilbert / XOR Hits**. | First stop for every image: spot hidden QR codes, faint text overlays, Chi-Square LSB anomalies, or trailing appended archives. |
| **2. `PNG / CRC Lab`** | Corrupted PNGs auto-open here even when standard image viewers fail. Click **`Fix IHDR CRC32`**, **`Reorder IDAT Chunks`**, **`Recover Swapped PLTE Index Views (Gray / LSB)`**, or **`Save Repaired PNG...`**. Inspect chunk CRCs, `zTXt` text, **`Send IDAT Slack to Carver ->`**, **`Send Scanline Filter Bytes to Carver ->`**, and per-chunk **`Carve`**. For JPEGs, inspect markers, `COM`, `DQT Table LSBs`, post-EOI hits, and **Raw Huffman / DCT Coefficients** (`JSteg PoV`, `F5 ratio`, **`Send JSteg AC LSBs to Carver ->`**). | Broken dimensions (`IHDR` CRC mismatch), permuted `IDAT` chunks, camouflaged indexed `PLTE` palettes, PNG slack/filter bytes, or JPEG `DQT`/DCT/JSteg stego. |
| **3. `LSB & Traversal`** | Toggle **`RGB Parity Mode ((R ^ G ^ B) & 1)`** or select exact **`R:` / `G:` / `B:` / `A:`** bits (`7..0`) and **`Channel Order`** (`RGBA`, `BGRA`, `ARGB`, `GBRA`). Pick **`Traversal`** (`Row-Major`, `Column-Major`, `Serpentine ZigZag`, `Inward Spiral`, `Hilbert Curve`, `Python random.shuffle (MT19937)`, `SplitMix64 PRNG Shuffle`) + optional **`PRNG Seed:`**. Run **`Extract`**, **`Extract PVD (Wu-Tsai)`**, **`Crack MT19937 Seed (0..20k + XOR)`**, **`Wordlist Crack (MT19937)...`**, then click **`Send to Carver ->`** or **`Save...`**. | Sequential LSB gives noise, Chi-Square flags a channel, or pixels were traversed in Hilbert/Spiral/MT19937 order. |
| **4. `Carver & XOR`** | Automatically inspects raw files or payloads sent from other tabs (`Raw File Bytes`, `Extracted LSB`, `IDAT Zlib Slack`, `WAV PCM LSB Bytes`). Click **`Inflate Zlib @0x...`**, **`Carve & Save <Type> @0x...`**, **`Apply`** on single-byte XOR hits, enter an ASCII or `hex:DEADBEEF` key in **`Custom Repeating XOR`**, or run **`Crack Multi-Byte XOR (xortool)`**, **`Crack PRNG XOR Stream (0..200k)`**, **`Wordlist PRNG XOR...`**, **`Zero-Width / SNOW Decode`**, and **`Entropy Scan`**. | Extracting embedded ZIP/PNG/zlib files, breaking unknown multi-byte or CPython PRNG XOR encryption, or decoding whitespace stego. |
| **5. `Combiner / GIF`** | **`Load Image B...`** to apply `XOR`, `AbsDiff`, `Add`, `Sub`, `AND`, `OR`, or `Amp` across two images; use **`Multi-Frame GIF Combiner`** (`OR`, `XOR`, `AND`, changing-pixel diff) across loaded GIF frames. | Dual-share cryptography/stego images or split QR codes/frames inside animated GIFs. |
| **6. `WAV Stego`** | Drop any `.wav` file to render spectrograms live across **`View Mode`** (`Mono Mix`, `Left`, `Right`, `L - R Differential`, `Phase Spectrum`, `STFT Phase Diff`), **`FFT:`** (`512` / `1024` / `2048`), **`Log Frequency Axis`**, and **`dB Floor`**. Auto-runs **DTMF**, **Morse** (Mono & `L - R`), **FSK packet** detection, and **WAV PCM LSB Extractor** (`1`/`2`/`4` bits/sample -> **`Inspect WAV LSB in Carver/XOR ->`**). Includes **`SSTV Image Decoder`** (`Auto (VIS Header)`, `Martin M1`, `Scottie S1`, `Robot36` -> **`Decode SSTV`**). | Hidden spectrogram art, stereo phase-cancelled `L - R` DTMF/Morse, PCM LSB payloads, FSK packets, or SSTV radio images. |

---

## 3 Solved Examples (From [StegBench-300](https://github.com/lucys4nti/StegBench-300))

### Example 1 — 4-Layer "Ultimate Nightmare" PNG (`286_nightmare_01/nightmare.png`)
A PNG fails to open in standard viewers because its `IHDR` height was cropped, its `IDAT` chunks were shuffled out of order, and the flag is hidden inside Red-plane LSBs shuffled with CPython `random.shuffle` + XORed with `0x33`:

1. **GUI path:**
   - Open `nightmare.png` -> `stegsolve-rs` opens **`PNG / CRC Lab`** automatically and reports the `IHDR` CRC mismatch and un-inflatable `IDAT` stream.
   - Click **`Fix IHDR CRC32`** (recovers `64x64`), then **`Reorder IDAT Chunks`** (un-shuffles `[1, 3, 0, 2]`).
   - Switch to **`LSB & Traversal`**, leave **`R:` bit `0`** checked (`b/g/a = 0`), click **`Crack MT19937 Seed (0..20k + XOR)`** -> recovers `seed=3100 xor_key=0x33` and the flag.
2. **CLI path:**
   ```bash
   stegsolve-rs inspect nightmare.png
   stegsolve-rs repair-png nightmare.png --max-dim 4096 --out fixed.png
   stegsolve-rs reorder-png fixed.png --out reordered.png
   stegsolve-rs crack-seed reordered.png --bits r0 --min-seed 0 --max-seed 30000 --xor
   # Output: [CRACKED] seed=3100 xor_key=0x33 -> flag{sb300_ult_286}...
   ```

### Example 2 — JPEG Quantization Table (`DQT`) LSBs & Raw Huffman DCT (`231_jpg_dqt_lsb_01/challenge.jpg`)
A JPEG looks visually normal and has zero trailing bytes after `FF D9`, so basic strings/exif checks find nothing:

1. **GUI path:**
   - Open `challenge.jpg` and switch to **`PNG / CRC Lab`**.
   - Under the JPEG forensics panel, inspect **`DQT Table LSBs`** and **`Raw Huffman / DCT Coefficients`** (click **`Send JSteg AC LSBs to Carver ->`** if JSteg AC coefficient LSBs are flagged).
2. **CLI path:**
   ```bash
   stegsolve-rs inspect challenge.jpg
   # Output: [JPEG DQT LSB ASCII] flag{sb300_231_jpeg}...

   # For JSteg or coordinate-specific (u,v) quantized DCT extraction:
   stegsolve-rs jpeg-dct challenge.jpg --jsteg --out jsteg.bin
   ```

### Example 3 — Stereo `L - R` Phase-Cancelled DTMF + Radio SSTV / FSK Audio (`176_dtmf_lr_01/challenge.wav`)
A stereo WAV hides DTMF tones identically inverted between Left and Right channels (`L + R` mono sums cancel the signal out, hiding it from standard mono decoders):

1. **GUI path:**
   - Drop `challenge.wav` -> opens **`WAV Stego`** automatically.
   - **Automated Audio Decoders** prints **`DTMF (Goertzel): 1175#70 (via L-R diff!)`** (and auto-checks Morse & FSK).
   - Switch **`View Mode`** to **`L - R Differential`** to see the isolated tone pulses visually in the spectrogram (or use **`SSTV Image Decoder`** -> **`Decode SSTV`** for `Martin M1` / `Scottie S1` / `Robot36` audio transmissions).
2. **CLI path:**
   ```bash
   stegsolve-rs audio-audit challenge.wav
   # Output: Stereo L-R differential RMS: 0.24083
   #         DTMF Digits (Mono): (none detected)
   #         DTMF Digits (L-R Diff): 1175#70

   stegsolve-rs spectrogram challenge.wav --mode diff --out diff_spec.png
   stegsolve-rs sstv radio.wav --mode auto --out sstv_decoded.png
   stegsolve-rs fsk packet.wav --out fsk_decoded.txt
   ```

---

### Headless CTF CLI
```bash
# 1. Deep inspect (PNG/JPEG markers, IDAT slack/filter bytes, Chi2, ±1 HCF-COM, GIF delays, Auto-LSB)
stegsolve-rs inspect challenge.png

# 2. Repair broken IHDR dimensions or reorder shuffled IDAT chunks
stegsolve-rs repair-png broken.png --max-dim 4096 --out fixed.png
stegsolve-rs reorder-png shuffled.png --out reordered.png
stegsolve-rs recover-palette camouflaged.png --out-gray idx_gray.png --out-lsb idx_lsb.png

# 3. Crack unknown CPython MT19937 LSB seeds (integer range, timestamp window, or passphrase wordlist)
stegsolve-rs crack-seed challenge.png --bits b0 --min-seed 0 --max-seed 20000 --xor
stegsolve-rs crack-seed challenge.png --bits b0 --wordlist rockyou.txt --xor
stegsolve-rs crack-prng-xor cipher.bin --around-ts 1765000000 --window-sec 86400 --out decrypted.bin
stegsolve-rs crack-prng-xor cipher.bin --wordlist rockyou.txt --out decrypted.bin

# 4. Non-linear LSB traversals (including string-seed MT19937), PVD, zero-width text & entropy scan
stegsolve-rs extract challenge.png --bits r0 --traversal hilbert --carve --xor-bruteforce
stegsolve-rs extract challenge.png --bits b0 --traversal mt19937 --str-seed ctf_secret --xor-bruteforce
stegsolve-rs pvd image.png --channel 0 --out pvd.bin
stegsolve-rs text-stego document.txt
stegsolve-rs entropy image.png --window 256

# 5. Multi-frame GIF reassembly, JPEG raw DCT/JSteg, repeating XOR & WAV SSTV/FSK audio
stegsolve-rs frames-combine split_qr.gif --op or --out qr.png
stegsolve-rs jpeg-dct challenge.jpg --jsteg --out jsteg.bin
stegsolve-rs jpeg-dct challenge.jpg --coord 7,7 --comp 0 --out corner_dct.bin
stegsolve-rs crack-steghide challenge.jpg --wordlist rockyou.txt --out steghide.bin
stegsolve-rs crack-xor encrypted.bin --max-key 40 --out decrypted.bin
stegsolve-rs sstv radio.wav --mode auto --out sstv_decoded.png
stegsolve-rs fsk packet.wav --out fsk_decoded.txt
stegsolve-rs audio-audit challenge.wav --lsb-bits 1 --out-lsb wav_lsb.bin
stegsolve-rs spectrogram challenge.wav --mode diff --log --fft 1024 --out spec.png
```

---

## Build & Verify
```bash
cargo test
cargo build --release
```
Binary output: `target/release/stegsolve-rs` (`.exe` on Windows).
