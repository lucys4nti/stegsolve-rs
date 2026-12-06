# stegsolve-rs

A fast, battle-tested **Rust** replacement for `Stegsolve.jar` — engineered for **ultimate / insane CTF steganography & forensics challenges** where legacy viewers, `zsteg`, and basic CLI scripts fall short. Zero Java runtime required.

## Ultimate CTF Capabilities

| Challenge Vector | How `stegsolve-rs` Solves It |
| :--- | :--- |
| **Bit Planes & Spatial Views** | Parallel (`rayon`) rendering across **49 modes**: R/G/B/A bit planes, `RGB Parity ((R^G^B)&1)`, channel diffs (`|R-G|`, `|R-B|`, `|G-B|`), neighbor diff, **Wu-Tsai PVD Edge Map**, **8×8 Block Shannon Entropy Heatmap**, and Alpha-on-Black/White mattes. |
| **Shuffled PNG `IDAT` Reordering** | `reorder-png` reconstructs valid zlib chunk ordering via streaming prefix pruning across shuffled `IDAT` chunks. |
| **Corrupted PNG `IHDR` CRC Repair** | Multi-core **IHDR Width/Height CRC32 brute-force solver & repair** (`repair-png`) for clipped or tampered PNG headers. |
| **Swapped `PLTE` Palette Recovery** | `recover-palette` defilters raw `color_type == 3` PNG scanlines (`None/Sub/Up/Avg/Paeth`) to expose underlying index grayscale & LSB masks defeated by camouflaged palettes. |
| **Deep PNG & JPEG Forensics** | PNG CRC32 check per chunk, `zTXt`/`iTXt` inflation, `IDAT` zlib slack + XOR scan, scanline filter-byte stego; **JPEG marker parser (`COM`, `APP0..15`, `DQT` quantization table LSBs, `DHT`, post-`FF D9` carving)**, **raw Baseline Sequential JPEG (`SOF0`) Huffman + ZigZag DCT coefficient decoder (`jpeg-dct`)** (JSteg AC LSBs, `(u,v)` coordinate DCT LSBs, JSteg PoV & F5 shrinkage stats), plus optional `crack-steghide` wrapper. |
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
