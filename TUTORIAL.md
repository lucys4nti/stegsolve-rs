# 5-Minute CTF Steganography Tutorial with `stegsolve-rs`

Follow this 5-minute walkthrough to go from "mystery CTF file" to extracted flag using both the **CLI** and the **6-tab GUI**.

---

## Minute 1 — Launch & Triage Any Image (`inspect`)

Always run `inspect` first. In one second it checks trailing bytes after EOF, PNG chunk CRCs, compressed `zTXt` text, `IDAT` zlib slack, scanline filter bytes, GIF delays, Chi-Square LSB statistics, and common LSB/Hilbert/XOR strings.

```powershell
# Headless triage (instant overview)
.\target\release\stegsolve-rs.exe inspect challenge.png

# Or open straight into the GPU-accelerated GUI (or drag-and-drop any file):
.\target\release\stegsolve-rs.exe challenge.png
```

### In the GUI (`Planes & Forensics` tab)
1. Use **Left / Right Arrow keys** to flip through all **47 visual modes** (`Red/Green/Blue/Alpha` bits `7..0`, `RGB Parity ((R^G^B) & 1)`, channel diffs `|R-G|`, neighbor diffs, and `Alpha Composited on Black/White`).
2. Look at the **Chi-Square LSB Anomaly Detector** on the left panel:
   - Red **`SUSPICIOUS (PoV Equalized)`** (`chi2 < 1.35`) means LSB replacement was almost certainly used in that channel, even if the payload is encrypted or compressed.
3. If an **ALERT: trailing bytes after EOF** appears, click **`Send Trailing Bytes to Carver ->`**.

---

## Minute 2 — Example 1: Cropped / Broken PNG + Hidden `zTXt` & `IDAT` Slack

**Scenario:** You download `broken.png`, your image viewer fails to open it (or half the flag at the bottom is cut off), and standard `zsteg` crashes.

1. Run structural repair:
   ```powershell
   .\target\release\stegsolve-rs.exe repair-png broken.png --max-dim 4096 --out fixed.png
   ```
   `repair-png` brute-forces `width` and `height` against the stored `IHDR` CRC32 checksum across all CPU cores and writes a valid `fixed.png`.

2. Inspect `fixed.png` for hidden chunk tricks:
   ```powershell
   .\target\release\stegsolve-rs.exe inspect fixed.png
   ```
   Look for:
   - `[CRC MISMATCH!]` or custom non-standard chunk names (like `fLaG`)
   - Inflated `zTXt` / `iTXt` metadata lines (e.g. `Secret = flag{...}`)
   - `ALERT: N slack bytes after zlib stream inside IDAT!`
   - `IDAT Scanline Filter-Byte ASCII` / `Bitstream`

**GUI equivalent:** Open even a *corrupted* PNG in `stegsolve-rs` -> it jumps straight to **`PNG / CRC Lab`**, where you can click **`Brute-Force Broken IHDR Dimensions (CRC32)`**, reload the repaired image immediately, and click **`Send IDAT Slack to Carver ->`** or **`Carve`** on any custom chunk.

---

## Minute 3 — Example 2: Hard Non-Linear LSB (Hilbert Curve & Python `random.shuffle` + XOR)

**Scenario:** Sequential `r0,g0,b0` gives garbage, even though **Chi-Square** flagged the Blue channel as suspicious, and a hint mentions `seed=1337` or "space-filling curve".

### Case A — Python `random.seed(1337); random.shuffle(coords)` + XOR key
Instead of writing a Python decode script:
```powershell
.\target\release\stegsolve-rs.exe extract challenge.png --bits b0 --traversal mt19937 --seed 1337 --xor-bruteforce --carve
```
- `--traversal mt19937 --seed 1337` reproduces CPython 3's exact `random.shuffle` pixel permutation.
- `--xor-bruteforce` automatically tests all 256 single-byte XOR keys and ranks readable text / `flag{...}` / `CTF{...}` hits.
- `--carve` scans extracted bytes for embedded `PNG`, `ZIP`, `PDF`, `ELF`, `Zlib`, etc.

### Case B — Hilbert Curve / Spiral / ZigZag / RGB Parity
```powershell
# Try Hilbert space-filling curve on Red bit 0:
.\target\release\stegsolve-rs.exe extract hilbert.png --bits r0 --traversal hilbert

# Try inward spiral, serpentine zigzag, or RGB parity ((R^G^B) & 1):
.\target\release\stegsolve-rs.exe extract spiral.png --bits r0,g0,b0 --traversal spiral --out dump.bin
.\target\release\stegsolve-rs.exe extract parity.png --rgb-parity
```

**GUI equivalent:** Open **`LSB & Traversal`**, check bits `0..7`, pick **`Hilbert Curve`** or **`Python random.shuffle (MT19937)`** with Seed `1337`, click **`Extract`**, then click **`Send to Carver/XOR ->`**.

---

## Minute 4 — Example 3: Embedded Files, Zlib Payloads & Multi-Frame GIFs

### Case A — Extract & Carve a Hidden ZIP/PNG/Zlib inside LSBs or Raw Dumps
1. Extract raw bytes to a file (or pass directly to **`Carver & XOR`** in GUI):
   ```powershell
   .\target\release\stegsolve-rs.exe extract image.png --bits r0,g0,b0 --max-bytes 131072 --out payload.bin
   .\target\release\stegsolve-rs.exe carve payload.bin
   ```
2. In the GUI **`Carver & XOR`** tab:
   - Embedded headers (`PNG Image`, `ZIP Archive`, `Zlib Stream`, `CTF Flag`) show exact byte offsets.
   - Click **`Inflate Zlib @0x...`** to decompress hidden zlib streams in-place, **`Apply`** on top single-byte XOR keys, or enter a repeating XOR key (`mykey` or `hex:DEADBEEF`).

### Case B — Split QR Code / Message Across Animated GIF Frames + Frame Delay Timing
```powershell
# Check GIF Graphic Control Extension delays (binary two-delay ASCII auto-decode):
.\target\release\stegsolve-rs.exe inspect puzzle.gif

# Reassemble split QR / masked pixels across all frames (or | xor | and | diff):
.\target\release\stegsolve-rs.exe frames-combine split_qr.gif --op or --out assembled_qr.png
```
Or in the GUI, open **`Combiner / GIF`** and click **`OR All Frames`** / **`XOR All Frames`** / **`Highlight Changing Pixels Across Frames`**.

---

## Minute 5 — Example 4: Hidden Audio Channels, DTMF, Morse & Phase Spectrograms

**Scenario:** A `.wav` file sounds like normal music or static.

1. Run automated audio forensics (`Mono` + stereo `L - R` diff + DTMF + Morse + PCM LSB):
   ```powershell
   .\target\release\stegsolve-rs.exe audio-audit mystery.wav --lsb-bits 1 --out-lsb wav_lsb.bin
   ```
   This automatically detects:
   - Telephone **DTMF tones** (both `Mono` and phase-cancelled `L - R` stereo difference)
   - **Morse code** beeps -> raw dots/dashes and decoded text
   - High **`L - R` differential RMS** (tracks hidden in opposite-polarity stereo)
   - ASCII / embedded magic headers inside **PCM sample LSBs**

2. Render diagnostic spectrograms:
   ```powershell
   # Standard log-frequency spectrogram (great for painted flags/text in audio):
   .\target\release\stegsolve-rs.exe spectrogram mystery.wav --mode mono --log --fft 2048 --out spec.png

   # Isolate stereo L - R channel differences or phase-encoded data:
   .\target\release\stegsolve-rs.exe spectrogram mystery.wav --mode diff --out spec_diff.png
   .\target\release\stegsolve-rs.exe spectrogram mystery.wav --mode phase --out spec_phase.png
   ```

**GUI equivalent:** Drop any `.wav` file onto **`stegsolve-rs`** to open **`WAV Stego`** — switch live between `Mono Mix`, `Left`, `Right`, `L - R Differential`, `Phase Spectrum`, and `STFT Inter-Frame Phase Diff`, toggle **Log Frequency Axis**, adjust the **dB Floor** slider, and inspect decoded DTMF/Morse/WAV LSB strings right alongside the spectrogram.

---

## Quick Cheat Sheet

| Clue | Command / Action |
| :--- | :--- |
| Cropped or invalid PNG dimensions | `stegsolve-rs repair-png broken.png --out fixed.png` |
| Unknown image stego | `stegsolve-rs inspect img.png` + `stegsolve-rs planes img.png --out planes_out` |
| Python `random.seed(N)` LSB | `stegsolve-rs extract img.png --bits b0 --traversal mt19937 --seed N --xor-bruteforce` |
| Hilbert / Spiral / ZigZag LSB | `stegsolve-rs extract img.png --bits r0 --traversal hilbert` |
| Encrypted/compressed LSB (`chi2` red) | `extract ... --out out.bin` -> `stegsolve-rs carve out.bin` |
| Animated GIF timing or split frames | `inspect anim.gif` & `frames-combine anim.gif --op or --out out.png` |
| Two image shares | `stegsolve-rs combine a.png b.png --op xor --out flag.png` |
| Mystery WAV file | `stegsolve-rs audio-audit a.wav` & `stegsolve-rs spectrogram a.wav --mode diff --log` |
