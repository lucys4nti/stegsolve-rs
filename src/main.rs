mod audio;
mod audio_digital;
mod crypto_carve;
mod ctf_image;
mod encoder;
mod engine;
mod exif_parser;
mod gui;
mod jpeg_dct;
mod jpeg_forensics;
mod png_forensics;
mod ultimate_stego;

use audio::{
    AudioViewMode, SpectrogramOptions, decode_wav_dtmf, decode_wav_morse, extract_wav_lsb,
    generate_wav_spectrogram_with_opts, load_wav_data, write_pcm_wav,
};
use audio_digital::{SstvMode, decode_wav_fsk, decode_wav_sstv};
use clap::{Parser, Subcommand};
use crypto_carve::{
    bruteforce_single_byte_xor, crack_repeating_xor, decode_bitstring_ascii,
    scan_magic_signatures,
};
use ctf_image::{MultiFrameOp, PixelTraversal, PyMt19937, combine_all_frames};
use encoder::{
    embed_image_lsb, embed_png_metadata_chunk, embed_trailing_payload, embed_wav_lsb,
    encode_text_snow, encode_text_steg_of_the_dump, encode_text_zero_width,
    generate_cover_image, generate_dtmf_audio, generate_morse_audio,
    generate_spectrogram_text_audio,
};
use engine::{
    CombineOp, LsbConfig, PlaneMode, auto_scan_lsb, combine_images, extract_lsb_bytes,
    extract_printable_runs, load_image_frames, render_plane,
};
use jpeg_dct::{decode_and_audit_jpeg_dct, extract_dct_coord_lsb, extract_jsteg_ac_lsb};
use jpeg_forensics::analyze_jpeg;
use png_forensics::{
    analyze_png, audit_gif_delays, bruteforce_ihdr_dimensions, recover_indexed_png_views,
    reorder_shuffled_idat_png, repair_png_ihdr,
};
use rayon::prelude::*;
use std::path::PathBuf;
use ultimate_stego::{
    auto_scan_emd, auto_scan_pvd, crack_mt19937_lsb_seed, crack_mt19937_lsb_wordlist,
    crack_mt19937_xor_stream, crack_mt19937_xor_stream_wordlist, detect_printer_tracking_dots,
    detect_text_stego, extract_emd_bytes, extract_lsb_with_rng, extract_pvd_bytes_with_opts,
    render_yellow_dots_heatmap, scan_binary_entropy,
};

#[derive(Parser)]
#[command(
    name = "stegsolve-rs",
    version,
    about = "Battle-tested CTF steganography & forensics suite in Rust (GUI + headless CLI)."
)]
struct Cli {
    /// Optional image or WAV file to open directly in GUI mode
    file: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Deep inspect: PNG/JPEG markers, CRC mismatches, IDAT slack, filter bytes, Chi2, LSB matching (±1), GIF delays & Auto-LSB
    Inspect { file: PathBuf },
    /// Brute-force corrupted PNG IHDR width/height against CRC32 and repair the PNG
    RepairPng {
        file: PathBuf,
        #[arg(long, default_value_t = 4096)]
        max_dim: u32,
        #[arg(long, default_value = "repaired.png")]
        out: PathBuf,
    },
    /// Reorder shuffled PNG IDAT chunks using incremental zlib stream permutation search
    ReorderPng {
        file: PathBuf,
        #[arg(long, default_value = "reordered.png")]
        out: PathBuf,
    },
    /// Defeat swapped/camouflaged PLTE palettes by rendering raw PNG color-type 3 index maps
    RecoverPalette {
        file: PathBuf,
        #[arg(long, default_value = "palette_gray.png")]
        out_gray: PathBuf,
        #[arg(long, default_value = "palette_lsb.png")]
        out_lsb: PathBuf,
    },
    /// Export all bit-planes, RGB parity, channel diffs, PVD edges & entropy heatmaps in parallel
    Planes {
        file: PathBuf,
        #[arg(long, default_value = "planes_out")]
        out: PathBuf,
    },
    /// Extract LSB bytes (supports row, col, zigzag, spiral, hilbert, Python MT19937 seed, SplitMix, RGB parity)
    Extract {
        file: PathBuf,
        #[arg(long, default_value = "r0,g0,b0")]
        bits: String,
        #[arg(long, default_value = "rgba")]
        order: String,
        #[arg(long)]
        col_major: bool,
        #[arg(long, default_value = "row")]
        traversal: String,
        #[arg(long, default_value_t = 1337)]
        seed: u64,
        /// Optional Python string passphrase seed (`random.seed("...")`) for mt19937 traversal
        #[arg(long)]
        str_seed: Option<String>,
        #[arg(long)]
        rgb_parity: bool,
        #[arg(long)]
        lsb_bytes: bool,
        #[arg(long)]
        xor_bruteforce: bool,
        #[arg(long)]
        carve: bool,
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Multi-core CPython random.seed(N) / random.seed("pass") MT19937 LSB seed cracker
    CrackSeed {
        file: PathBuf,
        #[arg(long, default_value = "b0")]
        bits: String,
        #[arg(long, default_value = "rgba")]
        order: String,
        #[arg(long, default_value_t = 0)]
        min_seed: u64,
        #[arg(long, default_value_t = 20000)]
        max_seed: u64,
        /// Optional wordlist file (one passphrase/number per line) for string-seed cracking
        #[arg(long)]
        wordlist: Option<PathBuf>,
        /// Optional center Unix timestamp; searches [ts - window_sec ..= ts + window_sec]
        #[arg(long)]
        around_ts: Option<u64>,
        #[arg(long, default_value_t = 86400)]
        window_sec: u64,
        #[arg(long)]
        xor: bool,
        #[arg(long, default_value_t = 64)]
        prefix_bytes: usize,
    },
    /// Multi-core CPython random.getrandbits(8) PRNG XOR keystream seed cracker (range, timestamp window, or wordlist)
    CrackPrngXor {
        file: PathBuf,
        #[arg(long, default_value = "flag{")]
        prefix: String,
        #[arg(long, default_value_t = 0)]
        min_seed: u64,
        #[arg(long, default_value_t = 200000)]
        max_seed: u64,
        #[arg(long)]
        wordlist: Option<PathBuf>,
        #[arg(long)]
        around_ts: Option<u64>,
        #[arg(long, default_value_t = 86400)]
        window_sec: u64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Extract Pixel Value Differencing (Wu-Tsai PVD) hidden bytes across consecutive horizontal pixels
    Pvd {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Force Wu-Tsai zig-zag row order (odd rows right-to-left); when omitted, auto-detects zig-zag vs raster
        #[arg(long)]
        zigzag: bool,
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Extract Exploiting Modification Direction (EMD) hidden bytes across consecutive horizontal pixel groups
    Emd {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Number of consecutive horizontal pixels per group (base = 2*n + 1; default 2 -> base 5)
        #[arg(long, default_value_t = 2)]
        group_size: usize,
        /// Base-M digits per character (3 for 7-bit ASCII in base 5, 4 for full bytes; 0 = auto-detect)
        #[arg(long, default_value_t = 0)]
        digits_per_char: usize,
        /// Decode base-M digits in LSB-first order instead of MSB-first
        #[arg(long)]
        lsb_first: bool,
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Detect & decode Xerox DocuColor 15x8 yellow printer tracking dots (Machine Identification Code)
    PrinterDots {
        file: PathBuf,
        /// Optional output PNG path for amplified yellow-dot visualization
        #[arg(long)]
        out_vis: Option<PathBuf>,
    },
    /// Sliding-window Shannon entropy anomaly scanner for encrypted/compressed blocks
    Entropy {
        file: PathBuf,
        #[arg(long, default_value_t = 256)]
        window: usize,
    },
    /// Detect & decode Unicode zero-width steganography (200B/200C/200D/FEFF) and SNOW trailing whitespace
    TextStego { file: PathBuf },
    /// Scan raw file or extracted payload for embedded magic headers, zlib streams, flags, bitstrings & XOR keys
    Carve { file: PathBuf },
    /// Combine two images (xor, absdiff, add, sub, and, or, amp)
    Combine {
        img_a: PathBuf,
        img_b: PathBuf,
        #[arg(long, default_value = "xor")]
        op: String,
        #[arg(long, default_value = "combined.png")]
        out: PathBuf,
    },
    /// Combine all frames of a multi-frame GIF (xor, or, and, diff)
    FramesCombine {
        gif: PathBuf,
        #[arg(long, default_value = "or")]
        op: String,
        #[arg(long, default_value = "frames_combined.png")]
        out: PathBuf,
    },
    /// Render a WAV spectrogram (mono, left, right, diff, phase, phasediff)
    Spectrogram {
        wav: PathBuf,
        #[arg(long, default_value_t = 1024)]
        fft: usize,
        #[arg(long, default_value = "mono")]
        mode: String,
        #[arg(long)]
        log: bool,
        #[arg(long, default_value_t = -90.0)]
        min_db: f32,
        #[arg(long, default_value = "spectrogram.png")]
        out: PathBuf,
    },
    /// Analyze WAV audio for hidden DTMF tones, Morse code, FSK packets, L-R diff energy, and PCM LSB payloads
    AudioAudit {
        wav: PathBuf,
        #[arg(long, default_value_t = 1)]
        lsb_bits: usize,
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        #[arg(long)]
        out_lsb: Option<PathBuf>,
    },
    /// Crack unknown-length multi-byte repeating XOR ciphers (Kasiski / Index-of-Coincidence xortool solver)
    CrackXor {
        file: PathBuf,
        #[arg(long, default_value_t = 40)]
        max_key: usize,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Decode raw Baseline JPEG Huffman/DCT coefficients, run JSteg/F5 stats, or extract JSteg / (u,v) DCT LSB payloads
    JpegDct {
        file: PathBuf,
        /// Dump decoded JSteg AC coefficient LSBs
        #[arg(long)]
        jsteg: bool,
        /// Extract LSB from fixed (row,col) DCT block coordinate, e.g. '7,7'
        #[arg(long)]
        coord: Option<String>,
        /// JPEG component index for --coord extraction (0=Y, 1=Cb, 2=Cr)
        #[arg(long, default_value_t = 0)]
        comp: usize,
        #[arg(long, default_value_t = 16384)]
        max_bytes: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Decode SSTV audio transmissions (Robot36, Martin M1, Scottie S1) into a PNG image
    Sstv {
        wav: PathBuf,
        /// SSTV mode: auto | martin1 | scottie1 | robot36
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long, default_value = "sstv_decoded.png")]
        out: PathBuf,
    },
    /// Demodulate FSK / AFSK binary packets from WAV audio
    Fsk {
        wav: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Parallel wordlist brute-force wrapper for external `steghide` (requires `steghide` on PATH)
    CrackSteghide {
        file: PathBuf,
        #[arg(long)]
        wordlist: PathBuf,
        #[arg(long, default_value = "steghide_extracted.bin")]
        out: PathBuf,
    },
    /// Generate image steganography (LSB, Python PRNG shuffle, PNG tEXt/zTXt chunk, or trailing bytes after EOF)
    EncodeImage {
        /// Secret text message (or use --secret-file)
        #[arg(long)]
        secret: Option<String>,
        #[arg(long)]
        secret_file: Option<PathBuf>,
        /// Optional cover image; omits to generate a 512x512 gradient PNG
        #[arg(long)]
        cover: Option<PathBuf>,
        /// Method: lsb | text | ztxt | eof
        #[arg(long, default_value = "lsb")]
        method: String,
        #[arg(long, default_value = "r0,g0,b0")]
        bits: String,
        #[arg(long, default_value = "rgb")]
        order: String,
        #[arg(long)]
        seed: Option<String>,
        #[arg(long)]
        xor: Option<String>,
        #[arg(long, default_value = "Secret")]
        keyword: String,
        #[arg(long, default_value = "stego_out.png")]
        out: PathBuf,
    },
    /// Generate invisible text steganography (zero-width Unicode, SNOW whitespace, or Steg-of-the-Dump homoglyphs)
    EncodeText {
        /// Secret text message
        #[arg(long)]
        secret: String,
        /// Optional cover text (uses default text if omitted)
        #[arg(long)]
        cover: Option<String>,
        /// Method: zw | snow | homoglyph
        #[arg(long, default_value = "zw")]
        method: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Generate WAV audio steganography (spectrogram painting, Morse, DTMF, or 16-bit PCM LSB)
    EncodeAudio {
        /// Payload text or digits
        #[arg(long)]
        secret: String,
        /// Method: spec | morse | dtmf | lsb
        #[arg(long, default_value = "spec")]
        method: String,
        #[arg(long)]
        cover: Option<PathBuf>,
        #[arg(long)]
        reverse: bool,
        #[arg(long, default_value_t = 1)]
        lsb_bits: usize,
        #[arg(long, default_value = "stego_audio.wav")]
        out: PathBuf,
    },
}

fn parse_bits_arg(spec: &str) -> (u8, u8, u8, u8) {
    let (mut r, mut g, mut b, mut a) = (0u8, 0u8, 0u8, 0u8);
    for token in spec.split(',') {
        let t = token.trim().to_ascii_lowercase();
        if t.len() < 2 {
            continue;
        }
        let bit: u8 = match t[1..].parse() {
            Ok(v) if v < 8 => v,
            _ => continue,
        };
        match &t[0..1] {
            "r" => r |= 1 << bit,
            "g" => g |= 1 << bit,
            "b" => b |= 1 << bit,
            "a" => a |= 1 << bit,
            _ => {}
        }
    }
    (r, g, b, a)
}

fn parse_channel_order(order: &str) -> [usize; 4] {
    match order.to_ascii_lowercase().as_str() {
        "bgr" | "bgra" => [2, 1, 0, 3],
        "argb" => [3, 0, 1, 2],
        "gbr" | "gbra" => [1, 2, 0, 3],
        _ => [0, 1, 2, 3],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        None => {
            let options = eframe::NativeOptions {
                viewport: eframe::egui::ViewportBuilder::default()
                    .with_inner_size([1360.0, 860.0])
                    .with_drag_and_drop(true),
                ..Default::default()
            };
            let initial = cli.file.clone();
            eframe::run_native(
                "stegsolve-rs — CTF Steganography & Forensics Suite",
                options,
                Box::new(move |_cc| Ok(Box::new(gui::StegSolveApp::new(initial)))),
            )?;
        }
        Some(Commands::Inspect { file }) => {
            println!("File: {}", file.display());
            let loaded = load_image_frames(&file);
            let raw_fallback = if loaded.is_err() {
                std::fs::read(&file)?
            } else {
                Vec::new()
            };

            let (png_rep, jpeg_rep, gif_rep) = match &loaded {
                Ok((frames, audit)) => {
                    println!(
                        "Format: {} | Dimensions: {}x{} | Frames: {} | Size: {} bytes",
                        audit.format_name,
                        audit.width,
                        audit.height,
                        frames.len(),
                        audit.file_size
                    );
                    println!("Trailing bytes after EOF: {}", audit.trailing_bytes);
                    if audit.trailing_bytes > 0 {
                        println!("Trailing preview: {}", audit.trailing_preview);
                    }
                    if !audit.chi_square.is_empty() {
                        println!("Chi-Square LSB Steganalysis (PoV):");
                        for c in &audit.chi_square {
                            println!(
                                "  - {:5}: chi2_25%={:.2} chi2_full={:.2} lsb1={:.1}% -> {}",
                                c.channel_name,
                                c.chi_sq_prefix25,
                                c.chi_sq_full,
                                c.lsb_bias_ratio * 100.0,
                                c.verdict
                            );
                        }
                    }
                    if !audit.lsb_matching.is_empty() {
                        println!("LSB Matching (±1 HCF-COM) Diagnostic:");
                        for m in &audit.lsb_matching {
                            println!(
                                "  - {:5}: hcf_com={:.2} adj_even={:.1}% -> {}",
                                m.channel_name,
                                m.hcf_com,
                                m.adj_even_ratio * 100.0,
                                m.verdict
                            );
                        }
                    }
                    for ts in &audit.text_stego {
                        println!("[{}] ({}): {}", ts.kind, ts.mapping, ts.decoded);
                    }
                    (
                        audit.png_report.clone(),
                        audit.jpeg_report.clone(),
                        audit.gif_delays.clone(),
                    )
                }
                Err(e) => {
                    println!("Pixel decode warning (running raw structural forensics): {e}");
                    if let Some((rw, rh)) = bruteforce_ihdr_dimensions(&raw_fallback, 8192, 2000) {
                        println!("IHDR CRC Match Found! Suggested true dimensions: {rw}x{rh} (run `repair-png`)");
                    }
                    (
                        analyze_png(&raw_fallback),
                        analyze_jpeg(&raw_fallback),
                        audit_gif_delays(&raw_fallback),
                    )
                }
            };

            if let Some(ref png) = png_rep {
                println!("PNG Chunks ({}):", png.chunks.len());
                for ch in &png.chunks {
                    let crc_tag = if ch.crc_valid { "OK" } else { "CRC MISMATCH!" };
                    let note = ch.decoded_note.as_deref().unwrap_or("");
                    println!(
                        "  [{}] @0x{:X} {} ({} B) [{}] {}",
                        ch.index, ch.offset, ch.kind, ch.length, crc_tag, note
                    );
                }
                if png.idat_zlib_failed {
                    println!("ALERT: IDAT zlib stream failed to inflate — IDAT chunks may be shuffled! Run `reorder-png`.");
                }
                if !png.plte_entries.is_empty() && !png.plte_lsb_preview.is_empty() {
                    println!("PLTE Palette LSBs: {}", png.plte_lsb_preview);
                }
                if !png.idat_slack_bytes.is_empty() {
                    println!(
                        "ALERT: {} slack bytes after zlib stream inside IDAT!",
                        png.idat_slack_bytes.len()
                    );
                    println!(
                        "  IDAT Slack Preview: {}",
                        crypto_carve::ascii_preview(&png.idat_slack_bytes[..png.idat_slack_bytes.len().min(120)])
                    );
                    for m in scan_magic_signatures(&png.idat_slack_bytes) {
                        println!("  [IDAT Slack {}] {}: {}", m.kind, m.details, m.preview);
                    }
                    if let Some(xor_best) = bruteforce_single_byte_xor(&png.idat_slack_bytes, 1).into_iter().next() {
                        if xor_best.key[0] != 0 && xor_best.score >= 4500 {
                            println!(
                                "  [IDAT Slack XOR 0x{:02X}] {}",
                                xor_best.key[0], xor_best.preview
                            );
                        }
                    }
                }
                if let Some(ref raw_f) = png.filter_raw_ascii {
                    println!("IDAT Scanline Filter-Byte ASCII: {raw_f}");
                }
                if let Some(ref bit_f) = png.filter_bitstream_ascii {
                    println!("IDAT Scanline Filter-Byte Bitstream: {bit_f}");
                }
                if png.apng_frames_count > 0 {
                    println!("APNG fcTL frames detected: {}", png.apng_frames_count);
                    for cand in &png.apng_delay_candidates {
                        println!("  [APNG Delay] {cand}");
                    }
                }
                for note in &png.text_notes {
                    println!("  [PNG Metadata] {note}");
                }
                if let Some(ref ex) = png.exif {
                    println!("PNG eXIf Metadata ({} tags):", ex.tags.len());
                    for t in &ex.tags {
                        println!("  [{}] {}: {}", t.ifd, t.name, t.value);
                    }
                    if let Some((lat, lon)) = ex.gps_decimal {
                        println!("  [GPS] Coordinates: {lat:.6}, {lon:.6}");
                    }
                }
            }

            if let Ok((frames, _)) = load_image_frames(&file) {
                if let Some(frame0) = frames.first() {
                    if let Some(mic) = detect_printer_tracking_dots(frame0) {
                        println!(
                            "[Printer Tracking Dots (MIC)] {} (grid @({}, {}) step={}x{})",
                            mic.formatted, mic.origin_x, mic.origin_y, mic.step_x, mic.step_y
                        );
                    }
                }
            }

            if let Some(ref jpg) = jpeg_rep {
                println!(
                    "JPEG Markers ({}, EOI count={}):",
                    jpg.markers.len(),
                    jpg.embedded_eoi_count
                );
                for mk in &jpg.markers {
                    println!("  @0x{:X} {} ({} B) {}", mk.offset, mk.name, mk.length, mk.note);
                }
                for c in &jpg.com_comments {
                    println!("  [JPEG COM] {c}");
                }
                if let Some(ref dqt) = jpg.dqt_tables_lsb_ascii {
                    println!("  [JPEG DQT LSB ASCII] {dqt}");
                }
                for h in &jpg.post_eoi_hits {
                    println!("  [JPEG Post-EOI {}] {}: {}", h.kind, h.details, h.preview);
                }
                for ts in &jpg.text_stego_hits {
                    println!("  [JPEG TextStego {} ({})]: {}", ts.kind, ts.mapping, ts.decoded);
                }
                for xn in &jpg.xmp_notes {
                    println!("  [JPEG XMP] {xn}");
                }
                if let Some(ref ex) = jpg.exif {
                    println!("JPEG EXIF Metadata ({} tags):", ex.tags.len());
                    for t in &ex.tags {
                        println!("  [{}] {}: {}", t.ifd, t.name, t.value);
                    }
                    if let Some((lat, lon)) = ex.gps_decimal {
                        println!("  [GPS] Coordinates: {lat:.6}, {lon:.6}");
                    }
                }
                for th in &jpg.embedded_thumbnails {
                    let dims = th
                        .dimensions
                        .map(|(w, h)| format!("{w}x{h}"))
                        .unwrap_or_else(|| "?".into());
                    println!(
                        "  [Embedded EXIF Thumbnail depth={} @0x{:X}] {dims} ({} B)",
                        th.depth,
                        th.offset_in_parent,
                        th.raw_bytes.len()
                    );
                    for c in &th.com_comments {
                        println!("    [COM] {c}");
                    }
                    for n in &th.exif_notes {
                        println!("    [EXIF] {n}");
                    }
                }
                if let Ok(raw_jpg) = std::fs::read(&file) {
                    if let Ok((dump, stats)) = decode_and_audit_jpeg_dct(&raw_jpg) {
                        println!(
                            "JPEG Raw DCT Coefficients: {}x{} | {} 8x8 blocks | {} non-zero AC | |1|={} |2|={} | JSteg PoV={:.3} | F5 ratio={:.3}",
                            dump.width,
                            dump.height,
                            stats.total_blocks,
                            stats.nonzero_ac_count,
                            stats.abs1_count,
                            stats.abs2_count,
                            stats.jsteg_pov_ratio,
                            stats.f5_shrinkage_ratio
                        );
                        println!("  AC Hist [-4..+4]: {:?}", stats.ac_hist_neg4_pos4);
                        println!("  DCT Verdict: {}", stats.verdict);
                        for ah in &stats.auto_hits {
                            println!("  [JPEG DCT Hit] {ah}");
                        }
                    }
                }
            }

            if let Some(ref gd) = gif_rep {
                println!(
                    "GIF Frame Delays ({} frames, distinct {:?} ms): {:?}",
                    gd.delays_ms.len(),
                    gd.distinct_ms,
                    &gd.delays_ms[..gd.delays_ms.len().min(32)]
                );
                for cand in &gd.decoded_candidates {
                    println!("  [GIF Timing Candidate] {cand}");
                }
            }

            if let Ok((ref frames, _)) = loaded {
                let hits = auto_scan_lsb(&frames[0]);
                if hits.is_empty() {
                    println!("Auto-LSB scan: no obvious printable ASCII/magic hits found.");
                } else {
                    println!("Auto-LSB scan hits:");
                    for (preset, runs) in hits {
                        println!("  [{preset}]");
                        for r in runs {
                            println!("    {r}");
                        }
                    }
                }
            }
        }
        Some(Commands::RepairPng { file, max_dim, out }) => {
            let raw = std::fs::read(&file)?;
            let found = bruteforce_ihdr_dimensions(&raw, max_dim.saturating_mul(4), max_dim)
                .ok_or("Could not find matching Width/Height for stored IHDR CRC within search range")?;
            println!("Found matching IHDR dimensions for CRC: {}x{}", found.0, found.1);
            let repaired = repair_png_ihdr(&raw, found.0, found.1)?;
            std::fs::write(&out, &repaired)?;
            println!("Saved repaired PNG to {}", out.display());
        }
        Some(Commands::ReorderPng { file, out }) => {
            let raw = std::fs::read(&file)?;
            let (rebuilt, order) = reorder_shuffled_idat_png(&raw)?;
            std::fs::write(&out, &rebuilt)?;
            println!("Reordered IDAT chunks {:?} -> {}", order, out.display());
        }
        Some(Commands::RecoverPalette {
            file,
            out_gray,
            out_lsb,
        }) => {
            let raw = std::fs::read(&file)?;
            let (gray, lsb) = recover_indexed_png_views(&raw)
                .ok_or("File must be an 8-bit non-interlaced indexed PNG (color_type=3)")?;
            gray.save(&out_gray)?;
            lsb.save(&out_lsb)?;
            println!(
                "Saved indexed palette recovery maps to {} and {}",
                out_gray.display(),
                out_lsb.display()
            );
        }
        Some(Commands::Planes { file, out }) => {
            let (frames, _) = load_image_frames(&file)?;
            std::fs::create_dir_all(&out)?;
            let modes = PlaneMode::all();
            let base = &frames[0];
            modes.par_iter().for_each(|m| {
                let img = render_plane(base, *m);
                let dst = out.join(format!("{}.png", m.slug()));
                let _ = img.save(dst);
            });
            println!("Exported {} planes to {}", modes.len(), out.display());
        }
        Some(Commands::Extract {
            file,
            bits,
            order,
            col_major,
            traversal,
            seed,
            str_seed,
            rgb_parity,
            lsb_bytes,
            xor_bruteforce,
            carve,
            max_bytes,
            out,
        }) => {
            let (frames, _) = load_image_frames(&file)?;
            let (r_mask, g_mask, b_mask, a_mask) = parse_bits_arg(&bits);
            let trav = if col_major {
                PixelTraversal::ColumnMajor
            } else {
                PixelTraversal::from_name(&traversal, seed)
                    .ok_or_else(|| format!("Unknown traversal '{traversal}'"))?
            };
            let cfg = LsbConfig {
                r_mask,
                g_mask,
                b_mask,
                a_mask,
                channel_order: parse_channel_order(&order),
                msb_first_bytes: !lsb_bytes,
                traversal: trav,
                rgb_parity_mode: rgb_parity,
                max_bytes,
                ..Default::default()
            };
            let bytes = if let Some(ref pass) = str_seed {
                let mut rng = PyMt19937::seed_str(pass);
                extract_lsb_with_rng(&frames[0], &cfg, &mut rng, max_bytes)
            } else {
                extract_lsb_bytes(&frames[0], &cfg)
            };
            if let Some(out_path) = out {
                std::fs::write(&out_path, &bytes)?;
                println!("Saved {} bytes to {}", bytes.len(), out_path.display());
            }
            for run in extract_printable_runs(&bytes, 5).into_iter().take(25) {
                println!("{run}");
            }
            if carve {
                for hit in scan_magic_signatures(&bytes) {
                    println!("[CARVE {}] {}: {}", hit.kind, hit.details, hit.preview);
                }
            }
            if xor_bruteforce {
                for cand in bruteforce_single_byte_xor(&bytes, 5) {
                    println!(
                        "[XOR key=0x{:02X} score={}] {}",
                        cand.key[0], cand.score, cand.preview
                    );
                }
            }
        }
        Some(Commands::CrackSeed {
            file,
            bits,
            order,
            min_seed,
            max_seed,
            wordlist,
            around_ts,
            window_sec,
            xor,
            prefix_bytes,
        }) => {
            let (frames, _) = load_image_frames(&file)?;
            let (r_mask, g_mask, b_mask, a_mask) = parse_bits_arg(&bits);
            let cfg = LsbConfig {
                r_mask,
                g_mask,
                b_mask,
                a_mask,
                channel_order: parse_channel_order(&order),
                ..Default::default()
            };
            let hit_opt = if let Some(wl_path) = wordlist {
                let text = std::fs::read_to_string(&wl_path)?;
                let words: Vec<String> = text.lines().map(|l| l.trim_end_matches('\r').to_string()).filter(|l| !l.is_empty()).collect();
                println!("Cracking CPython MT19937 wordlist ({} words, bits={bits}, xor={xor})...", words.len());
                crack_mt19937_lsb_wordlist(&frames[0], &cfg, &words, xor, prefix_bytes)
            } else {
                let (lo, hi) = if let Some(ts) = around_ts {
                    (ts.saturating_sub(window_sec), ts.saturating_add(window_sec))
                } else {
                    (min_seed, max_seed)
                };
                println!("Cracking CPython MT19937 seeds {lo}..={hi} (bits={bits}, xor={xor})...");
                crack_mt19937_lsb_seed(&frames[0], &cfg, lo, hi, xor, prefix_bytes)
            };
            if let Some(hit) = hit_opt {
                println!(
                    "[CRACKED] seed={} xor_key=0x{:02X} -> {}",
                    hit.seed_label, hit.xor_key, hit.preview
                );
            } else {
                println!("No MT19937 seed matched.");
            }
        }
        Some(Commands::CrackPrngXor {
            file,
            prefix,
            min_seed,
            max_seed,
            wordlist,
            around_ts,
            window_sec,
            out,
        }) => {
            let cipher = std::fs::read(&file)?;
            let pref_bytes = prefix.as_bytes();
            let hit = if let Some(wl_path) = wordlist {
                let text = std::fs::read_to_string(&wl_path)?;
                let words: Vec<String> = text.lines().map(|l| l.trim_end_matches('\r').to_string()).filter(|l| !l.is_empty()).collect();
                crack_mt19937_xor_stream_wordlist(
                    &cipher,
                    &[pref_bytes, b"flag{", b"CTF{", b"\x89PNG", b"PK\x03\x04"],
                    &words,
                )
            } else {
                let (lo, hi) = if let Some(ts) = around_ts {
                    (ts.saturating_sub(window_sec), ts.saturating_add(window_sec))
                } else {
                    (min_seed, max_seed)
                };
                crack_mt19937_xor_stream(
                    &cipher,
                    &[pref_bytes, b"flag{", b"CTF{", b"\x89PNG", b"PK\x03\x04"],
                    lo,
                    hi,
                )
            }
            .ok_or("No matching CPython PRNG XOR keystream seed found")?;
            println!("[CRACKED PRNG XOR] seed={} -> {}", hit.seed_label, hit.preview);
            if let Some(p) = out {
                std::fs::write(&p, &hit.bytes)?;
                println!("Saved {} decrypted bytes to {}", hit.bytes.len(), p.display());
            }
        }
        Some(Commands::Pvd {
            file,
            channel,
            zigzag,
            max_bytes,
            out,
        }) => {
            let (frames, _) = load_image_frames(&file)?;
            let bytes = if !zigzag && channel == 0 {
                if let Some((label, hit_bytes)) = auto_scan_pvd(&frames[0]).into_iter().next() {
                    println!("[AUTO-DETECTED] {label}");
                    hit_bytes.into_iter().take(max_bytes).collect()
                } else {
                    extract_pvd_bytes_with_opts(&frames[0], channel, false, max_bytes)
                }
            } else {
                extract_pvd_bytes_with_opts(&frames[0], channel, zigzag, max_bytes)
            };
            if let Some(p) = out {
                std::fs::write(&p, &bytes)?;
                println!("Saved {} PVD bytes to {}", bytes.len(), p.display());
            }
            for run in extract_printable_runs(&bytes, 4).into_iter().take(20) {
                println!("{run}");
            }
            for hit in scan_magic_signatures(&bytes).into_iter().take(10) {
                println!("[PVD CARVE {}] {}: {}", hit.kind, hit.details, hit.preview);
            }
        }
        Some(Commands::Emd {
            file,
            channel,
            group_size,
            digits_per_char,
            lsb_first,
            max_bytes,
            out,
        }) => {
            let (frames, _) = load_image_frames(&file)?;
            let bytes = if digits_per_char == 0 {
                if let Some((label, hit_bytes)) = auto_scan_emd(&frames[0]).into_iter().next() {
                    println!("[AUTO-DETECTED] {label}");
                    hit_bytes.into_iter().take(max_bytes).collect()
                } else {
                    extract_emd_bytes(&frames[0], channel, group_size, 3, !lsb_first, max_bytes)
                }
            } else {
                extract_emd_bytes(
                    &frames[0],
                    channel,
                    group_size,
                    digits_per_char,
                    !lsb_first,
                    max_bytes,
                )
            };
            if let Some(p) = out {
                std::fs::write(&p, &bytes)?;
                println!("Saved {} EMD bytes to {}", bytes.len(), p.display());
            }
            for run in extract_printable_runs(&bytes, 4).into_iter().take(20) {
                println!("{run}");
            }
            for hit in scan_magic_signatures(&bytes).into_iter().take(10) {
                println!("[EMD CARVE {}] {}: {}", hit.kind, hit.details, hit.preview);
            }
        }
        Some(Commands::PrinterDots { file, out_vis }) => {
            let (frames, _) = load_image_frames(&file)?;
            if let Some(vis_path) = out_vis {
                let vis = render_yellow_dots_heatmap(&frames[0]);
                vis.save(&vis_path)?;
                println!("Saved amplified yellow-dot map to {}", vis_path.display());
            }
            if let Some(mic) = detect_printer_tracking_dots(&frames[0]) {
                println!(
                    "MIC Decoded: {} (origin=({}, {}), step={}x{})",
                    mic.formatted, mic.origin_x, mic.origin_y, mic.step_x, mic.step_y
                );
                println!(
                    "  Time: {:02}:{:02} | Date: {:02}/{:02}/{:04} | Serial: {}",
                    mic.hour, mic.minute, mic.day, mic.month, mic.year, mic.serial
                );
            } else {
                println!("No 15x8 Xerox DocuColor yellow tracking dot grid detected.");
            }
        }
        Some(Commands::Entropy { file, window }) => {
            let raw = std::fs::read(&file)?;
            let regions = scan_binary_entropy(&raw, window);
            println!(
                "Scanned {} bytes (window={}): {} high-entropy (>=7.20 b/B) regions",
                raw.len(),
                window,
                regions.len()
            );
            for r in regions.into_iter().take(25) {
                println!("  @0x{:06X} ({} B): entropy={:.3} bits/byte", r.offset, r.length, r.entropy);
            }
        }
        Some(Commands::TextStego { file }) => {
            let raw = std::fs::read(&file)?;
            let hits = detect_text_stego(&raw);
            if hits.is_empty() {
                println!("No zero-width Unicode or SNOW whitespace payloads found.");
            } else {
                for h in hits {
                    println!("[{}] ({}): {}", h.kind, h.mapping, h.decoded);
                }
            }
        }
        Some(Commands::Carve { file }) => {
            let data = std::fs::read(&file)?;
            println!("Scanning {} bytes in {}...", data.len(), file.display());
            let hits = scan_magic_signatures(&data);
            for h in &hits {
                println!("[MAGIC {}] {} | {}", h.kind, h.details, h.preview);
            }
            if let Some(decoded_bits) = decode_bitstring_ascii(&data) {
                println!(
                    "Bitstring ASCII decoded ({} B): {}",
                    decoded_bits.len(),
                    crypto_carve::ascii_preview(&decoded_bits[..decoded_bits.len().min(120)])
                );
            }
            for ts in detect_text_stego(&data) {
                println!("[TEXT STEGO {}] ({}): {}", ts.kind, ts.mapping, ts.decoded);
            }
            println!("Top single-byte XOR candidates:");
            for c in bruteforce_single_byte_xor(&data, 5) {
                println!("  key=0x{:02X} score={} | {}", c.key[0], c.score, c.preview);
            }
            if data.len() >= 24 {
                let multi = crack_repeating_xor(&data, 40, 3);
                if !multi.is_empty() {
                    println!("Top multi-byte repeating XOR candidates (IoC):");
                    for c in multi {
                        let key_hex: String = c.key.iter().map(|b| format!("{b:02X}")).collect();
                        let key_txt: String = c
                            .key
                            .iter()
                            .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
                            .collect();
                        println!(
                            "  len={} key=hex:{} ('{}') score={} | {}",
                            c.key.len(),
                            key_hex,
                            key_txt,
                            c.score,
                            c.preview
                        );
                    }
                }
            }
        }
        Some(Commands::Combine {
            img_a,
            img_b,
            op,
            out,
        }) => {
            let (fa, _) = load_image_frames(&img_a)?;
            let (fb, _) = load_image_frames(&img_b)?;
            let cop = CombineOp::from_name(&op)
                .ok_or_else(|| format!("Unknown combine op '{op}'. Use xor|absdiff|add|sub|and|or|amp"))?;
            let res = combine_images(&fa[0], &fb[0], cop);
            res.save(&out)?;
            println!("Saved combined image ({}) to {}", cop.label(), out.display());
        }
        Some(Commands::FramesCombine { gif, op, out }) => {
            let (frames, _) = load_image_frames(&gif)?;
            let mop = match op.to_ascii_lowercase().as_str() {
                "xor" => MultiFrameOp::XorAll,
                "or" => MultiFrameOp::OrAll,
                "and" => MultiFrameOp::AndAll,
                "diff" => MultiFrameOp::MaxDiff,
                _ => return Err(format!("Unknown frames op '{op}'. Use xor|or|and|diff").into()),
            };
            let img = combine_all_frames(&frames, mop).ok_or("No frames loaded")?;
            img.save(&out)?;
            println!(
                "Combined {} frames using '{}' -> {}",
                frames.len(),
                mop.label(),
                out.display()
            );
        }
        Some(Commands::Spectrogram {
            wav,
            fft,
            mode,
            log,
            min_db,
            out,
        }) => {
            let view_mode = match mode.to_ascii_lowercase().as_str() {
                "mono" => AudioViewMode::Mono,
                "left" => AudioViewMode::Left,
                "right" => AudioViewMode::Right,
                "diff" | "lr" => AudioViewMode::LeftMinusRight,
                "phase" => AudioViewMode::PhaseSpectrum,
                "phasediff" => AudioViewMode::PhaseDiff,
                _ => {
                    return Err(
                        format!("Unknown mode '{mode}'. Use mono|left|right|diff|phase|phasediff")
                            .into(),
                    );
                }
            };
            let spec = generate_wav_spectrogram_with_opts(
                &wav,
                SpectrogramOptions {
                    fft_size: fft,
                    mode: view_mode,
                    log_freq: log,
                    min_db,
                },
            )?;
            spec.save(&out)?;
            println!(
                "Saved {}x{} spectrogram ({}) to {}",
                spec.width(),
                spec.height(),
                view_mode.label(),
                out.display()
            );
        }
        Some(Commands::AudioAudit {
            wav,
            lsb_bits,
            max_bytes,
            out_lsb,
        }) => {
            let loaded = load_wav_data(&wav)?;
            println!(
                "Audio [{}]: {} Hz | {} ch | {} bits/sample | {} mono samples ({:.2}s)",
                loaded.container_format,
                loaded.sample_rate,
                loaded.channels,
                loaded.bits_per_sample,
                loaded.mono.len(),
                loaded.mono.len() as f32 / loaded.sample_rate.max(1) as f32
            );
            for note in &loaded.raw_findings {
                println!("  [AUDIO AUDIT] {note}");
            }
            let lr_rms = (loaded.diff_lr.iter().map(|v| v * v).sum::<f32>()
                / loaded.diff_lr.len().max(1) as f32)
                .sqrt();
            println!("Stereo L-R differential RMS: {lr_rms:.5}");

            let dtmf_mono = decode_wav_dtmf(&loaded.mono, loaded.sample_rate);
            let dtmf_diff = if loaded.channels > 1 && lr_rms > 1e-4 {
                decode_wav_dtmf(&loaded.diff_lr, loaded.sample_rate)
            } else {
                String::new()
            };
            println!(
                "DTMF Digits (Mono): {}",
                if dtmf_mono.is_empty() { "(none detected)" } else { &dtmf_mono }
            );
            if !dtmf_diff.is_empty() {
                println!("DTMF Digits (L-R Diff): {dtmf_diff}");
            }

            let (morse_raw, morse_text) = decode_wav_morse(&loaded.mono, loaded.sample_rate);
            if !morse_raw.is_empty() {
                println!("Morse Raw (Mono):  {morse_raw}");
                println!("Morse Text (Mono): {morse_text}");
            } else if loaded.channels > 1 && lr_rms > 1e-4 {
                let (dr, dt) = decode_wav_morse(&loaded.diff_lr, loaded.sample_rate);
                if !dr.is_empty() {
                    println!("Morse Raw (L-R Diff):  {dr}");
                    println!("Morse Text (L-R Diff): {dt}");
                } else {
                    println!("Morse Code: (none detected)");
                }
            } else {
                println!("Morse Code: (none detected)");
            }

            if !loaded.raw_int_samples.is_empty() {
                let lsb = extract_wav_lsb(
                    &loaded.raw_int_samples,
                    lsb_bits,
                    true,
                    None,
                    max_bytes,
                );
                if let Some(p) = out_lsb {
                    std::fs::write(&p, &lsb)?;
                    println!("Saved {} WAV LSB bytes to {}", lsb.len(), p.display());
                }
                for r in extract_printable_runs(&lsb, 6).into_iter().take(10) {
                    println!("[WAV LSB ASCII] {r}");
                }
                for h in scan_magic_signatures(&lsb).into_iter().take(5) {
                    println!("[WAV LSB MAGIC {}] {} | {}", h.kind, h.details, h.preview);
                }
            }
            if let Some(fsk) = decode_wav_fsk(&loaded.mono, loaded.sample_rate) {
                println!(
                    "FSK Signal Detected: {:.0}/{:.0} Hz | bit={:.2} ms ({:.1} baud)",
                    fsk.freq_pair.0, fsk.freq_pair.1, fsk.bit_duration_ms, fsk.baud_rate
                );
                for cand in fsk.candidates {
                    println!("  [FSK] {cand}");
                }
            }
        }
        Some(Commands::CrackXor {
            file,
            max_key,
            top,
            out,
        }) => {
            let data = std::fs::read(&file)?;
            let cands = crack_repeating_xor(&data, max_key, top);
            if cands.is_empty() {
                println!("No repeating XOR key recovered (input {} bytes).", data.len());
            } else {
                for (idx, c) in cands.iter().enumerate() {
                    let key_hex: String = c.key.iter().map(|b| format!("{b:02X}")).collect();
                    let key_txt: String = c
                        .key
                        .iter()
                        .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
                        .collect();
                    println!(
                        "[#{idx}] len={} key=hex:{} ('{}') score={} | {}",
                        c.key.len(),
                        key_hex,
                        key_txt,
                        c.score,
                        c.preview
                    );
                }
                if let Some(p) = out {
                    std::fs::write(&p, &cands[0].decoded)?;
                    println!(
                        "Saved top decoded payload ({} bytes) to {}",
                        cands[0].decoded.len(),
                        p.display()
                    );
                }
            }
        }
        Some(Commands::JpegDct {
            file,
            jsteg,
            coord,
            comp,
            max_bytes,
            out,
        }) => {
            let raw = std::fs::read(&file)?;
            let (dump, stats) = decode_and_audit_jpeg_dct(&raw)?;
            println!(
                "JPEG Raw DCT: {}x{} | {} blocks | {} non-zero AC | |1|={} |2|={} | JSteg PoV={:.3} | F5 ratio={:.3}",
                dump.width,
                dump.height,
                stats.total_blocks,
                stats.nonzero_ac_count,
                stats.abs1_count,
                stats.abs2_count,
                stats.jsteg_pov_ratio,
                stats.f5_shrinkage_ratio
            );
            println!("AC Hist [-4..+4]: {:?}", stats.ac_hist_neg4_pos4);
            println!("Verdict: {}", stats.verdict);
            for ah in &stats.auto_hits {
                println!("[DCT Hit] {ah}");
            }

            let mut extracted: Option<Vec<u8>> = None;
            if jsteg {
                let bytes = extract_jsteg_ac_lsb(&dump, true, true, max_bytes);
                println!("JSteg AC LSB extracted ({} B):", bytes.len());
                for r in extract_printable_runs(&bytes, 4).into_iter().take(12) {
                    println!("  {r}");
                }
                for h in scan_magic_signatures(&bytes).into_iter().take(5) {
                    println!("  [JSTEG MAGIC {}] {} | {}", h.kind, h.details, h.preview);
                }
                extracted = Some(bytes);
            } else if let Some(ref coord_str) = coord {
                let parts: Vec<usize> = coord_str
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                if parts.len() != 2 || parts[0] >= 8 || parts[1] >= 8 {
                    return Err("Use --coord row,col with indices 0..7 (e.g. --coord 7,7)".into());
                }
                let bytes =
                    extract_dct_coord_lsb(&dump, comp, parts[0], parts[1], true, max_bytes);
                println!(
                    "DCT Coordinate ({},{}) comp={} extracted ({} B):",
                    parts[0],
                    parts[1],
                    comp,
                    bytes.len()
                );
                for r in extract_printable_runs(&bytes, 4).into_iter().take(12) {
                    println!("  {r}");
                }
                extracted = Some(bytes);
            }
            if let (Some(p), Some(bytes)) = (out, extracted) {
                std::fs::write(&p, &bytes)?;
                println!("Saved {} bytes to {}", bytes.len(), p.display());
            }
        }
        Some(Commands::Sstv { wav, mode, out }) => {
            let loaded = load_wav_data(&wav)?;
            let req = SstvMode::from_name(&mode)
                .ok_or_else(|| format!("Unknown SSTV mode '{mode}'. Use auto|martin1|scottie1|robot36"))?;
            let (img, used) = decode_wav_sstv(&loaded.mono, loaded.sample_rate, req)?;
            img.save(&out)?;
            println!(
                "Decoded SSTV ({}, {}x{}) -> {}",
                used.label(),
                img.width(),
                img.height(),
                out.display()
            );
        }
        Some(Commands::Fsk { wav, out }) => {
            let loaded = load_wav_data(&wav)?;
            let fsk = decode_wav_fsk(&loaded.mono, loaded.sample_rate)
                .ok_or("No clear binary FSK carrier pair detected in WAV")?;
            println!(
                "FSK Signal: {:.0}/{:.0} Hz | bit={:.2} ms ({:.1} baud)",
                fsk.freq_pair.0, fsk.freq_pair.1, fsk.bit_duration_ms, fsk.baud_rate
            );
            for (i, c) in fsk.candidates.iter().enumerate() {
                println!("[#{i}] {c}");
            }
            if let (Some(p), Some(first)) = (out, fsk.candidates.first()) {
                std::fs::write(&p, first.as_bytes())?;
                println!("Saved top FSK candidate text to {}", p.display());
            }
        }
        Some(Commands::CrackSteghide {
            file,
            wordlist,
            out,
        }) => {
            let txt = std::fs::read_to_string(&wordlist)?;
            let words: Vec<String> = txt
                .lines()
                .map(|l| l.trim_end_matches('\r').to_string())
                .filter(|l| !l.is_empty())
                .collect();
            if std::process::Command::new("steghide")
                .arg("--version")
                .output()
                .is_err()
            {
                return Err(
                    "External `steghide` binary was not found on PATH. Install steghide to crack passphrase-protected steghide files."
                        .into(),
                );
            }
            let pid = std::process::id();
            let seq = std::sync::atomic::AtomicUsize::new(0);
            let hit = words.par_iter().find_map_any(|pass| {
                let idx = seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let tmp_out = std::env::temp_dir().join(format!("stegsolve_sh_{pid}_{idx}.bin"));
                let output = std::process::Command::new("steghide")
                    .args(["extract", "-sf"])
                    .arg(&file)
                    .args(["-p", pass, "-xf"])
                    .arg(&tmp_out)
                    .arg("-f")
                    .output()
                    .ok()?;
                if output.status.success() {
                    if let Ok(bytes) = std::fs::read(&tmp_out) {
                        let _ = std::fs::remove_file(&tmp_out);
                        return Some((pass.clone(), bytes));
                    }
                }
                let _ = std::fs::remove_file(&tmp_out);
                None
            });
            match hit {
                Some((pass, bytes)) => {
                    std::fs::write(&out, &bytes)?;
                    println!(
                        "[CRACKED STEGHIDE] passphrase='{pass}' -> {} bytes saved to {}",
                        bytes.len(),
                        out.display()
                    );
                }
                None => println!("Checked {} passphrases; none unlocked steghide.", words.len()),
            }
        }
        Some(Commands::EncodeImage {
            secret,
            secret_file,
            cover,
            method,
            bits,
            order,
            seed,
            xor,
            keyword,
            out,
        }) => {
            let payload = if let Some(ref p) = secret_file {
                std::fs::read(p)?
            } else if let Some(ref s) = secret {
                s.as_bytes().to_vec()
            } else {
                return Err("Provide --secret or --secret-file".into());
            };
            let existing_raw = cover.as_ref().and_then(|p| std::fs::read(p).ok());
            let cover_img = if let Some(ref p) = cover {
                load_image_frames(p)?.0.into_iter().next().ok_or("No image frames")?
            } else {
                generate_cover_image(512, 512)
            };
            let xor_key = xor.as_deref().and_then(|t| {
                let s = t.trim().strip_prefix("0x").or_else(|| t.trim().strip_prefix("0X")).unwrap_or(t.trim());
                u8::from_str_radix(s, 16).ok().or_else(|| t.trim().parse::<u8>().ok())
            });
            match method.to_ascii_lowercase().as_str() {
                "lsb" => {
                    let (r_mask, g_mask, b_mask, a_mask) = parse_bits_arg(&bits);
                    let cfg = LsbConfig {
                        r_mask,
                        g_mask,
                        b_mask,
                        a_mask,
                        channel_order: parse_channel_order(&order),
                        ..LsbConfig::default()
                    };
                    let stego = embed_image_lsb(
                        &cover_img,
                        &payload,
                        &cfg,
                        seed.as_deref(),
                        xor_key,
                        secret_file.is_none(),
                    )?;
                    stego.save(&out)?;
                }
                "text" | "ztxt" => {
                    let raw = embed_png_metadata_chunk(
                        &cover_img,
                        existing_raw.as_deref(),
                        &keyword,
                        &String::from_utf8_lossy(&payload),
                        method.eq_ignore_ascii_case("ztxt"),
                    )?;
                    std::fs::write(&out, raw)?;
                }
                "eof" => {
                    let raw = embed_trailing_payload(&cover_img, existing_raw.as_deref(), &payload)?;
                    std::fs::write(&out, raw)?;
                }
                _ => return Err(format!("Unknown image encode method '{method}'. Use lsb|text|ztxt|eof").into()),
            }
            println!("Encoded {} B ({method}) -> {}", payload.len(), out.display());
        }
        Some(Commands::EncodeText {
            secret,
            cover,
            method,
            out,
        }) => {
            let encoded = match method.to_ascii_lowercase().as_str() {
                "zw" | "zerowidth" => {
                    encode_text_zero_width(cover.as_deref().unwrap_or(""), &secret)
                }
                "snow" => encode_text_snow(cover.as_deref().unwrap_or(""), &secret),
                "homoglyph" | "dump" => {
                    encode_text_steg_of_the_dump(&secret, cover.as_deref())?
                }
                _ => return Err(format!("Unknown text encode method '{method}'. Use zw|snow|homoglyph").into()),
            };
            if let Some(p) = out {
                std::fs::write(&p, encoded.as_bytes())?;
                println!("Saved text stego ({} B) to {}", encoded.len(), p.display());
            } else {
                println!("{encoded}");
            }
        }
        Some(Commands::EncodeAudio {
            secret,
            method,
            cover,
            reverse,
            lsb_bits,
            out,
        }) => {
            let cover_wav = match cover {
                Some(ref p) => Some(load_wav_data(p)?),
                None => None,
            };
            let wav = match method.to_ascii_lowercase().as_str() {
                "spec" | "spectrogram" => generate_spectrogram_text_audio(&secret, 44100, reverse),
                "morse" => generate_morse_audio(&secret, 800.0, 60, 16000),
                "dtmf" => generate_dtmf_audio(&secret, 110, 70, 16000),
                "lsb" => embed_wav_lsb(cover_wav.as_ref(), secret.as_bytes(), lsb_bits)?,
                _ => return Err(format!("Unknown audio encode method '{method}'. Use spec|morse|dtmf|lsb").into()),
            };
            write_pcm_wav(&wav, &out)?;
            println!(
                "Generated {} -> {} ({:.2}s)",
                wav.container_format,
                out.display(),
                wav.mono.len() as f32 / wav.sample_rate.max(1) as f32
            );
        }
    }

    Ok(())
}
