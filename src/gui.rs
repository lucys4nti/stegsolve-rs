use crate::audio::{
    AudioViewMode, SpectrogramOptions, WavLoaded, build_transformed_wav, decode_wav_dtmf,
    decode_wav_morse, extract_wav_lsb, inspect_audio_container, load_wav_data,
    render_spectrogram_from_loaded, write_pcm_wav,
};
use crate::audio_digital::{FskResult, SstvMode, decode_wav_fsk, decode_wav_sstv};
use crate::crypto_carve::{
    CarvedHit, XorCandidate, ascii_preview, bruteforce_single_byte_xor, crack_repeating_xor,
    format_hex_dump, scan_magic_signatures, try_zlib_decompress, xor_with_key,
};
use crate::ctf_image::{MultiFrameOp, PixelTraversal, PyMt19937, combine_all_frames};
use crate::encoder::{
    AudioEncodeMethod, ImageEncodeMethod, TextEncodeMethod, embed_image_lsb,
    embed_png_metadata_chunk, embed_trailing_payload, embed_wav_lsb, encode_text_snow,
    encode_text_steg_of_the_dump, encode_text_zero_width, generate_cover_image,
    generate_dtmf_audio, generate_morse_audio, generate_spectrogram_text_audio,
};
use crate::engine::{
    CombineOp, FileAudit, LsbConfig, PlaneMode, auto_scan_lsb, auto_scan_pit_raw, combine_images,
    extract_lsb_bytes, extract_printable_runs, load_image_frames, load_image_frames_from_bytes,
    render_plane,
};
use crate::exif_parser::format_exif_highlights;
use crate::jpeg_dct::{JpegDctStats, decode_and_audit_jpeg_dct, extract_jsteg_ac_lsb};
use crate::png_forensics::{
    PngForensicsReport, analyze_png, bruteforce_ihdr_dimensions, recover_indexed_png_views,
    reorder_shuffled_idat_png, repair_png_ihdr,
};
use crate::ultimate_stego::{
    TextStegoHit, auto_scan_emd, auto_scan_pvd, crack_mt19937_lsb_seed,
    crack_mt19937_lsb_wordlist, crack_mt19937_xor_stream, crack_mt19937_xor_stream_wordlist,
    detect_printer_tracking_dots, detect_text_stego, extract_emd_bytes, extract_lsb_with_rng,
    extract_pvd_bytes_with_opts, scan_binary_entropy,
};
use eframe::egui;
use image::RgbaImage;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeneratorSection {
    Image,
    Text,
    Audio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Planes,
    PngLab,
    Extractor,
    Carver,
    Combiner,
    Spectrogram,
    Generator,
}

pub struct StegSolveApp {
    tab: ActiveTab,

    // Primary image state
    image_path: Option<PathBuf>,
    frames: Vec<RgbaImage>,
    frame_idx: usize,
    audit: Option<FileAudit>,
    auto_hits: Vec<(String, Vec<String>)>,

    // Broken PNG recovery fallback (when image crate rejects corrupted IHDR)
    broken_png_bytes: Option<Vec<u8>>,
    broken_png_report: Option<PngForensicsReport>,
    repaired_png_bytes: Option<Vec<u8>>,

    // Planes state
    modes: Vec<PlaneMode>,
    mode_idx: usize,
    random_seed: u64,
    rendered_rgba: Option<RgbaImage>,
    texture: Option<egui::TextureHandle>,

    // Zoom & cursor inspector
    fit_to_view: bool,
    zoom: f32,
    hover_info: String,

    // Extractor state
    lsb_cfg: LsbConfig,
    channel_preset: usize,
    traversal_preset: usize,
    prng_seed_str: String,
    extracted_bytes: Vec<u8>,
    extracted_ascii: String,
    extracted_runs: Vec<String>,

    // Carver & XOR lab state
    carver_source_label: String,
    carver_bytes: Vec<u8>,
    carver_hits: Vec<CarvedHit>,
    carver_text_hits: Vec<TextStegoHit>,
    xor_top: Vec<XorCandidate>,
    multi_xor_top: Vec<XorCandidate>,
    custom_xor_key: String,
    carver_hex: String,

    // Raw JPEG DCT / JSteg state
    jpeg_dct_stats: Option<JpegDctStats>,
    jpeg_jsteg_bytes: Option<Vec<u8>>,

    // Combiner & Multi-frame state
    second_path: Option<PathBuf>,
    second_img: Option<RgbaImage>,
    combine_op: CombineOp,
    multi_frame_op: MultiFrameOp,

    // Audio WAV stego & spectrogram state
    wav_path: Option<PathBuf>,
    wav_base: Option<WavLoaded>,
    wav_loaded: Option<WavLoaded>,
    wav_error: Option<String>,
    wav_reverse: bool,
    wav_speed: f32,
    spec_opts: SpectrogramOptions,

    // Steganography Generator / Encode Studio state
    gen_section: GeneratorSection,
    gen_img_method: ImageEncodeMethod,
    gen_img_secret: String,
    gen_img_file_bytes: Option<Vec<u8>>,
    gen_img_file_name: String,
    gen_img_chunk_kw: String,
    gen_img_seed: String,
    gen_img_xor: String,
    gen_img_append_null: bool,
    gen_txt_method: TextEncodeMethod,
    gen_txt_cover: String,
    gen_txt_secret: String,
    gen_txt_output: String,
    gen_audio_method: AudioEncodeMethod,
    gen_audio_secret: String,
    gen_audio_reverse: bool,
    gen_audio_lsb_bits: usize,
    wav_dtmf: String,
    wav_morse_raw: String,
    wav_morse_text: String,
    wav_fsk: Option<FskResult>,
    sstv_mode: SstvMode,
    wav_lsb_bits: usize,
    wav_lsb_runs: Vec<String>,

    // Optional automated showcase screenshot capture (only active if STEGSOLVE_DEMO_DIR is set)
    demo_out_dir: Option<PathBuf>,
    demo_root: PathBuf,
    demo_step: usize,
    demo_wait: u8,
    demo_waiting_shot: bool,

    status_msg: String,
}

impl StegSolveApp {
    pub fn new(initial_file: Option<PathBuf>) -> Self {
        let mut app = Self {
            tab: ActiveTab::Planes,
            image_path: None,
            frames: Vec::new(),
            frame_idx: 0,
            audit: None,
            auto_hits: Vec::new(),
            broken_png_bytes: None,
            broken_png_report: None,
            repaired_png_bytes: None,
            modes: PlaneMode::all(),
            mode_idx: 0,
            random_seed: 0x57E6_5017_u64,
            rendered_rgba: None,
            texture: None,
            fit_to_view: true,
            zoom: 1.0,
            hover_info: "Load or drop an image (PNG/BMP/JPG/GIF), broken PNG, or WAV audio file"
                .to_string(),
            lsb_cfg: LsbConfig::default(),
            channel_preset: 0,
            traversal_preset: 0,
            prng_seed_str: "1337".to_string(),
            extracted_bytes: Vec::new(),
            extracted_ascii: String::new(),
            extracted_runs: Vec::new(),
            carver_source_label: "None".to_string(),
            carver_bytes: Vec::new(),
            carver_hits: Vec::new(),
            carver_text_hits: Vec::new(),
            xor_top: Vec::new(),
            multi_xor_top: Vec::new(),
            custom_xor_key: String::new(),
            carver_hex: String::new(),
            jpeg_dct_stats: None,
            jpeg_jsteg_bytes: None,
            second_path: None,
            second_img: None,
            combine_op: CombineOp::Xor,
            multi_frame_op: MultiFrameOp::OrAll,
            wav_path: None,
            wav_base: None,
            wav_loaded: None,
            wav_error: None,
            wav_reverse: false,
            wav_speed: 1.0,
            spec_opts: SpectrogramOptions::default(),
            gen_section: GeneratorSection::Image,
            gen_img_method: ImageEncodeMethod::LsbTraversal,
            gen_img_secret: "flag{custom_stego_secret}".to_string(),
            gen_img_file_bytes: None,
            gen_img_file_name: String::new(),
            gen_img_chunk_kw: "Comment".to_string(),
            gen_img_seed: String::new(),
            gen_img_xor: String::new(),
            gen_img_append_null: true,
            gen_txt_method: TextEncodeMethod::ZeroWidth,
            gen_txt_cover: "Just an ordinary readable cover message for testing.".to_string(),
            gen_txt_secret: "flag{hidden_text}".to_string(),
            gen_txt_output: String::new(),
            gen_audio_method: AudioEncodeMethod::SpectrogramText,
            gen_audio_secret: "CTF{AUDIO}".to_string(),
            gen_audio_reverse: false,
            gen_audio_lsb_bits: 1,
            wav_dtmf: String::new(),
            wav_morse_raw: String::new(),
            wav_morse_text: String::new(),
            wav_fsk: None,
            sstv_mode: SstvMode::Auto,
            wav_lsb_bits: 1,
            wav_lsb_runs: Vec::new(),
            demo_out_dir: std::env::var_os("STEGSOLVE_DEMO_DIR").map(PathBuf::from),
            demo_root: std::env::var_os("STEGSOLVE_DEMO_ROOT")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("../StegBench-300")),
            demo_step: 0,
            demo_wait: 3,
            demo_waiting_shot: false,
            status_msg: "Ready".to_string(),
        };

        if let Some(p) = initial_file {
            app.open_any_file(&p);
        }
        app
    }

    fn open_any_file(&mut self, path: &Path) {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(
            ext.as_str(),
            "wav" | "mp3" | "ogg" | "flac" | "m4a" | "aac" | "aiff"
        ) {
            self.load_wav(path);
            self.tab = ActiveTab::Spectrogram;
        } else if matches!(ext.as_str(), "txt" | "md" | "log" | "csv" | "json" | "xml" | "html" | "bin") {
            if let Ok(raw) = std::fs::read(path) {
                let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                self.send_to_carver(&name, raw);
                self.tab = ActiveTab::Carver;
                self.status_msg = if let Some(first) = self.carver_text_hits.first() {
                    format!("[{}] {}", first.kind, first.decoded)
                } else {
                    format!("Loaded {} into Carver & Text Stego analyzer", name)
                };
            }
        } else {
            self.load_primary_image(path);
        }
    }

    fn load_primary_image(&mut self, path: &Path) {
        match load_image_frames(path) {
            Ok((frames, audit)) => {
                self.broken_png_bytes = None;
                self.broken_png_report = None;
                self.repaired_png_bytes = None;
                self.auto_hits = auto_scan_lsb(&frames[0]);
                self.status_msg = format!(
                    "Loaded {} ({}x{}, {} frame{})",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    audit.width,
                    audit.height,
                    frames.len(),
                    if frames.len() == 1 { "" } else { "s" }
                );
                self.image_path = Some(path.to_path_buf());
                self.frames = frames;
                self.frame_idx = 0;
                self.jpeg_dct_stats = None;
                self.jpeg_jsteg_bytes = None;
                if audit.jpeg_report.is_some() {
                    if let Ok((dump, stats)) = decode_and_audit_jpeg_dct(&audit.raw_bytes) {
                        let jsteg = extract_jsteg_ac_lsb(&dump, true, true, 16384);
                        self.jpeg_dct_stats = Some(stats);
                        self.jpeg_jsteg_bytes = Some(jsteg);
                    }
                }
                self.send_to_carver("Raw File Bytes", audit.raw_bytes.clone());
                self.audit = Some(audit);
                self.mode_idx = 0;
                self.tab = ActiveTab::Planes;
                self.refresh_plane_view(None);
            }
            Err(err) => {
                // Even if decoding failed (e.g., corrupted PNG IHDR), inspect raw PNG structure!
                if let Ok(raw) = std::fs::read(path) {
                    if let Some(rep) = analyze_png(&raw) {
                        self.broken_png_bytes = Some(raw.clone());
                        self.broken_png_report = Some(rep);
                        self.image_path = Some(path.to_path_buf());
                        self.send_to_carver("Broken PNG Raw Bytes", raw);
                        self.tab = ActiveTab::PngLab;
                        self.status_msg = format!(
                            "Image decode failed ({err}), opened PNG / CRC Lab for structural repair!"
                        );
                        return;
                    }
                    if inspect_audio_container(path, &raw).1.is_some() {
                        self.load_wav(path);
                        self.tab = ActiveTab::Spectrogram;
                        return;
                    }
                }
                self.status_msg = err;
            }
        }
    }

    fn load_second_image(&mut self, path: &Path) {
        match load_image_frames(path) {
            Ok((frames, _)) => {
                self.second_path = Some(path.to_path_buf());
                self.second_img = frames.into_iter().next();
                self.status_msg = format!(
                    "Loaded Image B: {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
                self.refresh_combiner(None);
            }
            Err(err) => self.status_msg = err,
        }
    }

    fn load_wav(&mut self, path: &Path) {
        self.wav_path = Some(path.to_path_buf());
        self.wav_error = None;
        self.wav_loaded = None;
        self.wav_base = None;
        self.wav_reverse = false;
        self.wav_speed = 1.0;
        self.texture = None;
        self.rendered_rgba = None;
        match load_wav_data(path) {
            Ok(wav) => {
                self.wav_base = Some(wav.clone());
                if wav.raw_int_samples.is_empty() {
                    self.send_to_carver("Audio Raw File Bytes", wav.raw_bytes.clone());
                }
                self.analyze_loaded_audio(wav, None);
            }
            Err(err) => {
                self.wav_dtmf.clear();
                self.wav_morse_raw.clear();
                self.wav_morse_text.clear();
                self.wav_fsk = None;
                self.wav_lsb_runs.clear();
                if let Ok(raw) = std::fs::read(path) {
                    self.send_to_carver("Unreadable Audio Raw Bytes", raw);
                }
                self.wav_error = Some(err.clone());
                self.status_msg = err;
            }
        }
    }

    fn analyze_loaded_audio(&mut self, wav: WavLoaded, ctx: Option<&egui::Context>) {
        let mut dtmf = decode_wav_dtmf(&wav.mono, wav.sample_rate);
        if dtmf.is_empty() && wav.channels > 1 {
            let diff_dtmf = decode_wav_dtmf(&wav.diff_lr, wav.sample_rate);
            if !diff_dtmf.is_empty() {
                dtmf = format!("{diff_dtmf} (via L-R diff!)");
            }
        }
        self.wav_dtmf = dtmf;
        let (mut m_raw, mut m_txt) = decode_wav_morse(&wav.mono, wav.sample_rate);
        if m_txt.is_empty() && wav.channels > 1 {
            let (dr, dt) = decode_wav_morse(&wav.diff_lr, wav.sample_rate);
            if !dt.is_empty() {
                m_raw = dr;
                m_txt = format!("{dt} (via L-R diff!)");
            }
        }
        self.wav_morse_raw = m_raw;
        self.wav_morse_text = m_txt;
        self.wav_fsk = decode_wav_fsk(&wav.mono, wav.sample_rate);
        if !wav.raw_int_samples.is_empty() {
            let lsb = extract_wav_lsb(
                &wav.raw_int_samples,
                self.wav_lsb_bits,
                true,
                None,
                32768,
            );
            self.wav_lsb_runs = extract_printable_runs(&lsb, 5).into_iter().take(20).collect();
            self.send_to_carver("WAV PCM LSB Bytes", lsb);
        } else {
            self.wav_lsb_runs.clear();
        }
        self.wav_loaded = Some(wav);
        self.rerender_spectrogram(ctx);
    }

    fn apply_audio_transform(&mut self, ctx: &egui::Context) {
        if let Some(base) = self.wav_base.clone() {
            let transformed = build_transformed_wav(&base, self.wav_reverse, self.wav_speed);
            self.analyze_loaded_audio(transformed, Some(ctx));
        }
    }

    fn play_active_audio(&mut self) {
        let Some(ref wav) = self.wav_loaded else {
            return;
        };
        let preview_path = std::env::temp_dir().join("stegsolve_audio_preview.wav");
        if let Err(e) = write_pcm_wav(wav, &preview_path) {
            self.status_msg = e;
            return;
        }
        #[cfg(target_os = "windows")]
        let launch_res = {
            let escaped = preview_path.to_string_lossy().replace('\'', "''");
            let cmd = format!("(New-Object Media.SoundPlayer '{escaped}').PlaySync()");
            std::process::Command::new("powershell")
                .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &cmd])
                .spawn()
        };
        #[cfg(target_os = "macos")]
        let launch_res = std::process::Command::new("afplay")
            .arg(&preview_path)
            .spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let launch_res = std::process::Command::new("aplay")
            .arg(&preview_path)
            .spawn()
            .or_else(|_| std::process::Command::new("paplay").arg(&preview_path).spawn());

        match launch_res {
            Ok(_) => {
                self.status_msg = format!(
                    "Playing {} ({:.2}x{})",
                    wav.container_format,
                    self.wav_speed,
                    if self.wav_reverse { ", Reversed" } else { "" }
                );
            }
            Err(e) => {
                self.status_msg = format!(
                    "Saved WAV to {} (auto-play failed: {e})",
                    preview_path.display()
                );
            }
        }
    }

    fn rerender_spectrogram(&mut self, ctx: Option<&egui::Context>) {
        if let Some(wav) = &self.wav_loaded {
            match render_spectrogram_from_loaded(wav, self.spec_opts) {
                Ok(img) => {
                    self.status_msg = format!(
                        "Spectrogram ({}x{}) | {} | {} Hz | {} ch",
                        img.width(),
                        img.height(),
                        self.spec_opts.mode.label(),
                        wav.sample_rate,
                        wav.channels
                    );
                    if let Some(c) = ctx {
                        self.upload_texture(c, &img);
                    } else {
                        self.texture = None;
                    }
                    self.rendered_rgba = Some(img);
                }
                Err(e) => self.status_msg = e,
            }
        }
    }

    fn send_to_carver(&mut self, label: &str, bytes: Vec<u8>) {
        self.carver_source_label = format!("{label} ({} B)", bytes.len());
        self.carver_hits = scan_magic_signatures(&bytes);
        self.carver_text_hits = detect_text_stego(&bytes);
        self.xor_top = bruteforce_single_byte_xor(&bytes, 5);
        self.multi_xor_top.clear();
        self.carver_hex = format_hex_dump(&bytes, 1024);
        self.carver_bytes = bytes;
    }

    fn run_png_crc_repair(&mut self, ctx: &egui::Context) {
        let raw_opt = self
            .broken_png_bytes
            .clone()
            .or_else(|| self.audit.as_ref().map(|a| a.raw_bytes.clone()));
        let Some(raw) = raw_opt else {
            self.status_msg = "No PNG loaded to repair".to_string();
            return;
        };

        if let Some((w, h)) = bruteforce_ihdr_dimensions(&raw, 16384, 3000) {
            match repair_png_ihdr(&raw, w, h) {
                Ok(fixed_bytes) => {
                    self.repaired_png_bytes = Some(fixed_bytes.clone());
                    if let Ok((frames, audit)) = load_image_frames_from_bytes(fixed_bytes) {
                        self.broken_png_bytes = None;
                        self.broken_png_report = None;
                        self.auto_hits = auto_scan_lsb(&frames[0]);
                        self.frames = frames;
                        self.frame_idx = 0;
                        self.audit = Some(audit);
                        self.mode_idx = 0;
                        self.refresh_plane_view(Some(ctx));
                        self.status_msg =
                            format!("IHDR CRC matched & repaired dimensions to {w}x{h}!");
                    } else {
                        self.broken_png_bytes = self.repaired_png_bytes.clone();
                        self.status_msg = format!(
                            "CRC matched {w}x{h}, patched bytes (use Save Repaired PNG to inspect)"
                        );
                    }
                }
                Err(e) => self.status_msg = e,
            }
        } else {
            self.status_msg =
                "No matching IHDR (W, H) found for stored CRC within search limits".to_string();
        }
    }

    fn run_idat_reorder(&mut self, ctx: &egui::Context) {
        let raw_opt = self
            .repaired_png_bytes
            .clone()
            .or_else(|| self.broken_png_bytes.clone())
            .or_else(|| self.audit.as_ref().map(|a| a.raw_bytes.clone()));
        let Some(raw) = raw_opt else {
            self.status_msg = "No PNG loaded".to_string();
            return;
        };
        match reorder_shuffled_idat_png(&raw) {
            Ok((rebuilt, order)) => {
                self.repaired_png_bytes = Some(rebuilt.clone());
                if let Ok((frames, audit)) = load_image_frames_from_bytes(rebuilt) {
                    self.broken_png_bytes = None;
                    self.broken_png_report = None;
                    self.auto_hits = auto_scan_lsb(&frames[0]);
                    self.frames = frames;
                    self.frame_idx = 0;
                    self.audit = Some(audit);
                    self.mode_idx = 0;
                    self.refresh_plane_view(Some(ctx));
                    self.status_msg = format!("Reordered IDAT chunks {order:?}!");
                } else {
                    self.status_msg = format!("Reordered IDAT chunks {order:?}; save PNG to inspect.");
                }
            }
            Err(e) => self.status_msg = e,
        }
    }

    fn refresh_plane_view(&mut self, ctx: Option<&egui::Context>) {
        if let Some(frame) = self.frames.get(self.frame_idx) {
            let mut mode = self.modes[self.mode_idx];
            if let PlaneMode::RandomColorMap(_) = mode {
                mode = PlaneMode::RandomColorMap(self.random_seed);
            }
            let out = render_plane(frame, mode);
            if let Some(c) = ctx {
                self.upload_texture(c, &out);
            } else {
                self.texture = None;
            }
            self.rendered_rgba = Some(out);
        }
    }

    fn refresh_combiner(&mut self, ctx: Option<&egui::Context>) {
        if let (Some(a), Some(b)) = (self.frames.get(self.frame_idx), self.second_img.as_ref()) {
            let out = combine_images(a, b, self.combine_op);
            if let Some(c) = ctx {
                self.upload_texture(c, &out);
            } else {
                self.texture = None;
            }
            self.rendered_rgba = Some(out);
        }
    }

    fn run_extractor(&mut self) {
        if let Some(frame) = self.frames.get(self.frame_idx) {
            self.lsb_cfg.channel_order = match self.channel_preset {
                0 => [0, 1, 2, 3], // RGBA
                1 => [2, 1, 0, 3], // BGRA
                2 => [3, 0, 1, 2], // ARGB
                _ => [1, 2, 0, 3], // GBRA
            };
            let seed_txt = self.prng_seed_str.trim();
            let seed_num = seed_txt.parse::<u64>().ok();
            let bytes = if self.traversal_preset == 5 && seed_num.is_none() {
                let mut rng = PyMt19937::seed_str(seed_txt);
                self.status_msg = format!("Extracted via CPython str seed '{seed_txt}'");
                extract_lsb_with_rng(frame, &self.lsb_cfg, &mut rng, self.lsb_cfg.max_bytes)
            } else {
                let seed = seed_num.unwrap_or(1337);
                self.lsb_cfg.traversal = match self.traversal_preset {
                    0 => PixelTraversal::RowMajor,
                    1 => PixelTraversal::ColumnMajor,
                    2 => PixelTraversal::ZigZag,
                    3 => PixelTraversal::SpiralInward,
                    4 => PixelTraversal::HilbertCurve,
                    5 => PixelTraversal::PyRandomShuffle(seed),
                    6 => PixelTraversal::SplitMixShuffle(seed),
                    7 => PixelTraversal::RowStep2,
                    8 => PixelTraversal::RowStep3,
                    _ => PixelTraversal::RowStep4,
                };
                extract_lsb_bytes(frame, &self.lsb_cfg)
            };
            let preview_len = bytes.len().min(4096);
            self.extracted_ascii = ascii_preview(&bytes[..preview_len]);
            self.extracted_runs = extract_printable_runs(&bytes, 5).into_iter().take(40).collect();
            if seed_num.is_some() || self.traversal_preset != 5 {
                self.status_msg = format!(
                    "Extracted {} bytes ({})",
                    bytes.len(),
                    self.lsb_cfg.traversal.label()
                );
            }
            self.extracted_bytes = bytes;
        }
    }

    fn upload_texture(&mut self, ctx: &egui::Context, img: &RgbaImage) {
        let color_img = egui::ColorImage::from_rgba_unmultiplied(
            [img.width() as usize, img.height() as usize],
            img.as_raw(),
        );
        self.texture = Some(ctx.load_texture("viewport", color_img, egui::TextureOptions::NEAREST));
    }

    fn step_mode(&mut self, delta: isize, ctx: &egui::Context) {
        let len = self.modes.len() as isize;
        let next = ((self.mode_idx as isize + delta) % len + len) % len;
        self.mode_idx = next as usize;
        self.refresh_plane_view(Some(ctx));
    }

    fn apply_demo_scene(&mut self, ctx: &egui::Context) {
        let sb = self.demo_root.clone();
        match self.demo_step {
            0 => {
                let p = sb.join("challenges/01_lsb_channels/001_r0/challenge.png");
                self.open_any_file(&p);
                self.tab = ActiveTab::Planes;
                self.mode_idx = 0;
                self.refresh_plane_view(Some(ctx));
            }
            1 => {
                if let Some(idx) = self.modes.iter().position(|m| matches!(m, PlaneMode::RedBit(0))) {
                    self.mode_idx = idx;
                    self.refresh_plane_view(Some(ctx));
                }
            }
            2 => {
                if let Some(idx) = self.modes.iter().position(|m| matches!(m, PlaneMode::BlockEntropyMap)) {
                    self.mode_idx = idx;
                    self.refresh_plane_view(Some(ctx));
                }
            }
            3 => {
                let p = sb.join("hard_100/19_ultimate_nightmares/286_nightmare_01/nightmare.png");
                self.open_any_file(&p);
                self.tab = ActiveTab::PngLab;
            }
            4 => {
                self.run_png_crc_repair(ctx);
                self.run_idat_reorder(ctx);
                self.tab = ActiveTab::PngLab;
            }
            5 => {
                self.tab = ActiveTab::Extractor;
                self.lsb_cfg = LsbConfig {
                    r_mask: 1,
                    g_mask: 0,
                    b_mask: 0,
                    a_mask: 0,
                    ..LsbConfig::default()
                };
                if let Some(frame) = self.frames.get(self.frame_idx).cloned() {
                    if let Some(hit) = crack_mt19937_lsb_seed(&frame, &self.lsb_cfg, 0, 5000, true, 64) {
                        self.prng_seed_str = hit.seed_label.clone();
                        self.traversal_preset = 5;
                        self.extracted_ascii = ascii_preview(&hit.bytes);
                        self.extracted_runs = extract_printable_runs(&hit.bytes, 4);
                        self.extracted_bytes = hit.bytes;
                        self.status_msg = format!(
                            "CRACKED MT19937 seed={} xor=0x{:02X}!",
                            hit.seed_label, hit.xor_key
                        );
                    }
                }
            }
            6 => {
                let p = sb.join("hard_100/15_jpeg_forensics/231_jpg_dqt_lsb_01/challenge.jpg");
                self.open_any_file(&p);
                self.tab = ActiveTab::PngLab;
            }
            7 => {
                self.tab = ActiveTab::Carver;
                let pt = b"Here is an intercepted DEFCON transmission with clear English statistics. Inside this ciphertext sits flag{x0rt00l_kas1sk1_i0c_solved} ready for extraction! Additional English prose helps Kasiski Index of Coincidence lock onto key length seven.";
                let key = b"DEFCON!";
                let ct: Vec<u8> = pt.iter().enumerate().map(|(i, &b)| b ^ key[i % key.len()]).collect();
                self.send_to_carver("Encrypted Payload", ct);
                let cands = crack_repeating_xor(&self.carver_bytes, 40, 5);
                if let Some(first) = cands.first() {
                    self.status_msg = format!(
                        "IoC XOR found key len={} (score={})!",
                        first.key.len(),
                        first.score
                    );
                }
                self.multi_xor_top = cands;
            }
            8 => {
                let p = sb.join("challenges/09_animated_gif/147_gif_multiframe_or_02/challenge.gif");
                self.open_any_file(&p);
                self.tab = ActiveTab::Combiner;
                self.multi_frame_op = MultiFrameOp::MaxDiff;
                if let Some(out) = combine_all_frames(&self.frames, MultiFrameOp::MaxDiff) {
                    self.upload_texture(ctx, &out);
                    self.rendered_rgba = Some(out);
                    self.status_msg = format!(
                        "Combined {} frames ({})",
                        self.frames.len(),
                        MultiFrameOp::MaxDiff.label()
                    );
                }
            }
            9 => {
                let p = sb.join("challenges/11_wav_dtmf_morse/176_dtmf_lr_01/challenge.wav");
                self.open_any_file(&p);
                self.tab = ActiveTab::Spectrogram;
                self.spec_opts.mode = AudioViewMode::LeftMinusRight;
                self.rerender_spectrogram(Some(ctx));
            }
            _ => {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}

fn parse_xor_key_input(raw: &str) -> Vec<u8> {
    let trimmed = raw.trim();
    if let Some(hex_part) = trimmed.strip_prefix("hex:") {
        let cleaned: String = hex_part.chars().filter(|c| c.is_ascii_hexdigit()).collect();
        (0..cleaned.len() / 2)
            .filter_map(|i| u8::from_str_radix(&cleaned[i * 2..i * 2 + 2], 16).ok())
            .collect()
    } else {
        trimmed.as_bytes().to_vec()
    }
}

impl eframe::App for StegSolveApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(out_dir) = self.demo_out_dir.clone() {
            let mut captured = None;
            ctx.input(|i| {
                for ev in &i.events {
                    if let egui::Event::Screenshot { image, .. } = ev {
                        captured = Some(image.clone());
                    }
                }
            });
            if let Some(img) = captured {
                let _ = std::fs::create_dir_all(&out_dir);
                let out_path = out_dir.join(format!("shot_{:02}.png", self.demo_step));
                let _ = image::save_buffer(
                    &out_path,
                    img.as_raw(),
                    img.width() as u32,
                    img.height() as u32,
                    image::ColorType::Rgba8,
                );
                self.demo_waiting_shot = false;
                self.demo_step += 1;
                self.demo_wait = 3;
                ctx.request_repaint();
            } else if !self.demo_waiting_shot {
                if self.demo_wait == 3 {
                    self.apply_demo_scene(ctx);
                }
                if self.demo_step <= 9 {
                    if self.demo_wait == 0 {
                        self.demo_waiting_shot = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                            egui::UserData::default(),
                        ));
                    } else {
                        self.demo_wait -= 1;
                    }
                    ctx.request_repaint();
                }
            }
        }

        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(first) = dropped.first() {
            if let Some(p) = &first.path {
                self.open_any_file(p);
            }
        }

        if self.tab == ActiveTab::Planes && !self.frames.is_empty() {
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) {
                self.step_mode(1, ctx);
            } else if ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft)) {
                self.step_mode(-1, ctx);
            }
        }

        if self.texture.is_none() {
            if let Some(img) = self.rendered_rgba.clone() {
                self.upload_texture(ctx, &img);
            }
        }

        // TOP TOOLBAR
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.heading("stegsolve-rs");
                ui.separator();

                if ui.button("Open File...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Images, Audio & Text",
                            &[
                                "png", "bmp", "jpg", "jpeg", "gif", "webp", "tga", "wav", "mp3",
                                "ogg", "flac", "m4a", "aac", "aiff", "txt", "md", "log", "bin",
                            ],
                        )
                        .pick_file()
                    {
                        self.open_any_file(&path);
                    }
                }

                if self.rendered_rgba.is_some() && ui.button("Export PNG...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("PNG", &["png"])
                        .set_file_name("stegsolve_export.png")
                        .save_file()
                    {
                        if let Some(img) = &self.rendered_rgba {
                            match img.save(&path) {
                                Ok(_) => self.status_msg = format!("Saved {}", path.display()),
                                Err(e) => self.status_msg = format!("Save failed: {e}"),
                            }
                        }
                    }
                }

                ui.separator();
                ui.selectable_value(&mut self.tab, ActiveTab::Planes, "Planes & Forensics");
                ui.selectable_value(&mut self.tab, ActiveTab::PngLab, "PNG / CRC Lab");
                ui.selectable_value(&mut self.tab, ActiveTab::Extractor, "LSB & Traversal");
                ui.selectable_value(&mut self.tab, ActiveTab::Carver, "Carver & XOR");
                ui.selectable_value(&mut self.tab, ActiveTab::Combiner, "Combiner / GIF");
                ui.selectable_value(&mut self.tab, ActiveTab::Spectrogram, "Audio / WAV");
                ui.selectable_value(&mut self.tab, ActiveTab::Generator, "Encode / Studio");

                ui.separator();
                ui.checkbox(&mut self.fit_to_view, "Fit");
                if !self.fit_to_view {
                    ui.add(egui::Slider::new(&mut self.zoom, 0.25..=12.0).text("Zoom"));
                }
            });
            ui.add_space(4.0);
        });

        // BOTTOM STATUS BAR
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.separator();
                ui.monospace(&self.hover_info);
            });
        });

        // LEFT CONTROL PANEL
        egui::SidePanel::left("controls").min_width(355.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                ActiveTab::Planes => {
                    ui.heading("Bit Planes & Spatial Views");
                    ui.label(format!("Left/Right arrows flip all {} modes.", self.modes.len()));
                    ui.horizontal(|ui| {
                        if ui.button("< Prev").clicked() && !self.frames.is_empty() {
                            self.step_mode(-1, ctx);
                        }
                        if ui.button("Next >").clicked() && !self.frames.is_empty() {
                            self.step_mode(1, ctx);
                        }
                        if matches!(self.modes[self.mode_idx], PlaneMode::RandomColorMap(_))
                            && ui.button("Re-roll Map").clicked()
                        {
                            self.random_seed =
                                self.random_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            self.refresh_plane_view(Some(ctx));
                        }
                    });

                    ui.label(egui::RichText::new(self.modes[self.mode_idx].label()).strong());

                    if self.frames.len() > 1 {
                        ui.separator();
                        let max_f = self.frames.len() - 1;
                        if ui
                            .add(egui::Slider::new(&mut self.frame_idx, 0..=max_f).text("Frame"))
                            .changed()
                        {
                            self.refresh_plane_view(Some(ctx));
                        }
                    }

                    ui.separator();
                    ui.collapsing(format!("All {} Modes", self.modes.len()), |ui| {
                        for idx in 0..self.modes.len() {
                            let label = self.modes[idx].label();
                            if ui.selectable_label(self.mode_idx == idx, label).clicked() {
                                self.mode_idx = idx;
                                self.refresh_plane_view(Some(ctx));
                            }
                        }
                    });

                    let mut pending_carve_tail: Option<Vec<u8>> = None;
                    let mut pending_thumb_open: Option<(usize, Vec<u8>)> = None;
                    if let Some(audit) = &self.audit {
                        ui.separator();
                        ui.heading("Forensics & Chi-Square PoV");
                        ui.label(format!(
                            "Format: {} | {}x{} | {} bytes",
                            audit.format_name, audit.width, audit.height, audit.file_size
                        ));
                        if audit.trailing_bytes > 0 {
                            ui.colored_label(
                                egui::Color32::from_rgb(245, 158, 11),
                                format!("ALERT: {} trailing bytes after EOF!", audit.trailing_bytes),
                            );
                            ui.monospace(&audit.trailing_preview);
                            if ui.button("Send Trailing Bytes to Carver ->").clicked() {
                                pending_carve_tail = Some(
                                    audit.raw_bytes
                                        [audit.raw_bytes.len().saturating_sub(audit.trailing_bytes)..]
                                        .to_vec(),
                                );
                            }
                        } else {
                            ui.label("Trailing bytes after EOF: 0");
                        }

                        if let Some(ref png) = audit.png_report {
                            if png.exif.is_some() || !png.text_notes.is_empty() {
                                ui.separator();
                                ui.strong("EXIF / PNG Metadata:");
                                for tn in png.text_notes.iter().take(6) {
                                    ui.colored_label(egui::Color32::from_rgb(34, 197, 94), tn);
                                }
                                if let Some(ref ex) = png.exif {
                                    for (k, v) in format_exif_highlights(ex) {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(34, 197, 94),
                                            format!("{k}: {v}"),
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(ref jpg) = audit.jpeg_report {
                            if jpg.exif.is_some() || !jpg.com_comments.is_empty() || !jpg.xmp_notes.is_empty() {
                                ui.separator();
                                ui.strong("EXIF / JPEG Metadata:");
                                for c in &jpg.com_comments {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(34, 197, 94),
                                        format!("COM: {c}"),
                                    );
                                }
                                for xn in &jpg.xmp_notes {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(34, 197, 94),
                                        format!("XMP: {xn}"),
                                    );
                                }
                                if let Some(ref ex) = jpg.exif {
                                    for (k, v) in format_exif_highlights(ex) {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(34, 197, 94),
                                            format!("{k}: {v}"),
                                        );
                                    }
                                }
                            }
                            if !jpg.embedded_thumbnails.is_empty() {
                                let thumbs = jpg.embedded_thumbnails.clone();
                                ui.separator();
                                ui.strong(format!("Nested EXIF Thumbnails ({}):", thumbs.len()));
                                for (idx, th) in thumbs.iter().enumerate() {
                                    let dims = th
                                        .dimensions
                                        .map(|(w, h)| format!("{w}x{h}"))
                                        .unwrap_or_else(|| "?".to_string());
                                    ui.colored_label(
                                        egui::Color32::from_rgb(245, 158, 11),
                                        format!("Depth {} Thumbnail ({dims}, {} B)", th.depth, th.raw_bytes.len()),
                                    );
                                    for c in &th.com_comments {
                                        ui.colored_label(egui::Color32::from_rgb(34, 197, 94), format!("  COM: {c}"));
                                    }
                                    if ui.button(format!("Inspect Thumbnail #{} (depth {})", idx + 1, th.depth)).clicked() {
                                        pending_thumb_open = Some((th.depth, th.raw_bytes.clone()));
                                    }
                                }
                            }
                        }

                        if !audit.chi_square.is_empty() {
                            ui.separator();
                            ui.strong("Chi-Square LSB Anomaly Detector:");
                            for ch in &audit.chi_square {
                                let color = if ch.verdict.starts_with("SUSPICIOUS") {
                                    egui::Color32::from_rgb(239, 68, 68)
                                } else if ch.verdict.starts_with("Borderline") {
                                    egui::Color32::from_rgb(245, 158, 11)
                                } else {
                                    egui::Color32::from_rgb(148, 163, 184)
                                };
                                ui.colored_label(
                                    color,
                                    format!(
                                        "{}: chi2={:.2} (LSB1 {:.1}%) - {}",
                                        ch.channel_name,
                                        ch.chi_sq_prefix25,
                                        ch.lsb_bias_ratio * 100.0,
                                        ch.verdict
                                    ),
                                );
                            }
                        }

                        if !audit.lsb_matching.is_empty() {
                            ui.separator();
                            ui.strong("LSB Matching (±1 HCF-COM):");
                            for m in &audit.lsb_matching {
                                let col = if m.verdict.starts_with("SUSPICIOUS") {
                                    egui::Color32::from_rgb(239, 68, 68)
                                } else {
                                    egui::Color32::from_rgb(148, 163, 184)
                                };
                                ui.colored_label(
                                    col,
                                    format!(
                                        "{}: hcf={:.1} adj_even={:.1}% - {}",
                                        m.channel_name,
                                        m.hcf_com,
                                        m.adj_even_ratio * 100.0,
                                        m.verdict
                                    ),
                                );
                            }
                        }

                        if !audit.text_stego.is_empty() {
                            ui.separator();
                            for ts in &audit.text_stego {
                                ui.colored_label(
                                    egui::Color32::from_rgb(34, 197, 94),
                                    format!("[{}] {}: {}", ts.kind, ts.mapping, ts.decoded),
                                );
                            }
                        }

                        if let Some(gd) = &audit.gif_delays {
                            ui.separator();
                            ui.strong(format!("GIF Delays ({} frames):", gd.delays_ms.len()));
                            ui.monospace(format!("{:?}", &gd.delays_ms[..gd.delays_ms.len().min(24)]));
                            for c in &gd.decoded_candidates {
                                ui.colored_label(egui::Color32::from_rgb(34, 197, 94), c);
                            }
                        }
                    }
                    if let Some(raw_tail) = pending_carve_tail {
                        self.send_to_carver("Trailing EOF Bytes", raw_tail);
                        self.tab = ActiveTab::Carver;
                    }
                    if let Some((depth, raw_thumb)) = pending_thumb_open {
                        let tmp = std::env::temp_dir().join(format!("stegsolve_thumb_d{depth}.jpg"));
                        if std::fs::write(&tmp, &raw_thumb).is_ok() {
                            self.load_primary_image(&tmp);
                        }
                    }

                    if !self.auto_hits.is_empty() {
                        ui.separator();
                        ui.colored_label(
                            egui::Color32::from_rgb(34, 197, 94),
                            "Auto-LSB / Hilbert / XOR Hits:",
                        );
                        for (preset, strings) in &self.auto_hits {
                            ui.strong(preset);
                            for s in strings.iter().take(4) {
                                ui.monospace(s);
                            }
                        }
                    }
                }
                ActiveTab::PngLab => {
                    ui.heading("PNG / JPEG Container & CRC Lab");
                    ui.horizontal(|ui| {
                        if ui.button("Fix IHDR CRC32").clicked() {
                            self.run_png_crc_repair(ctx);
                        }
                        if ui.button("Reorder IDAT Chunks").clicked() {
                            self.run_idat_reorder(ctx);
                        }
                    });
                    if ui.button("Recover Swapped PLTE Index Views (Gray / LSB)").clicked() {
                        let raw_opt = self
                            .broken_png_bytes
                            .clone()
                            .or_else(|| self.audit.as_ref().map(|a| a.raw_bytes.clone()));
                        if let Some(raw) = raw_opt {
                            if let Some((gray, lsb)) = recover_indexed_png_views(&raw) {
                                self.upload_texture(ctx, &lsb);
                                self.rendered_rgba = Some(lsb);
                                self.status_msg = format!(
                                    "Recovered raw PLTE index map ({}x{}) — showing index LSB bit0",
                                    gray.width(),
                                    gray.height()
                                );
                            } else {
                                self.status_msg = "Requires an 8-bit indexed (color_type=3) PNG".to_string();
                            }
                        }
                    }
                    if let Some(rep_bytes) = &self.repaired_png_bytes {
                        if ui.button("Save Repaired PNG...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("PNG", &["png"])
                                .set_file_name("repaired.png")
                                .save_file()
                            {
                                let _ = std::fs::write(&p, rep_bytes);
                                self.status_msg = format!("Saved repaired PNG to {}", p.display());
                            }
                        }
                    }

                    let report_opt = self
                        .broken_png_report
                        .clone()
                        .or_else(|| self.audit.as_ref().and_then(|a| a.png_report.clone()));

                    if let Some(rep) = report_opt {
                        if let Some(ihdr) = &rep.ihdr {
                            let crc_ok = ihdr.stored_crc == ihdr.computed_crc;
                            ui.label(format!(
                                "IHDR: {}x{} | depth {} | color {} | interlace {}",
                                ihdr.width, ihdr.height, ihdr.bit_depth, ihdr.color_type, ihdr.interlace
                            ));
                            ui.colored_label(
                                if crc_ok {
                                    egui::Color32::from_rgb(34, 197, 94)
                                } else {
                                    egui::Color32::from_rgb(239, 68, 68)
                                },
                                format!(
                                    "IHDR CRC: stored=0x{:08X} calc=0x{:08X}",
                                    ihdr.stored_crc, ihdr.computed_crc
                                ),
                            );
                        }

                        ui.separator();
                        ui.strong(format!("IDAT Zlib Stream ({} B compressed -> {} B raw):", rep.idat_total_bytes, rep.idat_decompressed_bytes));
                        if !rep.idat_slack_bytes.is_empty() {
                            ui.colored_label(
                                egui::Color32::from_rgb(245, 158, 11),
                                format!(
                                    "ALERT: {} slack bytes after zlib inside IDAT!",
                                    rep.idat_slack_bytes.len()
                                ),
                            );
                            let slack = rep.idat_slack_bytes.clone();
                            if ui.button("Send IDAT Slack to Carver ->").clicked() {
                                self.send_to_carver("IDAT Zlib Slack", slack);
                                self.tab = ActiveTab::Carver;
                            }
                        }
                        if let Some(ref f_ascii) = rep.filter_raw_ascii {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("Scanline Filter-Byte ASCII: {f_ascii}"),
                            );
                        }
                        if let Some(ref f_bits) = rep.filter_bitstream_ascii {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("Scanline Filter-Byte Bitstream: {f_bits}"),
                            );
                        }
                        if !rep.scanline_filter_bytes.is_empty()
                            && ui.button("Send Scanline Filter Bytes to Carver ->").clicked()
                        {
                            let fb = rep.scanline_filter_bytes.clone();
                            self.send_to_carver("PNG Scanline Filter Bytes", fb);
                            self.tab = ActiveTab::Carver;
                        }

                        if !rep.plte_entries.is_empty() {
                            ui.separator();
                            ui.strong(format!("PLTE Palette ({} RGB entries)", rep.plte_entries.len()));
                            if !rep.plte_lsb_preview.is_empty() {
                                ui.monospace(&rep.plte_lsb_preview);
                            }
                            if ui.button("Send PLTE Bytes to Carver ->").clicked() {
                                let flat: Vec<u8> =
                                    rep.plte_entries.iter().flat_map(|c| c.iter().copied()).collect();
                                self.send_to_carver("PLTE Palette Bytes", flat);
                                self.tab = ActiveTab::Carver;
                            }
                        }

                        if let Some(ref ex) = rep.exif {
                            ui.separator();
                            ui.strong(format!("PNG eXIf Tags ({}):", ex.tags.len()));
                            for t in &ex.tags {
                                ui.monospace(format!("[{}] {}: {}", t.ifd, t.name, t.value));
                            }
                            if let Some((lat, lon)) = ex.gps_decimal {
                                ui.colored_label(
                                    egui::Color32::from_rgb(34, 197, 94),
                                    format!("GPS: {lat:.6}, {lon:.6}"),
                                );
                            }
                        }
                        ui.separator();
                        let mut carve_chunk: Option<(String, Vec<u8>)> = None;
                        ui.collapsing(format!("All Chunks ({})", rep.chunks.len()), |ui| {
                            for ch in &rep.chunks {
                                let crc_tag = if ch.crc_valid { "OK" } else { "BAD CRC" };
                                ui.horizontal(|ui| {
                                    ui.monospace(format!(
                                        "[{}] {} ({} B) [{}] {}",
                                        ch.index,
                                        ch.kind,
                                        ch.length,
                                        crc_tag,
                                        ch.decoded_note.as_deref().unwrap_or("")
                                    ));
                                    if !ch.raw_data.is_empty() && ui.small_button("Carve").clicked() {
                                        carve_chunk = Some((format!("PNG {} Chunk", ch.kind), ch.raw_data.clone()));
                                    }
                                });
                            }
                        });
                        if let Some((lbl, data)) = carve_chunk {
                            self.send_to_carver(&lbl, data);
                            self.tab = ActiveTab::Carver;
                        }
                    } else if let Some(jpg) = self.audit.as_ref().and_then(|a| a.jpeg_report.as_ref()) {
                        ui.separator();
                        ui.strong(format!(
                            "JPEG Markers ({}, EOI count={}):",
                            jpg.markers.len(),
                            jpg.embedded_eoi_count
                        ));
                        for c in &jpg.com_comments {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("COM: {c}"),
                            );
                        }
                        if let Some(ref dqt) = jpg.dqt_tables_lsb_ascii {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("DQT Table LSBs: {dqt}"),
                            );
                        }
                        for hit in &jpg.post_eoi_hits {
                            ui.colored_label(
                                egui::Color32::from_rgb(245, 158, 11),
                                format!("[Post-EOI {}] {}: {}", hit.kind, hit.details, hit.preview),
                            );
                        }
                        for xn in &jpg.xmp_notes {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("XMP: {xn}"),
                            );
                        }
                        if let Some(ref ex) = jpg.exif {
                            ui.separator();
                            ui.strong(format!("JPEG EXIF Tags ({}):", ex.tags.len()));
                            for t in &ex.tags {
                                ui.monospace(format!("[{}] {}: {}", t.ifd, t.name, t.value));
                            }
                            if let Some((lat, lon)) = ex.gps_decimal {
                                ui.colored_label(
                                    egui::Color32::from_rgb(34, 197, 94),
                                    format!("GPS: {lat:.6}, {lon:.6}"),
                                );
                            }
                        }
                        ui.collapsing(format!("All JPEG Markers ({})", jpg.markers.len()), |ui| {
                            for m in &jpg.markers {
                                ui.monospace(format!("@0x{:X} {} ({} B) {}", m.offset, m.name, m.length, m.note));
                            }
                        });
                        if let Some(ref dct) = self.jpeg_dct_stats {
                            ui.separator();
                            ui.strong("Raw Huffman / DCT Coefficients:");
                            ui.label(format!(
                                "{} blocks | {} non-zero AC | |1|={} |2|={} | JSteg PoV={:.3} | F5 ratio={:.3}",
                                dct.total_blocks,
                                dct.nonzero_ac_count,
                                dct.abs1_count,
                                dct.abs2_count,
                                dct.jsteg_pov_ratio,
                                dct.f5_shrinkage_ratio
                            ));
                            ui.monospace(format!("AC [-4..+4]: {:?}", dct.ac_hist_neg4_pos4));
                            ui.label(&dct.verdict);
                            for ah in &dct.auto_hits {
                                ui.colored_label(egui::Color32::from_rgb(34, 197, 94), ah);
                            }
                            if let Some(ref jb) = self.jpeg_jsteg_bytes {
                                if !jb.is_empty() && ui.button("Send JSteg AC LSBs to Carver ->").clicked() {
                                    let buf = jb.clone();
                                    self.send_to_carver("JSteg AC LSB", buf);
                                    self.tab = ActiveTab::Carver;
                                }
                            }
                        }
                    } else {
                        ui.label("Open a PNG or JPEG file (even a corrupted one) to inspect chunks, markers & CRC32.");
                    }
                }
                ActiveTab::Extractor => {
                    ui.heading("Advanced LSB & Traversal Extractor");
                    ui.checkbox(&mut self.lsb_cfg.rgb_parity_mode, "RGB Parity Mode ((R ^ G ^ B) & 1)");
                    if !self.lsb_cfg.rgb_parity_mode {
                        let bit_row = |ui: &mut egui::Ui, label: &str, mask: &mut u8| {
                            ui.horizontal(|ui| {
                                ui.label(label);
                                for b in (0..8).rev() {
                                    let mut on = ((*mask >> b) & 1) == 1;
                                    if ui.checkbox(&mut on, format!("{b}")).changed() {
                                        if on {
                                            *mask |= 1 << b;
                                        } else {
                                            *mask &= !(1 << b);
                                        }
                                    }
                                }
                            });
                        };
                        bit_row(ui, "R:", &mut self.lsb_cfg.r_mask);
                        bit_row(ui, "G:", &mut self.lsb_cfg.g_mask);
                        bit_row(ui, "B:", &mut self.lsb_cfg.b_mask);
                        bit_row(ui, "A:", &mut self.lsb_cfg.a_mask);

                        egui::ComboBox::from_label("Channel Order")
                            .selected_text(["RGBA", "BGRA", "ARGB", "GBRA"][self.channel_preset])
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.channel_preset, 0, "RGBA");
                                ui.selectable_value(&mut self.channel_preset, 1, "BGRA");
                                ui.selectable_value(&mut self.channel_preset, 2, "ARGB");
                                ui.selectable_value(&mut self.channel_preset, 3, "GBRA");
                            });
                    }

                    ui.separator();
                    let trav_names = [
                        "Row-Major",
                        "Column-Major",
                        "Serpentine ZigZag",
                        "Inward Spiral",
                        "Hilbert Curve",
                        "Python random.shuffle (MT19937)",
                        "SplitMix64 PRNG Shuffle",
                        "Row-Major Stride 2 (Every 2nd Pixel)",
                        "Row-Major Stride 3 (Every 3rd Pixel)",
                        "Row-Major Stride 4 (Every 4th Pixel)",
                    ];
                    egui::ComboBox::from_label("Traversal")
                        .selected_text(trav_names[self.traversal_preset])
                        .show_ui(ui, |ui| {
                            for (i, &name) in trav_names.iter().enumerate() {
                                ui.selectable_value(&mut self.traversal_preset, i, name);
                            }
                        });
                    if self.traversal_preset >= 5 {
                        ui.horizontal(|ui| {
                            ui.label("PRNG Seed:");
                            ui.text_edit_singleline(&mut self.prng_seed_str);
                        });
                    }

                    ui.checkbox(&mut self.lsb_cfg.msb_first_bits, "MSB bit order within channel");
                    ui.checkbox(&mut self.lsb_cfg.msb_first_bytes, "MSB bit order within output byte");

                    ui.horizontal(|ui| {
                        if ui.button("Extract").clicked() {
                            self.run_extractor();
                        }
                        if ui.button("Extract PVD (Wu-Tsai)").clicked() {
                            if let Some(frame) = self.frames.get(self.frame_idx) {
                                if let Some((label, bytes)) = auto_scan_pvd(frame).into_iter().next() {
                                    self.extracted_ascii = ascii_preview(&bytes[..bytes.len().min(8192)]);
                                    self.extracted_runs = extract_printable_runs(&bytes, 4).into_iter().take(40).collect();
                                    self.status_msg = format!("PVD solved: {label} ({} B)", bytes.len());
                                    self.extracted_bytes = bytes;
                                } else {
                                    let bytes = extract_pvd_bytes_with_opts(frame, 0, true, 65536);
                                    self.extracted_ascii = ascii_preview(&bytes[..bytes.len().min(4096)]);
                                    self.extracted_runs = extract_printable_runs(&bytes, 4).into_iter().take(40).collect();
                                    self.status_msg = format!("Extracted {} PVD bytes (zig-zag, R ch)", bytes.len());
                                    self.extracted_bytes = bytes;
                                }
                            }
                        }
                        if ui.button("Extract EMD").clicked() {
                            if let Some(frame) = self.frames.get(self.frame_idx) {
                                if let Some((label, bytes)) = auto_scan_emd(frame).into_iter().next() {
                                    self.extracted_ascii = ascii_preview(&bytes[..bytes.len().min(8192)]);
                                    self.extracted_runs = extract_printable_runs(&bytes, 4).into_iter().take(40).collect();
                                    self.status_msg = format!("EMD solved: {label} ({} B)", bytes.len());
                                    self.extracted_bytes = bytes;
                                } else {
                                    let bytes = extract_emd_bytes(frame, 0, 2, 3, true, 65536);
                                    self.extracted_ascii = ascii_preview(&bytes[..bytes.len().min(4096)]);
                                    self.extracted_runs = extract_printable_runs(&bytes, 4).into_iter().take(40).collect();
                                    self.status_msg = format!("Extracted {} EMD bytes (n=2, 3-digit MSB, R ch)", bytes.len());
                                    self.extracted_bytes = bytes;
                                }
                            }
                        }
                        if ui.button("Auto Detect PIT (Pixel Indicator)").clicked() {
                            if let Some(frame) = self.frames.get(self.frame_idx) {
                                let hits = auto_scan_pit_raw(frame);
                                if let Some((label, bytes)) = hits.into_iter().next() {
                                    self.extracted_ascii = ascii_preview(&bytes[..bytes.len().min(8192)]);
                                    self.extracted_runs = extract_printable_runs(&bytes, 4).into_iter().take(40).collect();
                                    self.status_msg = format!("PIT solved: {label} ({} B)", bytes.len());
                                    self.extracted_bytes = bytes;
                                } else {
                                    self.status_msg = "No Pixel Indicator Technique (PIT) payload detected".to_string();
                                }
                            }
                        }
                        if ui.button("Detect Printer Dots (MIC)").clicked() {
                            if let Some(frame) = self.frames.get(self.frame_idx) {
                                if let Some(mic) = detect_printer_tracking_dots(frame) {
                                    self.extracted_ascii = mic.formatted.clone();
                                    self.extracted_runs = vec![
                                        mic.formatted.clone(),
                                        format!("Time: {:02}:{:02}, Date: {:02}/{:02}/{:04}, Serial: {}", mic.hour, mic.minute, mic.day, mic.month, mic.year, mic.serial),
                                    ];
                                    self.status_msg = format!("MIC decoded: {}", mic.formatted);
                                    self.extracted_bytes = mic.formatted.into_bytes();
                                } else {
                                    self.status_msg = "No 15x8 Xerox MIC yellow tracking dots detected".to_string();
                                }
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Crack MT19937 Seed (0..20k + XOR)").clicked() {
                            if let Some(frame) = self.frames.get(self.frame_idx) {
                                self.lsb_cfg.channel_order = match self.channel_preset {
                                    0 => [0, 1, 2, 3],
                                    1 => [2, 1, 0, 3],
                                    2 => [3, 0, 1, 2],
                                    _ => [1, 2, 0, 3],
                                };
                                if let Some(hit) = crack_mt19937_lsb_seed(frame, &self.lsb_cfg, 0, 20_000, true, 64) {
                                    self.prng_seed_str = hit.seed_label.clone();
                                    self.traversal_preset = 5;
                                    self.extracted_ascii = ascii_preview(&hit.bytes);
                                    self.extracted_runs = extract_printable_runs(&hit.bytes, 4);
                                    self.extracted_bytes = hit.bytes;
                                    self.status_msg = format!("CRACKED MT19937 seed={} xor=0x{:02X}!", hit.seed_label, hit.xor_key);
                                } else {
                                    self.status_msg = "No MT19937 seed matched in 0..=20000 for current bit mask".to_string();
                                }
                            }
                        }
                        if ui.button("Wordlist Crack (MT19937)...").clicked() {
                            if let (Some(frame), Some(wl)) = (
                                self.frames.get(self.frame_idx),
                                rfd::FileDialog::new().add_filter("Wordlist", &["txt"]).pick_file(),
                            ) {
                                if let Ok(txt) = std::fs::read_to_string(&wl) {
                                    let words: Vec<String> = txt.lines().map(|l| l.trim_end_matches('\r').to_string()).filter(|l| !l.is_empty()).collect();
                                    self.lsb_cfg.channel_order = match self.channel_preset {
                                        0 => [0, 1, 2, 3],
                                        1 => [2, 1, 0, 3],
                                        2 => [3, 0, 1, 2],
                                        _ => [1, 2, 0, 3],
                                    };
                                    if let Some(hit) = crack_mt19937_lsb_wordlist(frame, &self.lsb_cfg, &words, true, 64) {
                                        self.prng_seed_str = hit.seed_label.clone();
                                        self.traversal_preset = 5;
                                        self.extracted_ascii = ascii_preview(&hit.bytes);
                                        self.extracted_runs = extract_printable_runs(&hit.bytes, 4);
                                        self.extracted_bytes = hit.bytes;
                                        self.status_msg = format!("WORDLIST CRACKED seed='{}' xor=0x{:02X}!", hit.seed_label, hit.xor_key);
                                    } else {
                                        self.status_msg = format!("Wordlist ({} entries) did not match", words.len());
                                    }
                                }
                            }
                        }
                        if !self.extracted_bytes.is_empty() && ui.button("Send to Carver ->").clicked() {
                            let buf = self.extracted_bytes.clone();
                            self.send_to_carver("Extracted LSB", buf);
                            self.tab = ActiveTab::Carver;
                        }
                        if !self.extracted_bytes.is_empty() && ui.button("Save...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("extracted.bin")
                                .save_file()
                            {
                                let _ = std::fs::write(&p, &self.extracted_bytes);
                                self.status_msg = format!("Saved {}", p.display());
                            }
                        }
                    });

                    if !self.extracted_runs.is_empty() {
                        ui.separator();
                        ui.strong("Printable Strings:");
                        for s in &self.extracted_runs {
                            ui.monospace(s);
                        }
                    }
                    if !self.extracted_ascii.is_empty() {
                        ui.separator();
                        ui.strong("ASCII Preview:");
                        ui.add(
                            egui::TextEdit::multiline(&mut self.extracted_ascii.as_str())
                                .desired_rows(8)
                                .code_editor(),
                        );
                    }
                }
                ActiveTab::Carver => {
                    ui.heading("Payload Carver & XOR Brute-Force");
                    ui.label(format!("Active Buffer: {}", self.carver_source_label));
                    if ui.button("Load Binary File into Carver...").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            if let Ok(b) = std::fs::read(&p) {
                                self.send_to_carver(
                                    &p.file_name().unwrap_or_default().to_string_lossy(),
                                    b,
                                );
                            }
                        }
                    }

                    ui.separator();
                    if !self.carver_text_hits.is_empty() {
                        ui.strong(format!("Text / Unicode Stego Decoded ({}):", self.carver_text_hits.len()));
                        for th in &self.carver_text_hits {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!("[{}] ({})", th.kind, th.mapping),
                            );
                            ui.monospace(&th.decoded);
                        }
                        ui.separator();
                    }
                    ui.strong(format!("Magic Signatures / Flags Found ({}):", self.carver_hits.len()));
                    let hits_clone = self.carver_hits.clone();
                    for hit in hits_clone.iter().take(12) {
                        ui.colored_label(
                            egui::Color32::from_rgb(34, 197, 94),
                            format!("[{}] {}", hit.kind, hit.details),
                        );
                        ui.monospace(&hit.preview);
                        if hit.kind == "Zlib Stream" && ui.button(format!("Inflate Zlib @0x{:X}", hit.offset)).clicked() {
                            if let Some(inflated) = try_zlib_decompress(&self.carver_bytes[hit.offset..]) {
                                self.send_to_carver("Inflated Zlib Stream", inflated);
                            }
                        }
                        if matches!(hit.kind, "PNG Image" | "ZIP Archive" | "JPEG Image" | "PDF Document")
                            && ui.button(format!("Carve & Save {} @0x{:X}...", hit.kind, hit.offset)).clicked()
                        {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("carved.bin")
                                .save_file()
                            {
                                let _ = std::fs::write(&p, &self.carver_bytes[hit.offset..]);
                                self.status_msg = format!("Carved from 0x{:X} to {}", hit.offset, p.display());
                            }
                        }
                    }

                    ui.separator();
                    ui.strong("Single-Byte XOR Top Candidates:");
                    let mut load_xor: Option<(u8, Vec<u8>)> = None;
                    for cand in self.xor_top.iter().take(5) {
                        ui.horizontal(|ui| {
                            ui.monospace(format!(
                                "key=0x{:02X} ('{}') score={}: {}",
                                cand.key[0],
                                if (0x20..=0x7E).contains(&cand.key[0]) { cand.key[0] as char } else { '.' },
                                cand.score,
                                &cand.preview[..cand.preview.len().min(54)]
                            ));
                            if ui.small_button("Apply").clicked() {
                                load_xor = Some((cand.key[0], cand.decoded.clone()));
                            }
                        });
                    }
                    if let Some((k, dec)) = load_xor {
                        self.send_to_carver(&format!("XOR 0x{k:02X}"), dec);
                    }

                    ui.separator();
                    ui.strong("Custom Repeating XOR (ASCII or 'hex:DEADBEEF'):");
                    ui.text_edit_singleline(&mut self.custom_xor_key);
                    if !self.custom_xor_key.is_empty() && !self.carver_bytes.is_empty() {
                        let key = parse_xor_key_input(&self.custom_xor_key);
                        if !key.is_empty() && ui.button("Apply Custom XOR Key").clicked() {
                            let dec = xor_with_key(&self.carver_bytes, &key);
                            self.send_to_carver("Custom XOR Decoded", dec);
                        }
                    }

                    if !self.multi_xor_top.is_empty() {
                        ui.separator();
                        ui.strong("Multi-Byte Repeating XOR (IoC / xortool):");
                        let mut load_multi: Option<(Vec<u8>, Vec<u8>)> = None;
                        for cand in &self.multi_xor_top {
                            let ktxt: String = cand
                                .key
                                .iter()
                                .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
                                .collect();
                            ui.horizontal(|ui| {
                                ui.monospace(format!(
                                    "len={} ('{}') score={}: {}",
                                    cand.key.len(),
                                    ktxt,
                                    cand.score,
                                    &cand.preview[..cand.preview.len().min(48)]
                                ));
                                if ui.small_button("Apply").clicked() {
                                    load_multi = Some((cand.key.clone(), cand.decoded.clone()));
                                }
                            });
                        }
                        if let Some((k, dec)) = load_multi {
                            let hex: String = k.iter().map(|b| format!("{b:02X}")).collect();
                            self.send_to_carver(&format!("Repeating XOR hex:{hex}"), dec);
                        }
                    }

                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        if !self.carver_bytes.is_empty() && ui.button("Crack Multi-Byte XOR (xortool)").clicked() {
                            let cands = crack_repeating_xor(&self.carver_bytes, 40, 5);
                            self.status_msg = if let Some(first) = cands.first() {
                                format!(
                                    "IoC XOR found key len={} (score={})!",
                                    first.key.len(),
                                    first.score
                                )
                            } else {
                                "No repeating multi-byte XOR key detected (need >=24 B)".to_string()
                            };
                            self.multi_xor_top = cands;
                        }
                        if !self.carver_bytes.is_empty() && ui.button("Crack PRNG XOR Stream (0..200k)").clicked() {
                            if let Some(hit) = crack_mt19937_xor_stream(&self.carver_bytes, &[b"flag{", b"CTF{", b"\x89PNG", b"PK\x03\x04"], 0, 200_000) {
                                let label = hit.seed_label.clone();
                                self.send_to_carver(&format!("CRACKED PRNG XOR seed={label}"), hit.bytes);
                            } else {
                                self.status_msg = "No CPython PRNG XOR keystream matched in 0..=200000".to_string();
                            }
                        }
                        if !self.carver_bytes.is_empty() && ui.button("Wordlist PRNG XOR...").clicked() {
                            if let Some(wl) = rfd::FileDialog::new().add_filter("Wordlist", &["txt"]).pick_file() {
                                if let Ok(txt) = std::fs::read_to_string(&wl) {
                                    let words: Vec<String> = txt.lines().map(|l| l.trim_end_matches('\r').to_string()).filter(|l| !l.is_empty()).collect();
                                    if let Some(hit) = crack_mt19937_xor_stream_wordlist(&self.carver_bytes, &[b"flag{", b"CTF{", b"\x89PNG", b"PK\x03\x04"], &words) {
                                        let label = hit.seed_label.clone();
                                        self.send_to_carver(&format!("CRACKED PRNG XOR seed='{label}'"), hit.bytes);
                                    } else {
                                        self.status_msg = format!("Wordlist ({} entries) did not match PRNG XOR", words.len());
                                    }
                                }
                            }
                        }
                        if !self.carver_bytes.is_empty() && ui.button("Zero-Width / SNOW Decode").clicked() {
                            let hits = detect_text_stego(&self.carver_bytes);
                            if let Some(first) = hits.first() {
                                self.status_msg = format!("[{}] {}", first.kind, first.decoded);
                            } else {
                                self.status_msg = "No Unicode zero-width or SNOW whitespace found".to_string();
                            }
                        }
                        if !self.carver_bytes.is_empty() && ui.button("Entropy Scan").clicked() {
                            let regs = scan_binary_entropy(&self.carver_bytes, 256);
                            self.status_msg = format!("Found {} high-entropy (>=7.2 b/B) 256B regions", regs.len());
                        }
                    });

                    if !self.carver_hex.is_empty() {
                        ui.separator();
                        ui.strong("Hex Dump (first 1 KB):");
                        ui.add(
                            egui::TextEdit::multiline(&mut self.carver_hex.as_str())
                                .desired_rows(8)
                                .code_editor(),
                        );
                    }
                }
                ActiveTab::Combiner => {
                    ui.heading("Dual-Image Combiner");
                    if ui.button("Load Image B...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "bmp", "jpg", "jpeg", "gif", "webp"])
                            .pick_file()
                        {
                            self.load_second_image(&p);
                        }
                    }
                    if let Some(p) = &self.second_path {
                        ui.label(format!(
                            "Image B: {}",
                            p.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    for op in CombineOp::ALL {
                        if ui.selectable_label(self.combine_op == op, op.label()).clicked() {
                            self.combine_op = op;
                            self.refresh_combiner(Some(ctx));
                        }
                    }

                    ui.separator();
                    ui.heading("Multi-Frame GIF Combiner");
                    ui.label(format!("Loaded frames: {}", self.frames.len()));
                    for mop in MultiFrameOp::ALL {
                        if ui.selectable_label(self.multi_frame_op == mop, mop.label()).clicked() {
                            self.multi_frame_op = mop;
                            if let Some(out) = combine_all_frames(&self.frames, mop) {
                                self.upload_texture(ctx, &out);
                                self.rendered_rgba = Some(out);
                                self.status_msg = format!("Combined {} frames ({})", self.frames.len(), mop.label());
                            }
                        }
                    }
                }
                ActiveTab::Spectrogram => {
                    ui.heading("Audio / WAV Stego & Spectrogram");
                    if ui.button("Load Audio File (WAV/MP3/OGG/FLAC)...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter(
                                "Audio Files",
                                &["wav", "mp3", "ogg", "flac", "m4a", "aac", "aiff"],
                            )
                            .pick_file()
                        {
                            self.load_wav(&p);
                        }
                    }

                    if let Some(ref err) = self.wav_error {
                        ui.separator();
                        ui.colored_label(
                            egui::Color32::from_rgb(239, 68, 68),
                            format!("Audio Load Failed: {err}"),
                        );
                        ui.label("Raw file bytes were sent to Carver & XOR tab for magic/signature inspection.");
                        if ui.button("Open Raw Bytes in Carver ->").clicked() {
                            self.tab = ActiveTab::Carver;
                        }
                    }

                    let mut need_rerender = false;
                    egui::ComboBox::from_label("View Mode")
                        .selected_text(self.spec_opts.mode.label())
                        .show_ui(ui, |ui| {
                            for m in AudioViewMode::ALL {
                                if ui
                                    .selectable_value(&mut self.spec_opts.mode, m, m.label())
                                    .changed()
                                {
                                    need_rerender = true;
                                }
                            }
                        });

                    ui.horizontal(|ui| {
                        ui.label("FFT:");
                        for size in [512usize, 1024, 2048] {
                            if ui
                                .selectable_label(self.spec_opts.fft_size == size, format!("{size}"))
                                .clicked()
                            {
                                self.spec_opts.fft_size = size;
                                need_rerender = true;
                            }
                        }
                    });
                    if ui.checkbox(&mut self.spec_opts.log_freq, "Log Frequency Axis").changed() {
                        need_rerender = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut self.spec_opts.min_db, -120.0..=-30.0)
                                .text("dB Floor"),
                        )
                        .changed()
                    {
                        need_rerender = true;
                    }
                    if need_rerender {
                        self.rerender_spectrogram(Some(ctx));
                    }

                    if let Some(ref wav) = self.wav_loaded.clone() {
                        let dur_s = wav.mono.len() as f32 / wav.sample_rate.max(1) as f32;
                        ui.separator();
                        ui.strong("Container & Audio Info:");
                        ui.monospace(format!(
                            "{} | {} Hz | {} ch | {:.2}s",
                            wav.container_format, wav.sample_rate, wav.channels, dur_s
                        ));
                        for note in &wav.raw_findings {
                            ui.colored_label(egui::Color32::from_rgb(245, 158, 11), note);
                        }

                        ui.separator();
                        ui.strong("Playback, Reverse & Speed Forensics:");
                        let mut apply_tf = false;
                        if ui.checkbox(&mut self.wav_reverse, "Reverse Audio").changed() {
                            apply_tf = true;
                        }
                        ui.horizontal(|ui| {
                            ui.label("Speed:");
                            for spd in [0.35_f32, 0.5, 0.75, 1.0, 1.5, 2.0] {
                                if ui
                                    .selectable_label(
                                        (self.wav_speed - spd).abs() < 0.02,
                                        format!("{spd:.2}x"),
                                    )
                                    .clicked()
                                {
                                    self.wav_speed = spd;
                                    apply_tf = true;
                                }
                            }
                        });
                        if ui
                            .add(
                                egui::Slider::new(&mut self.wav_speed, 0.2_f32..=2.5_f32)
                                    .text("Rate/Pitch"),
                            )
                            .drag_stopped()
                        {
                            apply_tf = true;
                        }
                        if apply_tf {
                            self.apply_audio_transform(ctx);
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Play Audio").clicked() {
                                self.play_active_audio();
                            }
                            if ui.button("Apply Transform").clicked() {
                                self.apply_audio_transform(ctx);
                            }
                            if ui.button("Export WAV...").clicked() {
                                if let Some(ref cur) = self.wav_loaded {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("WAV Audio", &["wav"])
                                        .set_file_name("transformed_audio.wav")
                                        .save_file()
                                    {
                                        match write_pcm_wav(cur, &p) {
                                            Ok(_) => {
                                                self.status_msg =
                                                    format!("Saved WAV to {}", p.display())
                                            }
                                            Err(e) => self.status_msg = e,
                                        }
                                    }
                                }
                            }
                        });

                        ui.separator();
                        ui.strong("Automated Audio Decoders:");
                        ui.label(format!(
                            "DTMF (Goertzel): {}",
                            if self.wav_dtmf.is_empty() { "(none)" } else { &self.wav_dtmf }
                        ));
                        ui.label(format!(
                            "Morse Text: {}",
                            if self.wav_morse_text.is_empty() {
                                "(none)"
                            } else {
                                &self.wav_morse_text
                            }
                        ));
                        if !self.wav_morse_raw.is_empty() {
                            ui.monospace(&self.wav_morse_raw);
                        }
                        if let Some(ref fsk) = self.wav_fsk {
                            ui.colored_label(
                                egui::Color32::from_rgb(34, 197, 94),
                                format!(
                                    "FSK: {:.0}/{:.0} Hz | {:.1} baud",
                                    fsk.freq_pair.0, fsk.freq_pair.1, fsk.baud_rate
                                ),
                            );
                            for c in fsk.candidates.iter().take(3) {
                                ui.monospace(c);
                            }
                        }

                        ui.separator();
                        ui.strong("SSTV Image Decoder:");
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("sstv_mode_combo")
                                .selected_text(self.sstv_mode.label())
                                .show_ui(ui, |ui| {
                                    for m in [
                                        SstvMode::Auto,
                                        SstvMode::MartinM1,
                                        SstvMode::ScottieS1,
                                        SstvMode::Robot36,
                                    ] {
                                        ui.selectable_value(&mut self.sstv_mode, m, m.label());
                                    }
                                });
                            if ui.button("Decode SSTV").clicked() {
                                if let Some(ref cur) = self.wav_loaded {
                                    match decode_wav_sstv(&cur.mono, cur.sample_rate, self.sstv_mode) {
                                        Ok((img, used)) => {
                                            let msg = format!(
                                                "Decoded SSTV ({}, {}x{})",
                                                used.label(),
                                                img.width(),
                                                img.height()
                                            );
                                            self.upload_texture(ctx, &img);
                                            self.rendered_rgba = Some(img);
                                            self.status_msg = msg;
                                        }
                                        Err(e) => self.status_msg = e,
                                    }
                                }
                            }
                        });

                        ui.separator();
                        ui.strong("Audio PCM LSB Extractor:");
                        if wav.raw_int_samples.is_empty() {
                            ui.label("No raw uncompressed integer PCM samples (lossy or transformed stream).");
                        } else {
                            ui.horizontal(|ui| {
                                ui.label("LSBs/sample:");
                                for bits in [1usize, 2, 4] {
                                    if ui
                                        .selectable_label(self.wav_lsb_bits == bits, format!("{bits}"))
                                        .clicked()
                                    {
                                        self.wav_lsb_bits = bits;
                                        if let Some(ref cur) = self.wav_loaded {
                                            let lsb = extract_wav_lsb(
                                                &cur.raw_int_samples,
                                                bits,
                                                true,
                                                None,
                                                32768,
                                            );
                                            self.wav_lsb_runs = extract_printable_runs(&lsb, 5)
                                                .into_iter()
                                                .take(20)
                                                .collect();
                                            self.send_to_carver("WAV PCM LSB Bytes", lsb);
                                        }
                                    }
                                }
                            });
                            for r in &self.wav_lsb_runs {
                                ui.monospace(r);
                            }
                        }
                        if ui.button("Inspect Audio / LSB Bytes in Carver ->").clicked() {
                            self.tab = ActiveTab::Carver;
                        }
                    }
                }
                ActiveTab::Generator => {
                    ui.heading("Steganography Generator Studio");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.gen_section, GeneratorSection::Image, "Image");
                        ui.selectable_value(&mut self.gen_section, GeneratorSection::Text, "Text");
                        ui.selectable_value(&mut self.gen_section, GeneratorSection::Audio, "Audio / WAV");
                    });
                    ui.separator();

                    match self.gen_section {
                        GeneratorSection::Image => {
                            egui::ComboBox::from_id_salt("gen_img_method")
                                .selected_text(self.gen_img_method.label())
                                .show_ui(ui, |ui| {
                                    for m in ImageEncodeMethod::ALL {
                                        ui.selectable_value(&mut self.gen_img_method, m, m.label());
                                    }
                                });

                            ui.label("Secret Text (or load binary file below):");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.gen_img_secret)
                                    .desired_rows(3)
                                    .code_editor(),
                            );
                            ui.horizontal(|ui| {
                                if ui.button("Attach File Payload...").clicked() {
                                    if let Some(p) = rfd::FileDialog::new().pick_file() {
                                        if let Ok(bytes) = std::fs::read(&p) {
                                            self.gen_img_file_name = format!(
                                                "{} ({} B)",
                                                p.file_name().unwrap_or_default().to_string_lossy(),
                                                bytes.len()
                                            );
                                            self.gen_img_file_bytes = Some(bytes);
                                        }
                                    }
                                }
                                if self.gen_img_file_bytes.is_some() && ui.button("Clear File").clicked() {
                                    self.gen_img_file_bytes = None;
                                    self.gen_img_file_name.clear();
                                }
                            });
                            if !self.gen_img_file_name.is_empty() {
                                ui.colored_label(
                                    egui::Color32::from_rgb(34, 197, 94),
                                    format!("Using binary file: {}", self.gen_img_file_name),
                                );
                            }

                            match self.gen_img_method {
                                ImageEncodeMethod::LsbTraversal | ImageEncodeMethod::LsbPrngSeed => {
                                    ui.checkbox(
                                        &mut self.gen_img_append_null,
                                        "Append null terminator (recommended for text)",
                                    );
                                    if self.gen_img_method == ImageEncodeMethod::LsbPrngSeed {
                                        ui.horizontal(|ui| {
                                            ui.label("MT19937 Seed:");
                                            ui.text_edit_singleline(&mut self.gen_img_seed);
                                        });
                                    }
                                    ui.horizontal(|ui| {
                                        ui.label("Optional XOR byte (hex e.g. 0x42):");
                                        ui.text_edit_singleline(&mut self.gen_img_xor);
                                    });
                                    ui.label("Uses channel masks & traversal currently configured in 'LSB & Traversal'.");
                                }
                                ImageEncodeMethod::PngTextChunk | ImageEncodeMethod::PngZtxtChunk => {
                                    ui.horizontal(|ui| {
                                        ui.label("PNG Keyword:");
                                        ui.text_edit_singleline(&mut self.gen_img_chunk_kw);
                                    });
                                }
                                ImageEncodeMethod::TrailingEof => {
                                    ui.label("Appends payload cleanly right after IEND/EOI marker.");
                                }
                            }

                            let payload_bytes: Vec<u8> = self
                                .gen_img_file_bytes
                                .clone()
                                .unwrap_or_else(|| self.gen_img_secret.as_bytes().to_vec());
                            let cover_img = self
                                .frames
                                .first()
                                .cloned()
                                .unwrap_or_else(|| generate_cover_image(512, 512));
                            let existing_raw = self.audit.as_ref().map(|a| a.raw_bytes.as_slice());

                            let parse_xor = |s: &str| -> Option<u8> {
                                let t = s.trim();
                                if t.is_empty() {
                                    return None;
                                }
                                let stripped = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
                                u8::from_str_radix(stripped, 16)
                                    .ok()
                                    .or_else(|| t.parse::<u8>().ok())
                            };

                            ui.separator();
                            let mut do_img_action: Option<bool> = None; // Some(true)=load, Some(false)=save
                            ui.horizontal(|ui| {
                                if ui.button("Generate & Load in Viewer").clicked() {
                                    do_img_action = Some(true);
                                }
                                if ui.button("Save Stego Image...").clicked() {
                                    do_img_action = Some(false);
                                }
                            });
                            if let Some(load_into_viewer) = do_img_action {
                                let res: Result<(RgbaImage, Option<Vec<u8>>), String> = match self.gen_img_method {
                                    ImageEncodeMethod::LsbTraversal => embed_image_lsb(
                                        &cover_img,
                                        &payload_bytes,
                                        &self.lsb_cfg,
                                        None,
                                        parse_xor(&self.gen_img_xor),
                                        self.gen_img_append_null && self.gen_img_file_bytes.is_none(),
                                    )
                                    .map(|img| (img, None)),
                                    ImageEncodeMethod::LsbPrngSeed => {
                                        let seed = if self.gen_img_seed.trim().is_empty() {
                                            "1337"
                                        } else {
                                            self.gen_img_seed.trim()
                                        };
                                        embed_image_lsb(
                                            &cover_img,
                                            &payload_bytes,
                                            &self.lsb_cfg,
                                            Some(seed),
                                            parse_xor(&self.gen_img_xor),
                                            self.gen_img_append_null && self.gen_img_file_bytes.is_none(),
                                        )
                                        .map(|img| (img, None))
                                    }
                                    ImageEncodeMethod::PngTextChunk | ImageEncodeMethod::PngZtxtChunk => {
                                        let z = self.gen_img_method == ImageEncodeMethod::PngZtxtChunk;
                                        embed_png_metadata_chunk(
                                            &cover_img,
                                            existing_raw,
                                            &self.gen_img_chunk_kw,
                                            &String::from_utf8_lossy(&payload_bytes),
                                            z,
                                        )
                                        .map(|raw| (cover_img.clone(), Some(raw)))
                                    }
                                    ImageEncodeMethod::TrailingEof => embed_trailing_payload(
                                        &cover_img,
                                        existing_raw,
                                        &payload_bytes,
                                    )
                                    .map(|raw| (cover_img.clone(), Some(raw))),
                                };
                                match res {
                                    Ok((img, raw_opt)) => {
                                        if load_into_viewer {
                                            if let Some(raw) = raw_opt {
                                                let tmp = std::env::temp_dir().join("stegsolve_generated.png");
                                                if std::fs::write(&tmp, &raw).is_ok() {
                                                    self.load_primary_image(&tmp);
                                                }
                                            } else {
                                                let tmp = std::env::temp_dir().join("stegsolve_generated_lsb.png");
                                                if img.save(&tmp).is_ok() {
                                                    self.load_primary_image(&tmp);
                                                }
                                            }
                                            self.status_msg = format!(
                                                "Generated {} ({} B embedded) -> loaded for inspection!",
                                                self.gen_img_method.label(),
                                                payload_bytes.len()
                                            );
                                        } else if let Some(p) = rfd::FileDialog::new()
                                            .add_filter("PNG Image", &["png"])
                                            .set_file_name("stego_output.png")
                                            .save_file()
                                        {
                                            let save_res = if let Some(raw) = raw_opt {
                                                std::fs::write(&p, raw).map_err(|e| e.to_string())
                                            } else {
                                                img.save(&p).map_err(|e| e.to_string())
                                            };
                                            match save_res {
                                                Ok(_) => self.status_msg = format!("Saved stego image to {}", p.display()),
                                                Err(e) => self.status_msg = format!("Save failed: {e}"),
                                            }
                                        }
                                    }
                                    Err(e) => self.status_msg = format!("Encode failed: {e}"),
                                }
                            }
                        }
                        GeneratorSection::Text => {
                            egui::ComboBox::from_id_salt("gen_txt_method")
                                .selected_text(self.gen_txt_method.label())
                                .show_ui(ui, |ui| {
                                    for m in TextEncodeMethod::ALL {
                                        ui.selectable_value(&mut self.gen_txt_method, m, m.label());
                                    }
                                });
                            ui.label("Cover Text:");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.gen_txt_cover)
                                    .desired_rows(3),
                            );
                            ui.label("Secret Message:");
                            ui.text_edit_singleline(&mut self.gen_txt_secret);

                            ui.horizontal(|ui| {
                                if ui.button("Generate Stego Text").clicked() {
                                    match self.gen_txt_method {
                                        TextEncodeMethod::ZeroWidth => {
                                            self.gen_txt_output = encode_text_zero_width(
                                                &self.gen_txt_cover,
                                                &self.gen_txt_secret,
                                            );
                                            self.status_msg = "Generated Zero-Width Unicode text stego!".into();
                                        }
                                        TextEncodeMethod::SnowWhitespace => {
                                            self.gen_txt_output = encode_text_snow(
                                                &self.gen_txt_cover,
                                                &self.gen_txt_secret,
                                            );
                                            self.status_msg = "Generated SNOW trailing whitespace text stego!".into();
                                        }
                                        TextEncodeMethod::StegOfTheDump => {
                                            let cover_opt = if self.gen_txt_cover.trim().len() >= 100 {
                                                Some(self.gen_txt_cover.as_str())
                                            } else {
                                                None
                                            };
                                            match encode_text_steg_of_the_dump(&self.gen_txt_secret, cover_opt) {
                                                Ok(out) => {
                                                    self.gen_txt_output = out;
                                                    self.status_msg = "Generated Steg-of-the-Dump homoglyph text!".into();
                                                }
                                                Err(e) => self.status_msg = e,
                                            }
                                        }
                                    }
                                }
                                if !self.gen_txt_output.is_empty() && ui.button("Verify in Carver ->").clicked() {
                                    let b = self.gen_txt_output.as_bytes().to_vec();
                                    self.send_to_carver("Generated Text Stego", b);
                                    self.tab = ActiveTab::Carver;
                                }
                            });

                            if !self.gen_txt_output.is_empty() {
                                ui.separator();
                                ui.strong(format!("Generated Output ({} bytes):", self.gen_txt_output.len()));
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.gen_txt_output.as_str())
                                        .desired_rows(4),
                                );
                                ui.horizontal(|ui| {
                                    if ui.button("Copy Output").clicked() {
                                        ctx.copy_text(self.gen_txt_output.clone());
                                        self.status_msg = "Copied generated stego text to clipboard!".into();
                                    }
                                    if ui.button("Save .txt...").clicked() {
                                        if let Some(p) = rfd::FileDialog::new()
                                            .add_filter("Text File", &["txt"])
                                            .set_file_name("stego_text.txt")
                                            .save_file()
                                        {
                                            if let Err(e) = std::fs::write(&p, self.gen_txt_output.as_bytes()) {
                                                self.status_msg = format!("Save failed: {e}");
                                            } else {
                                                self.status_msg = format!("Saved {}", p.display());
                                            }
                                        }
                                    }
                                });
                            }
                        }
                        GeneratorSection::Audio => {
                            egui::ComboBox::from_id_salt("gen_audio_method")
                                .selected_text(self.gen_audio_method.label())
                                .show_ui(ui, |ui| {
                                    for m in AudioEncodeMethod::ALL {
                                        ui.selectable_value(&mut self.gen_audio_method, m, m.label());
                                    }
                                });
                            ui.label("Secret / Payload Text:");
                            ui.text_edit_singleline(&mut self.gen_audio_secret);
                            if self.gen_audio_method == AudioEncodeMethod::SpectrogramText {
                                ui.checkbox(
                                    &mut self.gen_audio_reverse,
                                    "Reverse audio in time (decode via Reverse Audio!)",
                                );
                            }
                            if self.gen_audio_method == AudioEncodeMethod::WavPcmLsb {
                                ui.horizontal(|ui| {
                                    ui.label("LSBs/sample:");
                                    for b in [1usize, 2, 4] {
                                        ui.selectable_value(&mut self.gen_audio_lsb_bits, b, format!("{b}"));
                                    }
                                });
                            }

                            let mut do_audio_action: Option<bool> = None;
                            ui.horizontal(|ui| {
                                if ui.button("Generate & Open in Audio Tab").clicked() {
                                    do_audio_action = Some(true);
                                }
                                if ui.button("Save WAV...").clicked() {
                                    do_audio_action = Some(false);
                                }
                            });
                            if let Some(open_tab) = do_audio_action {
                                let res = match self.gen_audio_method {
                                    AudioEncodeMethod::SpectrogramText => Ok(generate_spectrogram_text_audio(
                                        &self.gen_audio_secret,
                                        44100,
                                        self.gen_audio_reverse,
                                    )),
                                    AudioEncodeMethod::MorseTone => Ok(generate_morse_audio(
                                        &self.gen_audio_secret,
                                        800.0,
                                        60,
                                        16000,
                                    )),
                                    AudioEncodeMethod::DtmfTones => Ok(generate_dtmf_audio(
                                        &self.gen_audio_secret,
                                        110,
                                        70,
                                        16000,
                                    )),
                                    AudioEncodeMethod::WavPcmLsb => embed_wav_lsb(
                                        self.wav_loaded.as_ref(),
                                        self.gen_audio_secret.as_bytes(),
                                        self.gen_audio_lsb_bits,
                                    ),
                                };
                                match res {
                                    Ok(wav) => {
                                        if open_tab {
                                            self.wav_error = None;
                                            self.wav_reverse = false;
                                            self.wav_speed = 1.0;
                                            self.wav_base = Some(wav.clone());
                                            self.analyze_loaded_audio(wav, Some(ctx));
                                            self.tab = ActiveTab::Spectrogram;
                                            self.status_msg = format!(
                                                "Generated {} -> opened in Audio/WAV tab!",
                                                self.gen_audio_method.label()
                                            );
                                        } else if let Some(p) = rfd::FileDialog::new()
                                            .add_filter("WAV Audio", &["wav"])
                                            .set_file_name("stego_audio.wav")
                                            .save_file()
                                        {
                                            match write_pcm_wav(&wav, &p) {
                                                Ok(_) => self.status_msg = format!("Saved WAV to {}", p.display()),
                                                Err(e) => self.status_msg = e,
                                            }
                                        }
                                    }
                                    Err(e) => self.status_msg = e,
                                }
                            }
                        }
                    }
                }
            });
        });

        // CENTER IMAGE VIEWPORT
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(tex) = &self.texture {
                let tex_size = tex.size_vec2();
                let avail = ui.available_size();
                let scale = if self.fit_to_view {
                    (avail.x / tex_size.x).min(avail.y / tex_size.y).min(8.0)
                } else {
                    self.zoom
                };
                let draw_size = tex_size * scale;

                egui::ScrollArea::both().show(ui, |ui| {
                    let resp = ui.image((tex.id(), draw_size));
                    if let (Some(pos), Some(orig)) =
                        (resp.hover_pos(), self.frames.get(self.frame_idx))
                    {
                        let rel = pos - resp.rect.min;
                        let px = ((rel.x / draw_size.x) * orig.width() as f32) as i64;
                        let py = ((rel.y / draw_size.y) * orig.height() as f32) as i64;
                        if px >= 0
                            && py >= 0
                            && (px as u32) < orig.width()
                            && (py as u32) < orig.height()
                        {
                            let p = orig.get_pixel(px as u32, py as u32).0;
                            self.hover_info = format!(
                                "({px}, {py}) RGBA=({}, {}, {}, {})  R:{:08b} G:{:08b} B:{:08b}",
                                p[0], p[1], p[2], p[3], p[0], p[1], p[2]
                            );
                        }
                    }
                });
            } else {
                ui.centered_and_justified(|ui| {
                    if self.tab == ActiveTab::Spectrogram {
                        if let Some(ref err) = self.wav_error {
                            ui.colored_label(egui::Color32::from_rgb(239, 68, 68), err);
                            return;
                        }
                    }
                    ui.heading("Drag & drop an image, corrupted PNG, text, or WAV/MP3/OGG audio file here");
                });
            }
        });
    }
}
