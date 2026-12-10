//! `voxcpm` — Unified Zero-MLX native Apple Metal CLI, background daemon, Studio WebUI, and HTTP
//! streaming server for VoxCPM2.

mod client;
mod daemon;
mod playback;
mod server;

use std::{
    io::{self, Read, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use clap::{Args, Parser, Subcommand};
use futures_util::StreamExt;
use tracing_subscriber::EnvFilter;
use voxcpm_rs_core::{
    BUILTIN_PRESETS, DEFAULT_MODEL_REPO, DEFAULT_QUEUE_CAPACITY, InferenceEngine, SaveVoiceInput,
    StreamEvent, SynthesisRequest, VoiceName, VoiceProfileMeta, VoicePrompt, VoiceStore,
    audio::write_wav_pcm16, expand_model_shorthand, resolve_model_files,
};

use crate::{
    client::{HealthResponse, Pcm16StreamDecoder, SaveVoiceRequest, TtsRequest, VoxCpmClient},
    daemon::format_duration_secs,
};

#[derive(Debug, Parser)]
#[command(
    name = "voxcpm",
    version = env!("CARGO_PKG_VERSION"),
    about = "Zero-MLX native Apple Metal local TTS, background daemon, voice cloning CLI & Studio WebUI \
             server for VoxCPM2"
)]
struct Cli {
    /// Directory storing reusable saved voice profiles (default: ~/.voxcpm/voices).
    #[arg(long, global = true, env = "VOXCPM_VOICES_DIR")]
    voices_dir: Option<PathBuf>,

    /// Target a running `voxcpm` HTTP server (e.g. `http://127.0.0.1:8080`). Fails if unreachable.
    #[arg(long, global = true, env = "VOXCPM_SERVER", conflicts_with = "local")]
    server: Option<String>,

    /// Force local in-process model execution (skip automatic local daemon discovery).
    #[arg(long, global = true, conflicts_with = "server")]
    local: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the foreground Studio WebUI (`/`), interactive docs (`/docs`), and HTTP streaming API.
    #[command(alias = "server")]
    Serve(server::ServeArgs),

    /// Manage the persistent background `voxcpm` daemon (`start`, `stop`, `restart`, `status`,
    /// `logs`).
    Daemon {
        #[command(subcommand)]
        action: daemon::DaemonAction,
    },

    /// Synthesize speech from text (auto-uses running local daemon, `--server`, or local Metal).
    #[command(alias = "synth")]
    Speak(Box<SpeakArgs>),

    /// Manage reusable cloned & designed voices (shared between CLI and `voxcpm serve` WebUI).
    Voice {
        #[command(subcommand)]
        action: VoiceAction,
    },

    /// List built-in Voice Design presets usable with `--preset <id>`.
    Presets,

    /// Pre-download a VoxCPM2 safetensors checkpoint from HuggingFace Hub into the local cache.
    Download(DownloadArgs),

    /// Print Apple Silicon Metal GPU runtime, default model, and daemon status information.
    Info,
}

#[derive(Debug, Subcommand)]
enum VoiceAction {
    /// List all saved voices in the voice library.
    List,
    /// Save or update a reusable cloned/designed voice profile.
    Save(VoiceSaveArgs),
    /// Show detailed metadata for a saved voice profile.
    Show {
        /// Voice profile name (`[a-zA-Z0-9_-]{1,64}`).
        name: String,
    },
    /// Delete a saved voice profile.
    Delete {
        /// Voice profile name to delete.
        name: String,
    },
}

#[derive(Debug, Args)]
struct VoiceSaveArgs {
    /// Voice profile name (`[a-zA-Z0-9_-]{1,64}`).
    name: String,

    /// Optional human-readable notes about this voice.
    #[arg(long, short = 'd')]
    description: Option<String>,

    /// Optional default natural-language Voice Design / style instruction.
    #[arg(long, short = 'i')]
    instruct: Option<String>,

    /// Reference WAV file for controllable timbre cloning.
    #[arg(long)]
    ref_audio: Option<PathBuf>,

    /// Continuation WAV file for Ultimate Cloning (requires --prompt-text).
    #[arg(long)]
    prompt_audio: Option<PathBuf>,

    /// Verbatim transcript of --prompt-audio.
    #[arg(long)]
    prompt_text: Option<String>,

    /// Disable automatic VAD silence trimming when using this voice.
    #[arg(long)]
    no_trim_silence: bool,
}

#[derive(Debug, Args)]
struct SpeakArgs {
    /// Text to synthesize (pass '-' to read from stdin, or use --file).
    text: Option<String>,

    /// Read text from a UTF-8 file instead of positional argument.
    #[arg(long, short = 'f')]
    file: Option<PathBuf>,

    /// Output WAV file path (48 kHz 16-bit PCM).
    #[arg(long, short = 'o')]
    output: Option<PathBuf>,

    /// Play audio in real time via CoreAudio while generating.
    #[arg(long, short = 'p')]
    play: bool,

    /// Model repo ID, shorthand (`8bit`, `4bit`, `bf16`), or local directory path.
    /// When omitted, reuses any running local daemon or defaults to `8bit`.
    #[arg(long, short = 'm', env = "VOXCPM_MODEL")]
    model: Option<String>,

    /// Optional OpenBMB VoxCPM2 LoRA checkpoint directory or `.safetensors` file (forces local
    /// execution when set).
    #[arg(long, env = "VOXCPM_LORA")]
    lora: Option<PathBuf>,

    /// Use a saved voice profile from the voice library (`voxcpm voice list`).
    #[arg(long, short = 'v')]
    voice: Option<String>,

    /// Use a built-in Voice Design preset (`voxcpm presets`).
    #[arg(long)]
    preset: Option<String>,

    /// Natural-language voice design / style description (prepended as `(instruct)text`).
    #[arg(long, short = 'i')]
    instruct: Option<String>,

    /// Reference WAV file for controllable zero-shot voice cloning.
    #[arg(long)]
    ref_audio: Option<PathBuf>,

    /// Continuation WAV file for Ultimate Cloning (requires --prompt-text).
    #[arg(long)]
    prompt_audio: Option<PathBuf>,

    /// Verbatim transcript of --prompt-audio.
    #[arg(long)]
    prompt_text: Option<String>,

    /// Disable automatic energy-based VAD silence trimming on reference/prompt audio.
    #[arg(long)]
    no_trim_silence: bool,

    /// CFM Euler denoising steps per patch (default 10; 1-4 for distilled checkpoints).
    #[arg(long, default_value_t = 10)]
    steps: usize,

    /// Classifier-Free Guidance scale (default 2.0; 1.0 for CFG-free checkpoints).
    #[arg(long, default_value_t = 2.0)]
    cfg: f32,

    /// Disable CFG-Zero* (enable single-branch fast path when --cfg 1.0).
    #[arg(long)]
    no_cfg_zero_star: bool,

    /// Speech speed multiplier in `0.5..=2.0` (e.g. `1.2` for 1.2x).
    #[arg(long, short = 's', default_value_t = 1.0)]
    speed: f32,

    /// Disable pitch preservation when changing speed (classic varispeed where pitch scales with
    /// speed). By default, pitch is preserved (iMovie-style Preserve Pitch).
    #[arg(long)]
    no_preserve_pitch: bool,

    /// Pitch fine-tuning in semitones (`-6.0..=+6.0`, default `0.0`, e.g. `-1.0` for warmer tone).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pitch: f32,

    /// Sampling noise temperature (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,

    /// Maximum audio patches per text chunk (default 2000 ≈ 320s).
    #[arg(long, default_value_t = 2000)]
    max_tokens: usize,

    /// Optional RNG seed for reproducible output.
    #[arg(long)]
    seed: Option<u64>,

    /// Enable streaming AudioVAE decoding (automatically enabled with --play).
    #[arg(long)]
    stream: bool,

    /// Patches accumulated per streaming audio chunk (default 2 = 320ms).
    #[arg(long, default_value_t = 2)]
    stream_chunk_patches: usize,

    /// Disable automatic punctuation-aware chunking for long text.
    #[arg(long)]
    no_chunk: bool,

    /// Max weighted text length per chunk when auto-chunking is enabled (default 180).
    #[arg(long, default_value_t = 180)]
    chunk_max_units: usize,

    /// Disable automatic Markdown/symbol/whitespace text normalization before synthesis.
    #[arg(long)]
    no_normalize: bool,

    /// Disable automatic badcase retry on runaway non-streaming segments.
    #[arg(long)]
    no_retry_badcase: bool,
}

#[derive(Debug, Args)]
struct DownloadArgs {
    /// Model shorthand (`8bit`, `4bit`, `bf16`) or HuggingFace repo ID.
    #[arg(default_value = DEFAULT_MODEL_REPO)]
    model: String,
}

fn open_voice_store(custom_dir: Option<PathBuf>) -> Result<VoiceStore> {
    let dir = custom_dir.unwrap_or_else(VoiceStore::default_dir);
    VoiceStore::open(&dir).with_context(|| format!("failed to open voice store {}", dir.display()))
}

async fn read_input_text(args: &SpeakArgs) -> Result<String> {
    if let Some(path) = &args.file {
        return tokio::fs::read_to_string(path)
            .await
            .with_context(|| format!("failed to read text file {}", path.display()));
    }
    match args.text.as_deref() {
        Some("-") => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("failed to read text from stdin")?;
            Ok(buf)
        }
        Some(t) => Ok(t.to_string()),
        None => bail!("provide text as an argument, '-', or via --file <path>"),
    }
}

fn build_voice_prompt(args: &SpeakArgs) -> Result<Option<VoicePrompt>> {
    let trim = !args.no_trim_silence;
    if args.ref_audio.is_none() && args.prompt_audio.is_none() {
        return Ok(None);
    }
    if args.prompt_audio.is_some() && args.prompt_text.is_none() {
        bail!("--prompt-text is required when --prompt-audio is specified");
    }

    let ref_audio = match &args.ref_audio {
        Some(path) => Some(
            voxcpm_rs_core::audio::read_wav_mono(path)
                .with_context(|| format!("failed to read ref audio {}", path.display()))?,
        ),
        None => None,
    };
    let prompt_audio = match &args.prompt_audio {
        Some(path) => Some(
            voxcpm_rs_core::audio::read_wav_mono(path)
                .with_context(|| format!("failed to read prompt audio {}", path.display()))?,
        ),
        None => None,
    };

    Ok(Some(VoicePrompt {
        ref_audio,
        prompt_audio,
        prompt_text: args.prompt_text.clone(),
        trim_silence_vad: trim,
    }))
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("warn,voxcpm_rs_core=info,voxcpm=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Serve(args) => server::run(cli.voices_dir, args).await,
        Command::Daemon { action } => daemon::run_daemon(cli.voices_dir, action).await,
        Command::Info => run_info(cli.server, cli.local, cli.voices_dir).await,
        Command::Presets => run_presets(cli.server).await,
        Command::Download(args) => run_download(args),
        Command::Voice { action } => run_voice(cli.server, cli.voices_dir, action).await,
        Command::Speak(args) => run_speak(cli.server, cli.local, cli.voices_dir, *args).await,
    }
}

async fn run_info(
    server_url: Option<String>,
    force_local: bool,
    voices_dir: Option<PathBuf>,
) -> Result<()> {
    let voices_path = voices_dir.unwrap_or_else(VoiceStore::default_dir);
    let remote_status = if let Some(url) = &server_url {
        let client = VoxCpmClient::new(url)?;
        let health = client.health(Duration::from_secs(5)).await?;
        Some((client.base_url().to_owned(), health))
    } else if !force_local {
        daemon::discover_local_server().await
    } else {
        None
    };

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "voxcpm {} (Zero-MLX Native Apple Metal Rust Engine)",
        env!("CARGO_PKG_VERSION")
    )?;
    writeln!(out, "Default model : {DEFAULT_MODEL_REPO}")?;
    writeln!(
        out,
        "Shorthands    : 8bit (~3.2 GB) | 4bit (~2.3 GB) | bf16 (~4.6 GB)"
    )?;
    writeln!(out, "Output format : 48,000 Hz mono PCM (AudioVAE V2)")?;
    writeln!(out, "Voice library : {}", voices_path.display())?;
    match voxcpm_metal_runtime::MetalContext::new() {
        Ok(metal) => {
            writeln!(
                out,
                "Metal GPU     : {} (working set {} MiB, Metal 4 NAX: {}, AOT metallib: {} KiB)",
                metal.device_name(),
                metal.recommended_max_working_set_mib(),
                if metal.supports_nax() {
                    "enabled"
                } else {
                    "Metal 3 fallback"
                },
                metal.aot_metallib_kb(),
            )?;
        }
        Err(err) => {
            writeln!(out, "Metal GPU     : unavailable ({err})")?;
        }
    }
    match remote_status {
        Some((url, h)) => {
            let model_state = if h.model_loaded { "loaded" } else { "unloaded" };
            let idle_info = match (h.model_loaded, h.idle_timeout_secs) {
                (true, Some(limit)) => format!(
                    "model={model_state}, unload in {}",
                    format_duration_secs(limit.saturating_sub(h.idle_secs))
                ),
                (false, Some(_)) => format!("model={model_state}, auto-reloads on request"),
                (_, None) => format!("model={model_state}, keep-alive"),
            };
            writeln!(
                out,
                "Active server : {url} (mode={}, pid={}, {}, {idle_info})",
                h.mode, h.pid, h.model
            )?;
        }
        None => {
            writeln!(
                out,
                "Active server : not running (start with `voxcpm daemon start`)"
            )?;
        }
    }
    Ok(())
}

async fn run_presets(server_url: Option<String>) -> Result<()> {
    if let Some(url) = server_url {
        let client = VoxCpmClient::new(&url)?;
        let presets = client.presets().await?;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "{:<20} {:<15} {:<38} INSTRUCT",
            "ID", "CATEGORY", "LABEL (EN / 中文)"
        )?;
        writeln!(out, "{}", "-".repeat(110))?;
        for preset in presets {
            writeln!(
                out,
                "{:<20} {:<15} {:<38} {}",
                preset.id,
                preset.category,
                format!("{} / {}", preset.label, preset.label_zh),
                preset.instruct
            )?;
        }
        return Ok(());
    }

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{:<20} {:<15} {:<38} INSTRUCT",
        "ID", "CATEGORY", "LABEL (EN / 中文)"
    )?;
    writeln!(out, "{}", "-".repeat(110))?;
    for preset in BUILTIN_PRESETS {
        writeln!(
            out,
            "{:<20} {:<15} {:<38} {}",
            preset.id,
            preset.category,
            format!("{} / {}", preset.label, preset.label_zh),
            preset.instruct
        )?;
    }
    Ok(())
}

fn print_voice_list(profiles: &[VoiceProfileMeta], location: &str) -> Result<()> {
    let mut out = io::stdout().lock();
    if profiles.is_empty() {
        writeln!(
            out,
            "No saved voices in {location}. Use `voxcpm voice save <name> --ref-audio <wav>` to \
             add one."
        )?;
        return Ok(());
    }
    writeln!(
        out,
        "{:<22} {:<8} {:<10} {:<6} DESCRIPTION / INSTRUCT",
        "NAME", "REF", "PROMPT", "VAD"
    )?;
    writeln!(out, "{}", "-".repeat(88))?;
    for p in profiles {
        let ref_str = p
            .ref_duration_secs
            .map_or_else(|| "-".to_string(), |d| format!("{d:.1}s"));
        let prompt_str = p
            .prompt_duration_secs
            .map_or_else(|| "-".to_string(), |d| format!("{d:.1}s"));
        let note = p
            .description
            .as_deref()
            .or(p.instruct.as_deref())
            .unwrap_or("");
        writeln!(
            out,
            "{:<22} {:<8} {:<10} {:<6} {note}",
            p.name.as_str(),
            ref_str,
            prompt_str,
            if p.trim_silence_vad { "on" } else { "off" }
        )?;
    }
    Ok(())
}

fn print_voice_detail(meta: &VoiceProfileMeta) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "Name        : {}", meta.name)?;
    if let Some(d) = &meta.description {
        writeln!(out, "Description : {d}")?;
    }
    if let Some(i) = &meta.instruct {
        writeln!(out, "Instruct    : {i}")?;
    }
    writeln!(
        out,
        "Ref audio   : {}",
        meta.ref_duration_secs
            .map_or_else(|| "none".into(), |d| format!("{d:.2}s"))
    )?;
    writeln!(
        out,
        "Prompt audio: {}",
        meta.prompt_duration_secs
            .map_or_else(|| "none".into(), |d| format!("{d:.2}s"))
    )?;
    if let Some(pt) = &meta.prompt_text {
        writeln!(out, "Prompt text : {pt}")?;
    }
    writeln!(out, "VAD trim    : {}", meta.trim_silence_vad)?;
    Ok(())
}

async fn run_voice(
    server_url: Option<String>,
    voices_dir: Option<PathBuf>,
    action: VoiceAction,
) -> Result<()> {
    if let Some(url) = server_url {
        let client = VoxCpmClient::new(&url)?;
        return run_voice_via_http(&client, action).await;
    }

    let store = open_voice_store(voices_dir)?;
    match action {
        VoiceAction::List => {
            let profiles = store.list()?;
            print_voice_list(&profiles, &store.root().display().to_string())?;
        }
        VoiceAction::Save(args) => {
            let name = VoiceName::parse(&args.name)?;
            let ref_wav_bytes = match &args.ref_audio {
                Some(p) => Some(
                    tokio::fs::read(p)
                        .await
                        .with_context(|| format!("failed to read {}", p.display()))?,
                ),
                None => None,
            };
            let prompt_wav_bytes = match &args.prompt_audio {
                Some(p) => Some(
                    tokio::fs::read(p)
                        .await
                        .with_context(|| format!("failed to read {}", p.display()))?,
                ),
                None => None,
            };
            let meta = store.save(SaveVoiceInput {
                name,
                description: args.description,
                instruct: args.instruct,
                ref_wav_bytes,
                prompt_wav_bytes,
                prompt_text: args.prompt_text,
                trim_silence_vad: !args.no_trim_silence,
            })?;
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Saved voice '{}' in {} (ref={}, prompt={})",
                meta.name,
                store.root().display(),
                meta.ref_duration_secs
                    .map_or_else(|| "none".into(), |d| format!("{d:.2}s")),
                meta.prompt_duration_secs
                    .map_or_else(|| "none".into(), |d| format!("{d:.2}s")),
            )?;
        }
        VoiceAction::Show { name } => {
            let name = VoiceName::parse(&name)?;
            let meta = store.get(&name)?;
            print_voice_detail(&meta)?;
        }
        VoiceAction::Delete { name } => {
            let name = VoiceName::parse(&name)?;
            store.delete(&name)?;
            let mut out = io::stdout().lock();
            writeln!(out, "Deleted voice '{name}'")?;
        }
    }
    Ok(())
}

async fn run_voice_via_http(client: &VoxCpmClient, action: VoiceAction) -> Result<()> {
    match action {
        VoiceAction::List => {
            let profiles = client.list_voices().await?;
            print_voice_list(&profiles, client.base_url())?;
        }
        VoiceAction::Save(args) => {
            let _ = VoiceName::parse(&args.name)?;
            let ref_audio_wav_base64 = match &args.ref_audio {
                Some(p) => {
                    let bytes = tokio::fs::read(p)
                        .await
                        .with_context(|| format!("failed to read {}", p.display()))?;
                    Some(BASE64.encode(bytes))
                }
                None => None,
            };
            let prompt_audio_wav_base64 = match &args.prompt_audio {
                Some(p) => {
                    let bytes = tokio::fs::read(p)
                        .await
                        .with_context(|| format!("failed to read {}", p.display()))?;
                    Some(BASE64.encode(bytes))
                }
                None => None,
            };
            let meta = client
                .save_voice(&SaveVoiceRequest {
                    name: args.name,
                    description: args.description,
                    instruct: args.instruct,
                    ref_audio_wav_base64,
                    prompt_audio_wav_base64,
                    prompt_text: args.prompt_text,
                    trim_silence_vad: !args.no_trim_silence,
                })
                .await?;
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Saved voice '{}' on {} (ref={}, prompt={})",
                meta.name,
                client.base_url(),
                meta.ref_duration_secs
                    .map_or_else(|| "none".into(), |d| format!("{d:.2}s")),
                meta.prompt_duration_secs
                    .map_or_else(|| "none".into(), |d| format!("{d:.2}s")),
            )?;
        }
        VoiceAction::Show { name } => {
            let parsed = VoiceName::parse(&name)?;
            let meta = client.get_voice(parsed.as_str()).await?;
            print_voice_detail(&meta)?;
        }
        VoiceAction::Delete { name } => {
            let parsed = VoiceName::parse(&name)?;
            client.delete_voice(parsed.as_str()).await?;
            let mut out = io::stdout().lock();
            writeln!(out, "Deleted voice '{}' on {}", parsed, client.base_url())?;
        }
    }
    Ok(())
}

fn run_download(args: DownloadArgs) -> Result<()> {
    let repo = expand_model_shorthand(&args.model);
    let resolved =
        resolve_model_files(&repo).with_context(|| format!("failed to download model '{repo}'"))?;
    let mut out = io::stdout().lock();
    writeln!(out, "Model directory : {}", resolved.model_dir.display())?;
    writeln!(out, "Config          : {}", resolved.config_path.display())?;
    writeln!(
        out,
        "Tokenizer       : {}",
        resolved.tokenizer_path.display()
    )?;
    writeln!(out, "Weight shards   : {}", resolved.weight_files.len())?;
    for w in &resolved.weight_files {
        writeln!(out, "  - {}", w.display())?;
    }
    Ok(())
}

async fn run_speak(
    server_url: Option<String>,
    force_local: bool,
    voices_dir: Option<PathBuf>,
    args: SpeakArgs,
) -> Result<()> {
    if args.output.is_none() && !args.play {
        bail!("specify --output <path.wav> and/or --play");
    }
    if args.prompt_audio.is_some() && args.prompt_text.is_none() {
        bail!("--prompt-text is required when --prompt-audio is specified");
    }

    let text = read_input_text(&args).await?;

    // 1. Explicit `--server` / `VOXCPM_SERVER`: always call HTTP, never silently fall back.
    if let Some(url) = server_url {
        let client = VoxCpmClient::new(&url)?;
        let health = client.health(Duration::from_secs(5)).await?;
        if let Some(req_model) = &args.model {
            let expanded = expand_model_shorthand(req_model);
            if expanded != health.model {
                let mut err = io::stderr().lock();
                writeln!(
                    err,
                    "Note: server at {} is serving '{}' (requested '{}'); proceeding with server \
                     model",
                    client.base_url(),
                    health.model,
                    expanded
                )?;
            }
        }
        return speak_via_http(&client, &health, text, &args).await;
    }

    // 2. Auto-discovery when `--local` and `--lora` are not specified.
    if !force_local
        && args.lora.is_none()
        && let Some((url, health)) = daemon::discover_local_server().await
    {
        let model_matches = match &args.model {
            None => true,
            Some(req_model) => expand_model_shorthand(req_model) == health.model,
        };
        if model_matches {
            let client = VoxCpmClient::new(&url)?;
            return speak_via_http(&client, &health, text, &args).await;
        }
        if let Some(req_model) = &args.model {
            let mut err = io::stderr().lock();
            writeln!(
                err,
                "Note: running local server uses '{}', requested '{}'; running locally",
                health.model,
                expand_model_shorthand(req_model)
            )?;
        }
    }

    // 3. Standalone in-process native Metal execution.
    speak_local(voices_dir, text, args).await
}

async fn speak_via_http(
    client: &VoxCpmClient,
    health: &HealthResponse,
    text: String,
    args: &SpeakArgs,
) -> Result<()> {
    let ref_audio_wav_base64 = match &args.ref_audio {
        Some(path) => {
            let bytes = tokio::fs::read(path)
                .await
                .with_context(|| format!("failed to read ref audio {}", path.display()))?;
            Some(BASE64.encode(bytes))
        }
        None => None,
    };
    let prompt_audio_wav_base64 = match &args.prompt_audio {
        Some(path) => {
            let bytes = tokio::fs::read(path)
                .await
                .with_context(|| format!("failed to read prompt audio {}", path.display()))?;
            Some(BASE64.encode(bytes))
        }
        None => None,
    };

    let payload = TtsRequest {
        text,
        instruct: args.instruct.clone(),
        preset: args.preset.clone(),
        voice: args.voice.clone(),
        ref_audio_wav_base64,
        prompt_audio_wav_base64,
        prompt_text: args.prompt_text.clone(),
        trim_silence_vad: !args.no_trim_silence,
        steps: args.steps,
        cfg: args.cfg,
        use_cfg_zero_star: !args.no_cfg_zero_star,
        temperature: args.temperature,
        speed: args.speed,
        preserve_pitch: !args.no_preserve_pitch,
        pitch_semitones: args.pitch,
        max_tokens: args.max_tokens,
        seed: args.seed,
        auto_chunk: !args.no_chunk,
        chunk_max_units: args.chunk_max_units,
        stream_chunk_patches: args.stream_chunk_patches,
        normalize_text: !args.no_normalize,
        retry_badcase: !args.no_retry_badcase,
    };

    let sample_rate = health.sample_rate.max(1);
    let use_stream = args.stream || args.play;
    let start = Instant::now();

    if use_stream {
        let player = if args.play {
            Some(playback::StreamingPlayer::open(sample_rate)?)
        } else {
            None
        };

        let resp = client.synthesize_stream(&payload).await?;
        let mut stream = resp.bytes_stream();
        let mut decoder = Pcm16StreamDecoder::default();
        let mut collected: Vec<f32> = Vec::new();
        let mut total_samples: usize = 0;
        let mut ttfa: Option<Duration> = None;

        while let Some(chunk_res) = stream.next().await {
            let bytes = chunk_res.context("interrupted while reading PCM stream from server")?;
            let samples = decoder.decode_chunk(&bytes);
            if samples.is_empty() {
                continue;
            }
            if ttfa.is_none() {
                ttfa = Some(start.elapsed());
            }
            total_samples = total_samples.saturating_add(samples.len());
            if let Some(p) = &player {
                p.push(&samples)?;
            }
            if args.output.is_some() {
                collected.extend_from_slice(&samples);
            }
        }

        let elapsed = start.elapsed();
        if let Some(p) = &player {
            p.drain().await;
        }
        if let Some(out_path) = &args.output {
            write_wav_pcm16(out_path, &collected, sample_rate)
                .with_context(|| format!("failed to write {}", out_path.display()))?;
        }

        let audio_secs = total_samples as f64 / f64::from(sample_rate);
        let rtf = if audio_secs > 0.0 {
            elapsed.as_secs_f64() / audio_secs
        } else {
            0.0
        };
        let mut err = io::stderr().lock();
        writeln!(
            err,
            "Done (via {}) | audio={:.2}s | ttfa={}ms | elapsed={:.2}s | RTF={:.3} (<1.0 faster \
             than realtime)",
            client.base_url(),
            audio_secs,
            ttfa.unwrap_or(elapsed).as_millis(),
            elapsed.as_secs_f64(),
            rtf,
        )?;
        if let Some(out_path) = &args.output {
            writeln!(err, "Saved: {}", out_path.display())?;
        }
        return Ok(());
    }

    let wav_resp = client.synthesize_wav(&payload).await?;
    let elapsed = start.elapsed();
    if let Some(out_path) = &args.output {
        tokio::fs::write(out_path, &wav_resp.wav_bytes)
            .await
            .with_context(|| format!("failed to write {}", out_path.display()))?;
    }

    let t = wav_resp.telemetry;
    let cache_tag = match t.prompt_cache_hit {
        Some(true) => " | prompt_cache=hit",
        Some(false) => " | prompt_cache=miss",
        None => "",
    };
    let mut err = io::stderr().lock();
    writeln!(
        err,
        "Done (via {}) | audio={:.2}s | ttfa={}ms | elapsed={:.2}s | RTF={:.3} | patches={} | \
         peak_mem={:.2} GB{cache_tag}",
        client.base_url(),
        t.duration_secs.unwrap_or(0.0),
        t.ttfa_ms.unwrap_or(0),
        elapsed.as_secs_f64(),
        t.rtf.unwrap_or(0.0),
        t.patches.unwrap_or(0),
        t.peak_memory_mb.unwrap_or(0.0) / 1000.0,
    )?;
    if let Some(out_path) = &args.output {
        writeln!(err, "Saved: {}", out_path.display())?;
    }
    Ok(())
}

async fn speak_local(voices_dir: Option<PathBuf>, text: String, args: SpeakArgs) -> Result<()> {
    let inline_prompt = build_voice_prompt(&args)?;
    let model_arg = args.model.as_deref().unwrap_or(DEFAULT_MODEL_REPO);
    let model_spec = expand_model_shorthand(model_arg);

    let mut req = SynthesisRequest::builder()
        .text(text)
        .inference_timesteps(args.steps)
        .cfg_value(args.cfg)
        .use_cfg_zero_star(!args.no_cfg_zero_star)
        .temperature(args.temperature)
        .speed(args.speed)
        .preserve_pitch(!args.no_preserve_pitch)
        .pitch_semitones(args.pitch)
        .max_tokens(args.max_tokens)
        .stream_chunk_patches(args.stream_chunk_patches)
        .auto_chunk(!args.no_chunk)
        .chunk_max_units(args.chunk_max_units)
        .normalize_text(!args.no_normalize)
        .retry_badcase(!args.no_retry_badcase)
        .build();
    req.instruct = args.instruct;
    req.voice_prompt = inline_prompt;
    req.seed = args.seed;

    if let Some(voice_name) = &args.voice {
        let store = open_voice_store(voices_dir)?;
        let parsed = VoiceName::parse(voice_name)?;
        req = req.with_saved_voice(&store, &parsed)?;
    }
    if let Some(preset_id) = &args.preset {
        req = req.with_preset(preset_id)?;
    }

    let handle =
        InferenceEngine::spawn_with_lora(&model_spec, args.lora.clone(), DEFAULT_QUEUE_CAPACITY)
            .await
            .with_context(|| format!("failed to load model '{model_spec}'"))?;
    let engine = handle.engine();
    let sample_rate = engine.sample_rate();

    let use_stream = args.stream || args.play;
    let mut collected: Vec<f32> = Vec::new();
    let stats = if use_stream {
        let player = if args.play {
            Some(playback::StreamingPlayer::open(sample_rate)?)
        } else {
            None
        };

        let mut rx = engine.synthesize_stream(req, 16).await?;
        let mut final_stats = None;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Chunk(chunk) => {
                    if let Some(p) = &player {
                        p.push(&chunk.samples)?;
                    }
                    if args.output.is_some() {
                        collected.extend_from_slice(&chunk.samples);
                    }
                }
                StreamEvent::Done(s) => {
                    final_stats = Some(s);
                    break;
                }
                StreamEvent::Error(e) => {
                    handle.shutdown().await;
                    return Err(e.into());
                }
            }
        }
        if let Some(p) = &player {
            p.drain().await;
        }
        final_stats.ok_or_else(|| anyhow::anyhow!("synthesis stream ended unexpectedly"))?
    } else {
        let (samples, stats) = engine.synthesize(req).await?;
        collected = samples;
        stats
    };

    if let Some(out_path) = &args.output {
        write_wav_pcm16(out_path, &collected, sample_rate)
            .with_context(|| format!("failed to write {}", out_path.display()))?;
    }

    handle.shutdown().await;

    let mut err = io::stderr().lock();
    writeln!(
        err,
        "Done | audio={:.2}s | ttfa={}ms | elapsed={:.2}s | RTF={:.3} (<1.0 faster than realtime) \
         | patches={} | peak_mem={:.2} GB",
        stats.audio_duration_secs,
        stats.ttfa.as_millis(),
        stats.elapsed.as_secs_f64(),
        stats.rtf,
        stats.audio_patches,
        stats.peak_memory_bytes as f64 / 1e9,
    )?;
    if let Some(out_path) = &args.output {
        writeln!(err, "Saved: {}", out_path.display())?;
    }
    Ok(())
}
