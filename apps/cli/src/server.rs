//! Embedded HTTP, streaming PCM, Voice Library API, Studio WebUI (`/`), interactive docs
//! (`/docs`), authenticated shutdown (`/internal/shutdown`), and idle model-unload server for
//! `voxcpm serve` and `voxcpm daemon start`.

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post, put},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use clap::Args;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Notify};
use tracing::{info, warn};
use voxcpm_rs_core::{
    BUILTIN_PRESETS, ClipId, DEFAULT_MODEL_REPO, DEFAULT_QUEUE_CAPACITY, DatasetName, DatasetStore,
    InferenceEngine, RecordingStyle, SaveVoiceInput, StreamEvent, SynthesisRequest, VoiceAudioKind,
    VoiceName, VoicePreset, VoicePrompt, VoiceStore,
    audio::encode_wav_pcm16_bytes,
    expand_model_shorthand,
    text::{chunk_text, normalize_text},
};

use crate::{
    client::{HealthResponse, SERVICE_IDENTIFIER, SHUTDOWN_TOKEN_HEADER},
    daemon::{
        DEFAULT_BIND_ADDR, DaemonState, connectable_url, format_duration_secs,
        generate_shutdown_token, log_path, now_unix_secs, parse_idle_timeout, remove_state_if_pid,
        write_state,
    },
};

/// Embedded single-file offline-first Studio WebUI (`GET /`).
const STUDIO_HTML: &str = include_str!("../assets/index.html");

/// Embedded single-file offline-first interactive API & Rust Crate documentation page (`GET
/// /docs`).
const DOCS_HTML: &str = include_str!("../assets/docs.html");

/// Maximum JSON request body size (20 MiB — covers base64-encoded WAV voice prompts up to 15 MiB).
const MAX_REQUEST_BODY_BYTES: usize = 20 * 1024 * 1024;

/// CLI arguments for `voxcpm serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Model shorthand (`8bit`, `4bit`, `bf16`), HF repo ID, or local directory path.
    #[arg(long, short = 'm', default_value = DEFAULT_MODEL_REPO, env = "VOXCPM_MODEL")]
    pub model: String,

    /// Optional OpenBMB VoxCPM2 LoRA checkpoint directory or `.safetensors` file.
    #[arg(long, env = "VOXCPM_LORA")]
    pub lora: Option<PathBuf>,

    /// Address to bind the local HTTP server & WebUI to.
    #[arg(
        long,
        short = 'b',
        default_value = DEFAULT_BIND_ADDR,
        env = "VOXCPM_BIND"
    )]
    pub bind: SocketAddr,

    /// Maximum queued inference requests before applying backpressure.
    #[arg(long, default_value_t = DEFAULT_QUEUE_CAPACITY)]
    pub queue_capacity: usize,

    /// Optional idle timeout before unloading Metal model weights to free unified memory
    /// (e.g. `30m`, `1h`, `90s`; `0` or `off` to keep model resident forever).
    /// The HTTP server stays alive and automatically reloads the model on the next synthesis
    /// request. Disabled by default for foreground `voxcpm serve`; `voxcpm daemon start` defaults
    /// to `30m`.
    #[arg(long, env = "VOXCPM_IDLE_TIMEOUT")]
    pub idle_timeout: Option<String>,

    /// Internal flag passed by `voxcpm daemon start` when spawning the detached child process.
    #[arg(long, hide = true)]
    pub daemon_child: bool,
}

/// Lock-free monotonic request activity tracker powering `/health` telemetry and idle model unload.
#[derive(Debug)]
struct ActivityTracker {
    started_at: Instant,
    last_activity_ms: AtomicU64,
    in_flight: AtomicUsize,
    total_requests: AtomicU64,
    idle_timeout: Option<Duration>,
}

impl ActivityTracker {
    fn new(idle_timeout: Option<Duration>) -> Self {
        Self {
            started_at: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            idle_timeout,
        }
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Record a short non-streaming request and reset the idle timer.
    fn touch(&self) {
        self.last_activity_ms
            .store(self.elapsed_ms(), Ordering::Release);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Begin tracking a potentially long-running or streaming request.
    ///
    /// While the returned [`ActivityGuard`] is alive, `idle_duration()` stays zero so the idle
    /// watchdog never shuts down an active synthesis or streaming transfer.
    fn begin_request(self: &Arc<Self>) -> ActivityGuard {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.last_activity_ms
            .store(self.elapsed_ms(), Ordering::Release);
        ActivityGuard {
            tracker: Arc::clone(self),
        }
    }

    fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    fn total_requests(&self) -> u64 {
        self.total_requests.load(Ordering::Relaxed)
    }

    fn idle_duration(&self) -> Duration {
        if self.in_flight() > 0 {
            return Duration::ZERO;
        }
        let last = self.last_activity_ms.load(Ordering::Acquire);
        let now = self.elapsed_ms();
        Duration::from_millis(now.saturating_sub(last))
    }

    fn idle_timeout_secs(&self) -> Option<u64> {
        self.idle_timeout.map(|d| d.as_secs())
    }
}

struct ActivityGuard {
    tracker: Arc<ActivityTracker>,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        self.tracker
            .last_activity_ms
            .store(self.tracker.elapsed_ms(), Ordering::Release);
        self.tracker.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone)]
struct AppState {
    engine: InferenceEngine,
    voices: Arc<VoiceStore>,
    datasets: Arc<DatasetStore>,
    activity: Arc<ActivityTracker>,
    shutdown_notify: Arc<Notify>,
    shutdown_token: Arc<String>,
    mode: &'static str,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TtsPayload {
    text: String,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    ref_audio_wav_base64: Option<String>,
    #[serde(default)]
    prompt_audio_wav_base64: Option<String>,
    #[serde(default)]
    prompt_text: Option<String>,
    #[serde(default = "default_true")]
    trim_silence_vad: bool,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_cfg")]
    cfg: f32,
    #[serde(default = "default_true")]
    use_cfg_zero_star: bool,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_speed")]
    speed: f32,
    #[serde(default = "default_true")]
    preserve_pitch: bool,
    #[serde(default)]
    pitch_semitones: f32,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default = "default_true")]
    auto_chunk: bool,
    #[serde(default = "default_chunk_max_units")]
    chunk_max_units: usize,
    #[serde(default = "default_stream_chunk_patches")]
    stream_chunk_patches: usize,
    #[serde(default = "default_true")]
    normalize_text: bool,
    #[serde(default = "default_true")]
    retry_badcase: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SaveVoicePayload {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default)]
    ref_audio_wav_base64: Option<String>,
    #[serde(default)]
    prompt_audio_wav_base64: Option<String>,
    #[serde(default)]
    prompt_text: Option<String>,
    #[serde(default = "default_true")]
    trim_silence_vad: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ChunkPreviewPayload {
    text: String,
    #[serde(default = "default_chunk_max_units")]
    chunk_max_units: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CreateDatasetPayload {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default = "default_true")]
    seed_default_prompts: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddClipsPayload {
    #[serde(default)]
    style: RecordingStyle,
    text: String,
    #[serde(default = "default_true")]
    auto_split: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct UpdateClipPayload {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    style: Option<RecordingStyle>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct UploadClipAudioPayload {
    audio_wav_base64: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChunkPreviewResponse {
    chunks: Vec<String>,
}

fn default_steps() -> usize {
    10
}
fn default_cfg() -> f32 {
    2.0
}
fn default_temp() -> f32 {
    1.0
}
fn default_speed() -> f32 {
    1.0
}
fn default_max_tokens() -> usize {
    2000
}
fn default_true() -> bool {
    true
}
fn default_chunk_max_units() -> usize {
    180
}
fn default_stream_chunk_patches() -> usize {
    2
}

fn decode_optional_base64(
    input: Option<&str>,
    field: &str,
) -> std::result::Result<Option<Vec<u8>>, String> {
    let Some(raw) = input.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    // Strip optional `data:audio/...;base64,` data URL prefix if sent by a browser client.
    let b64 = raw.split_once(",").map_or(raw, |(_, tail)| tail);
    BASE64
        .decode(b64)
        .map(Some)
        .map_err(|e| format!("invalid base64 in {field}: {e}"))
}

impl TtsPayload {
    fn into_request(self, voices: &VoiceStore) -> std::result::Result<SynthesisRequest, String> {
        let ref_bytes =
            decode_optional_base64(self.ref_audio_wav_base64.as_deref(), "refAudioWavBase64")?;
        let prompt_bytes = decode_optional_base64(
            self.prompt_audio_wav_base64.as_deref(),
            "promptAudioWavBase64",
        )?;
        let inline_prompt = VoicePrompt::from_wav_bytes(
            ref_bytes.as_deref(),
            prompt_bytes.as_deref(),
            self.prompt_text,
            self.trim_silence_vad,
        )
        .map_err(|e| e.to_string())?;

        let mut req = SynthesisRequest::builder()
            .text(self.text)
            .inference_timesteps(self.steps)
            .cfg_value(self.cfg)
            .use_cfg_zero_star(self.use_cfg_zero_star)
            .temperature(self.temperature)
            .speed(self.speed)
            .preserve_pitch(self.preserve_pitch)
            .pitch_semitones(self.pitch_semitones)
            .max_tokens(self.max_tokens)
            .auto_chunk(self.auto_chunk)
            .chunk_max_units(self.chunk_max_units)
            .stream_chunk_patches(self.stream_chunk_patches)
            .normalize_text(self.normalize_text)
            .retry_badcase(self.retry_badcase)
            .build();
        req.instruct = self.instruct.filter(|s| !s.trim().is_empty());
        req.voice_prompt = inline_prompt;
        req.seed = self.seed;

        if let Some(voice_str) = self
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let name = VoiceName::parse(voice_str).map_err(|e| e.to_string())?;
            req = req
                .with_saved_voice(voices, &name)
                .map_err(|e| e.to_string())?;
        }
        if let Some(preset_id) = self
            .preset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            req = req.with_preset(preset_id).map_err(|e| e.to_string())?;
        }

        req.validate().map_err(|e| e.to_string())?;
        Ok(req)
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ErrorBody {
    error: String,
}

fn error_response(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorBody { error: msg.into() })).into_response()
}

fn verify_shutdown_token(expected: &str, provided: Option<&str>) -> bool {
    let Some(candidate) = provided else {
        return false;
    };
    let a = expected.as_bytes();
    let b = candidate.as_bytes();
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

async fn index_html(State(state): State<AppState>) -> Html<&'static str> {
    state.activity.touch();
    Html(STUDIO_HTML)
}

async fn docs_html(State(state): State<AppState>) -> Html<&'static str> {
    state.activity.touch();
    Html(DOCS_HTML)
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    // Deliberately does NOT touch `state.activity` so health probes never reset the idle timer.
    Json(HealthResponse {
        service: SERVICE_IDENTIFIER.to_owned(),
        status: "ok".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        model: state.engine.model_id().to_owned(),
        model_loaded: state.engine.is_loaded(),
        sample_rate: state.engine.sample_rate(),
        voices_dir: state.voices.root().display().to_string(),
        pid: std::process::id(),
        mode: state.mode.to_owned(),
        uptime_secs: state.activity.uptime_secs(),
        idle_secs: state.activity.idle_duration().as_secs(),
        idle_timeout_secs: state.activity.idle_timeout_secs(),
        in_flight: state.activity.in_flight(),
        total_requests: state.activity.total_requests(),
    })
}

async fn internal_shutdown(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let provided = headers
        .get(SHUTDOWN_TOKEN_HEADER)
        .and_then(|v| v.to_str().ok());
    if !verify_shutdown_token(&state.shutdown_token, provided) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing shutdown token",
        );
    }
    info!("authenticated shutdown request received via HTTP");
    state.shutdown_notify.notify_waiters();
    StatusCode::ACCEPTED.into_response()
}

async fn list_presets(State(state): State<AppState>) -> Json<&'static [VoicePreset]> {
    state.activity.touch();
    Json(BUILTIN_PRESETS)
}

async fn preview_chunks(
    State(state): State<AppState>,
    Json(payload): Json<ChunkPreviewPayload>,
) -> Response {
    state.activity.touch();
    if payload.text.len() > voxcpm_rs_core::model::voxcpm2::MAX_TEXT_BYTES {
        return error_response(StatusCode::BAD_REQUEST, "text exceeds maximum byte limit");
    }
    let normalized = normalize_text(&payload.text);
    let source = if normalized.trim().is_empty() {
        payload.text.trim()
    } else {
        normalized.as_str()
    };
    let chunks = chunk_text(source, payload.chunk_max_units);
    Json(ChunkPreviewResponse { chunks }).into_response()
}

async fn list_voices(State(state): State<AppState>) -> Response {
    let _guard = state.activity.begin_request();
    let store = Arc::clone(&state.voices);
    match tokio::task::spawn_blocking(move || store.list()).await {
        Ok(Ok(list)) => Json(list).into_response(),
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn get_voice(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match VoiceName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.voices);
    match tokio::task::spawn_blocking(move || store.get(&parsed)).await {
        Ok(Ok(meta)) => Json(meta).into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn get_voice_audio(
    State(state): State<AppState>,
    Path((name, kind)): Path<(String, String)>,
) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match VoiceName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let audio_kind = match kind.as_str() {
        "ref" => VoiceAudioKind::Reference,
        "prompt" => VoiceAudioKind::Prompt,
        _ => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "audio kind must be 'ref' or 'prompt'",
            );
        }
    };
    let store = Arc::clone(&state.voices);
    match tokio::task::spawn_blocking(move || store.read_audio_bytes(&parsed, audio_kind)).await {
        Ok(Ok(bytes)) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn save_voice(
    State(state): State<AppState>,
    Json(payload): Json<SaveVoicePayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let name = match VoiceName::parse(&payload.name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let ref_wav_bytes = match decode_optional_base64(
        payload.ref_audio_wav_base64.as_deref(),
        "refAudioWavBase64",
    ) {
        Ok(b) => b,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let prompt_wav_bytes = match decode_optional_base64(
        payload.prompt_audio_wav_base64.as_deref(),
        "promptAudioWavBase64",
    ) {
        Ok(b) => b,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };

    let input = SaveVoiceInput {
        name,
        description: payload.description,
        instruct: payload.instruct,
        ref_wav_bytes,
        prompt_wav_bytes,
        prompt_text: payload.prompt_text,
        trim_silence_vad: payload.trim_silence_vad,
    };

    let store = Arc::clone(&state.voices);
    match tokio::task::spawn_blocking(move || store.save(input)).await {
        Ok(Ok(meta)) => (StatusCode::CREATED, Json(meta)).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn delete_voice(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match VoiceName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.voices);
    match tokio::task::spawn_blocking(move || store.delete(&parsed)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn list_datasets(State(state): State<AppState>) -> Response {
    let _guard = state.activity.begin_request();
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.list()).await {
        Ok(Ok(list)) => Json(list).into_response(),
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn create_dataset(
    State(state): State<AppState>,
    Json(payload): Json<CreateDatasetPayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let name = match DatasetName::parse(&payload.name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || {
        store.create(name, payload.description, payload.seed_default_prompts)
    })
    .await
    {
        Ok(Ok(record)) => (StatusCode::CREATED, Json(record)).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn get_dataset(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.get(&parsed)).await {
        Ok(Ok(record)) => Json(record).into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn delete_dataset(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.delete(&parsed)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn add_dataset_clips(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(payload): Json<AddClipsPayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let parsed = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || {
        store.add_clips(&parsed, payload.style, &payload.text, payload.auto_split)
    })
    .await
    {
        Ok(Ok(added)) => (StatusCode::CREATED, Json(added)).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn update_dataset_clip(
    State(state): State<AppState>,
    Path((name, clip_id)): Path<(String, String)>,
    Json(payload): Json<UpdateClipPayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let cid = match ClipId::parse(&clip_id) {
        Ok(id) => id,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || {
        store.update_clip(&ds, &cid, payload.text, payload.style)
    })
    .await
    {
        Ok(Ok(clip)) => Json(clip).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn delete_dataset_clip(
    State(state): State<AppState>,
    Path((name, clip_id)): Path<(String, String)>,
) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let cid = match ClipId::parse(&clip_id) {
        Ok(id) => id,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.delete_clip(&ds, &cid)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn get_dataset_clip_audio(
    State(state): State<AppState>,
    Path((name, clip_id)): Path<(String, String)>,
) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let cid = match ClipId::parse(&clip_id) {
        Ok(id) => id,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.read_clip_audio(&ds, &cid)).await {
        Ok(Ok(bytes)) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn save_dataset_clip_audio(
    State(state): State<AppState>,
    Path((name, clip_id)): Path<(String, String)>,
    Json(payload): Json<UploadClipAudioPayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let cid = match ClipId::parse(&clip_id) {
        Ok(id) => id,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let wav_bytes = match decode_optional_base64(Some(&payload.audio_wav_base64), "audioWavBase64")
    {
        Ok(Some(b)) => b,
        Ok(None) => return error_response(StatusCode::BAD_REQUEST, "audioWavBase64 is empty"),
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.save_clip_audio(&ds, &cid, &wav_bytes)).await {
        Ok(Ok(clip)) => Json(clip).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn clear_dataset_clip_audio(
    State(state): State<AppState>,
    Path((name, clip_id)): Path<(String, String)>,
) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let cid = match ClipId::parse(&clip_id) {
        Ok(id) => id,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.clear_clip_audio(&ds, &cid)).await {
        Ok(Ok(clip)) => Json(clip).into_response(),
        Ok(Err(e)) => error_response(StatusCode::NOT_FOUND, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn export_dataset(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let _guard = state.activity.begin_request();
    let ds = match DatasetName::parse(&name) {
        Ok(n) => n,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let store = Arc::clone(&state.datasets);
    match tokio::task::spawn_blocking(move || store.export_voxcpm2(&ds)).await {
        Ok(Ok(summary)) => Json(summary).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn synthesize_wav(
    State(state): State<AppState>,
    Json(payload): Json<TtsPayload>,
) -> Response {
    let _guard = state.activity.begin_request();
    let voices = Arc::clone(&state.voices);
    let req = match tokio::task::spawn_blocking(move || payload.into_request(&voices)).await {
        Ok(Ok(r)) => r,
        Ok(Err(msg)) => return error_response(StatusCode::BAD_REQUEST, msg),
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let result = tokio::time::timeout(Duration::from_secs(300), state.engine.synthesize(req)).await;
    let (samples, stats) = match result {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(_) => return error_response(StatusCode::GATEWAY_TIMEOUT, "synthesis timed out"),
    };

    let wav_bytes = match encode_wav_pcm16_bytes(&samples, stats.sample_rate) {
        Ok(b) => b,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    if let Ok(v) = HeaderValue::from_str(&format!("{:.4}", stats.rtf)) {
        headers.insert("x-voxcpm-rtf", v);
    }
    if let Ok(v) = HeaderValue::from_str(&stats.ttfa.as_millis().to_string()) {
        headers.insert("x-voxcpm-ttfa-ms", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.3}", stats.audio_duration_secs)) {
        headers.insert("x-voxcpm-duration-secs", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.1}", stats.peak_memory_bytes as f64 / 1e6)) {
        headers.insert("x-voxcpm-peak-memory-mb", v);
    }
    if let Ok(v) = HeaderValue::from_str(&stats.audio_patches.to_string()) {
        headers.insert("x-voxcpm-patches", v);
    }
    if let Ok(v) = HeaderValue::from_str(&stats.text_tokens.to_string()) {
        headers.insert("x-voxcpm-tokens", v);
    }
    headers.insert(
        "x-voxcpm-prompt-cache-hit",
        HeaderValue::from_static(if stats.prompt_cache_hit {
            "true"
        } else {
            "false"
        }),
    );

    (StatusCode::OK, headers, wav_bytes).into_response()
}

async fn synthesize_stream(
    State(state): State<AppState>,
    Json(payload): Json<TtsPayload>,
) -> Response {
    let guard = state.activity.begin_request();
    let voices = Arc::clone(&state.voices);
    let req = match tokio::task::spawn_blocking(move || payload.into_request(&voices)).await {
        Ok(Ok(r)) => r,
        Ok(Err(msg)) => return error_response(StatusCode::BAD_REQUEST, msg),
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let mut rx = match state.engine.synthesize_stream(req, 16).await {
        Ok(rx) => rx,
        Err(e) => return error_response(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
    };

    let (body_tx, body_rx) =
        tokio::sync::mpsc::channel::<std::result::Result<Vec<u8>, std::io::Error>>(16);
    tokio::spawn(async move {
        // Hold `ActivityGuard` for the entire lifetime of the streaming transfer.
        let _active = guard;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Chunk(chunk) => {
                    let mut bytes = Vec::with_capacity(chunk.samples.len() * 2);
                    for s in chunk.samples {
                        let q = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
                        bytes.extend_from_slice(&q.to_le_bytes());
                    }
                    if body_tx.send(Ok(bytes)).await.is_err() {
                        break;
                    }
                }
                StreamEvent::Done(_) => break,
                StreamEvent::Error(err) => {
                    let _ = body_tx
                        .send(Err(std::io::Error::other(err.to_string())))
                        .await;
                    break;
                }
            }
        }
    });

    let stream = ReceiverStream(body_rx);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("audio/pcm; rate=48000; channels=1; format=s16le"),
    );
    (StatusCode::OK, headers, Body::from_stream(stream)).into_response()
}

/// Minimal `futures_core::Stream` wrapper over `tokio::sync::mpsc::Receiver`.
struct ReceiverStream<T>(tokio::sync::mpsc::Receiver<T>);

impl<T> futures_core::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

fn spawn_idle_watchdog<IsLoaded, OnIdle, Fut>(
    activity: Arc<ActivityTracker>,
    limit: Duration,
    is_loaded: IsLoaded,
    on_idle: OnIdle,
) -> tokio::task::JoinHandle<()>
where
    IsLoaded: Fn() -> bool + Send + Sync + 'static,
    OnIdle: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let poll_interval = (limit / 4)
        .min(Duration::from_secs(5))
        .max(Duration::from_millis(200));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(poll_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip the immediate initial tick.
        ticker.tick().await;
        loop {
            ticker.tick().await;
            let idle = activity.idle_duration();
            if activity.in_flight() == 0 && idle >= limit && is_loaded() {
                info!(
                    idle_secs = idle.as_secs(),
                    limit_secs = limit.as_secs(),
                    "idle timeout reached; unloading Metal model (server remains ready for \
                     auto-reload)"
                );
                on_idle().await;
            }
        }
    })
}

/// Run the embedded Studio WebUI (`/`), interactive docs (`/docs`), and HTTP streaming TTS server.
pub async fn run(voices_dir: Option<PathBuf>, args: ServeArgs) -> Result<()> {
    let idle_timeout = match args.idle_timeout.as_deref() {
        Some(raw) => parse_idle_timeout(raw)?,
        None => None,
    };
    let mode = if args.daemon_child {
        "daemon"
    } else {
        "foreground"
    };

    #[cfg(unix)]
    if args.daemon_child {
        // Ignore SIGHUP in background daemon mode so closing the launching terminal keeps the
        // daemon alive.
        tokio::spawn(async {
            if let Ok(mut hup) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
            {
                while hup.recv().await.is_some() {
                    info!("SIGHUP ignored in daemon mode");
                }
            }
        });
    }

    let model_spec = expand_model_shorthand(&args.model);
    let voices_dir = voices_dir.unwrap_or_else(VoiceStore::default_dir);
    let voices = Arc::new(
        VoiceStore::open(&voices_dir)
            .with_context(|| format!("failed to open voice store {}", voices_dir.display()))?,
    );
    let datasets_dir = std::env::var_os("VOXCPM_DATASETS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(DatasetStore::default_dir);
    let datasets = Arc::new(
        DatasetStore::open(&datasets_dir)
            .with_context(|| format!("failed to open dataset store {}", datasets_dir.display()))?,
    );

    info!(
        version = env!("CARGO_PKG_VERSION"),
        mode,
        model = %model_spec,
        voices_dir = %voices.root().display(),
        datasets_dir = %datasets.root().display(),
        bind = %args.bind,
        idle_timeout = %idle_timeout.map_or_else(|| "off".into(), |d| format_duration_secs(d.as_secs())),
        "starting voxcpm server"
    );
    let handle =
        InferenceEngine::spawn_with_lora(&model_spec, args.lora.clone(), args.queue_capacity)
            .await
            .with_context(|| format!("failed to initialize model '{model_spec}'"))?;

    let activity = Arc::new(ActivityTracker::new(idle_timeout));
    let shutdown_notify = Arc::new(Notify::new());
    let shutdown_token = Arc::new(generate_shutdown_token()?);

    let state = AppState {
        engine: handle.engine(),
        voices,
        datasets,
        activity: Arc::clone(&activity),
        shutdown_notify: Arc::clone(&shutdown_notify),
        shutdown_token: Arc::clone(&shutdown_token),
        mode,
    };

    let app = Router::new()
        .route("/", get(index_html))
        .route("/docs", get(docs_html))
        .route("/health", get(health))
        .route("/internal/shutdown", post(internal_shutdown))
        .route("/v1/presets", get(list_presets))
        .route("/v1/chunk-preview", post(preview_chunks))
        .route("/v1/voices", get(list_voices).post(save_voice))
        .route("/v1/voices/{name}", get(get_voice).delete(delete_voice))
        .route("/v1/voices/{name}/audio/{kind}", get(get_voice_audio))
        .route("/v1/datasets", get(list_datasets).post(create_dataset))
        .route(
            "/v1/datasets/{name}",
            get(get_dataset).delete(delete_dataset),
        )
        .route("/v1/datasets/{name}/clips", post(add_dataset_clips))
        .route(
            "/v1/datasets/{name}/clips/{clip_id}",
            put(update_dataset_clip).delete(delete_dataset_clip),
        )
        .route(
            "/v1/datasets/{name}/clips/{clip_id}/audio",
            get(get_dataset_clip_audio)
                .post(save_dataset_clip_audio)
                .delete(clear_dataset_clip_audio),
        )
        .route("/v1/datasets/{name}/export", post(export_dataset))
        .route("/v1/tts", post(synthesize_wav))
        .route("/v1/tts/stream", post(synthesize_stream))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state);

    let listener = TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("failed to bind {}", args.bind))?;
    let local_addr = listener
        .local_addr()
        .with_context(|| format!("failed to resolve bound address for {}", args.bind))?;
    let client_url = connectable_url(local_addr);

    let pid = std::process::id();
    let daemon_state = DaemonState {
        pid,
        bind: local_addr.to_string(),
        url: client_url.clone(),
        model: handle.engine().model_id().to_owned(),
        mode: mode.to_owned(),
        started_at_unix: now_unix_secs(),
        idle_timeout_secs: idle_timeout.map(|d| d.as_secs()),
        log_file: if args.daemon_child {
            Some(log_path().display().to_string())
        } else {
            None
        },
        shutdown_token: (*shutdown_token).clone(),
    };
    if let Err(err) = write_state(&daemon_state).await {
        warn!(error = %err, "failed to write daemon state file; continuing without discovery metadata");
    }

    let watchdog_handle = idle_timeout.map(|limit| {
        let engine_check = handle.engine();
        let engine_unload = handle.engine();
        spawn_idle_watchdog(
            activity,
            limit,
            move || engine_check.is_loaded(),
            move || {
                let eng = engine_unload.clone();
                async move {
                    if let Err(err) = eng.unload().await {
                        warn!(error = %err, "failed to unload idle Metal model");
                    }
                }
            },
        )
    });

    info!(
        url = %client_url,
        docs_url = %format!("{client_url}/docs"),
        pid,
        mode,
        "VoxCPM2 Native Metal Studio WebUI & API ready"
    );

    let serve_result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(Arc::clone(&shutdown_notify)))
        .await
        .context("HTTP server error");

    if let Some(wd) = watchdog_handle {
        wd.abort();
    }
    remove_state_if_pid(pid).await;
    handle.shutdown().await;
    serve_result
}

async fn shutdown_signal(notify: Arc<Notify>) {
    #[cfg(unix)]
    {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                let _ = sig.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {
            () = ctrl_c => info!("SIGINT received, shutting down"),
            () = terminate => info!("SIGTERM received, shutting down"),
            () = notify.notified() => info!("internal shutdown signal triggered"),
        }
    }
    #[cfg(not(unix))]
    {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        tokio::select! {
            () = ctrl_c => info!("shutdown signal received"),
            () = notify.notified() => info!("internal shutdown signal triggered"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_verify_shutdown_token_in_constant_time() {
        assert!(verify_shutdown_token("abc123", Some("abc123")));
        assert!(!verify_shutdown_token("abc123", Some("abc124")));
        assert!(!verify_shutdown_token("abc123", Some("abc")));
        assert!(!verify_shutdown_token("abc123", None));
    }

    #[tokio::test]
    async fn test_should_unload_idle_model_repeatedly_and_keep_server_alive() {
        use std::sync::atomic::AtomicBool;

        let tracker = Arc::new(ActivityTracker::new(Some(Duration::from_millis(220))));
        let loaded = Arc::new(AtomicBool::new(true));
        let unload_count = Arc::new(AtomicUsize::new(0));
        let unloaded_notify = Arc::new(Notify::new());

        let loaded_check = Arc::clone(&loaded);
        let loaded_set = Arc::clone(&loaded);
        let unload_count_inc = Arc::clone(&unload_count);
        let notify_tx = Arc::clone(&unloaded_notify);

        let wd = spawn_idle_watchdog(
            Arc::clone(&tracker),
            Duration::from_millis(220),
            move || loaded_check.load(Ordering::Acquire),
            move || {
                let loaded_flag = Arc::clone(&loaded_set);
                let counter = Arc::clone(&unload_count_inc);
                let notify = Arc::clone(&notify_tx);
                async move {
                    loaded_flag.store(false, Ordering::Release);
                    counter.fetch_add(1, Ordering::AcqRel);
                    notify.notify_waiters();
                }
            },
        );

        // 1. Hold an in-flight guard longer than the idle timeout; watchdog must NOT unload.
        let guard = tracker.begin_request();
        let early =
            tokio::time::timeout(Duration::from_millis(380), unloaded_notify.notified()).await;
        assert!(
            early.is_err(),
            "watchdog unloaded while request was in-flight"
        );
        assert!(loaded.load(Ordering::Acquire));
        assert_eq!(tracker.idle_duration(), Duration::ZERO);

        // 2. Drop the guard; watchdog should unload once idle timeout elapses.
        drop(guard);
        let first = tokio::time::timeout(Duration::from_secs(2), unloaded_notify.notified()).await;
        assert!(first.is_ok(), "watchdog did not unload after becoming idle");
        assert!(!loaded.load(Ordering::Acquire));
        assert_eq!(unload_count.load(Ordering::Acquire), 1);

        // 3. Simulate a new synthesis request auto-reloading the model; watchdog stays alive and
        //    unloads it again after the next idle window.
        {
            let _req = tracker.begin_request();
            loaded.store(true, Ordering::Release);
        }
        let second = tokio::time::timeout(Duration::from_secs(2), unloaded_notify.notified()).await;
        assert!(
            second.is_ok(),
            "watchdog did not unload again after on-demand reload"
        );
        assert!(!loaded.load(Ordering::Acquire));
        assert_eq!(unload_count.load(Ordering::Acquire), 2);

        wd.abort();
    }
}
