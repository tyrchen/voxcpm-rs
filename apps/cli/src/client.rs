//! HTTP client and shared wire DTOs for talking to a local or remote `voxcpm` server.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Response};
use serde::{Deserialize, Serialize};
use url::Url;
use voxcpm_rs_core::VoiceProfileMeta;

/// Service identifier returned by `GET /health` to verify the server is `voxcpm`.
pub const SERVICE_IDENTIFIER: &str = "voxcpm";

/// HTTP header carrying the per-instance shutdown token for `POST /internal/shutdown`.
pub const SHUTDOWN_TOKEN_HEADER: &str = "x-voxcpm-token";

/// Default timeout for fast local daemon health discovery probes.
pub const DISCOVERY_TIMEOUT: Duration = Duration::from_millis(250);

/// Default timeout for metadata / voice CRUD requests.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);

/// Default timeout for synthesis requests (slightly above server's 300s synthesis limit).
const SYNTHESIS_TIMEOUT: Duration = Duration::from_secs(360);

/// Response payload returned by `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    /// Service discriminator (`"voxcpm"`).
    #[serde(default)]
    pub service: String,
    /// Readiness status (`"ok"`).
    pub status: String,
    /// Server binary version.
    pub version: String,
    /// Loaded model repository ID or local path.
    pub model: String,
    /// Whether the model weights are currently resident in Metal unified memory (`false` after
    /// idle unload; automatically reloaded on the next synthesis request).
    #[serde(default = "default_true")]
    pub model_loaded: bool,
    /// Output audio sample rate in Hz (48000 for VoxCPM2).
    pub sample_rate: u32,
    /// Directory backing the server's saved voice library.
    pub voices_dir: String,
    /// OS process ID of the server.
    #[serde(default)]
    pub pid: u32,
    /// Server mode (`"daemon"` or `"foreground"`).
    #[serde(default)]
    pub mode: String,
    /// Seconds since server startup.
    #[serde(default)]
    pub uptime_secs: u64,
    /// Seconds since the last non-health request activity.
    #[serde(default)]
    pub idle_secs: u64,
    /// Configured idle model-unload timeout in seconds, if enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    /// Number of currently active in-flight synthesis/API requests.
    #[serde(default)]
    pub in_flight: usize,
    /// Total non-health requests handled since startup.
    #[serde(default)]
    pub total_requests: u64,
}

fn default_true() -> bool {
    true
}

/// Owned representation of a built-in Voice Design preset returned by `GET /v1/presets`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresetItem {
    /// Stable preset identifier (`--preset <id>`).
    pub id: String,
    /// English display label.
    pub label: String,
    /// Chinese display label.
    pub label_zh: String,
    /// Grouping category.
    pub category: String,
    /// Natural-language style instruction.
    pub instruct: String,
}

/// Request body for `POST /v1/tts` and `POST /v1/tts/stream`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TtsRequest {
    /// Text to synthesize.
    pub text: String,
    /// Optional natural-language Voice Design / style instruction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    /// Optional built-in Voice Design preset ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Optional saved voice profile name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Optional base64-encoded reference WAV for controllable cloning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_audio_wav_base64: Option<String>,
    /// Optional base64-encoded continuation WAV for Ultimate Cloning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_audio_wav_base64: Option<String>,
    /// Optional verbatim transcript matching `prompt_audio_wav_base64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// Whether to apply VAD silence trimming on reference/prompt audio.
    pub trim_silence_vad: bool,
    /// CFM Euler denoising steps per patch.
    pub steps: usize,
    /// Classifier-Free Guidance scale.
    pub cfg: f32,
    /// Whether to enable CFG-Zero*.
    pub use_cfg_zero_star: bool,
    /// Sampling noise temperature.
    pub temperature: f32,
    /// Speech speed multiplier.
    pub speed: f32,
    /// Whether to preserve pitch when changing speed.
    pub preserve_pitch: bool,
    /// Pitch fine-tuning in semitones.
    pub pitch_semitones: f32,
    /// Maximum audio patches per chunk.
    pub max_tokens: usize,
    /// Optional RNG seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Whether to enable punctuation-aware auto-chunking.
    pub auto_chunk: bool,
    /// Maximum weighted text units per chunk.
    pub chunk_max_units: usize,
    /// Audio patches accumulated per streaming chunk.
    pub stream_chunk_patches: usize,
    /// Whether to normalize Markdown, symbols, and CJK whitespace before synthesis.
    #[serde(default = "default_true")]
    pub normalize_text: bool,
    /// Whether to retry badcase non-streaming segments automatically.
    #[serde(default = "default_true")]
    pub retry_badcase: bool,
}

/// Request body for `POST /v1/voices`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveVoiceRequest {
    /// Voice profile name.
    pub name: String,
    /// Optional human-readable notes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional default style instruction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    /// Optional base64-encoded reference WAV bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_audio_wav_base64: Option<String>,
    /// Optional base64-encoded continuation prompt WAV bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_audio_wav_base64: Option<String>,
    /// Optional verbatim transcript for continuation prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// Whether to enable VAD silence trimming.
    pub trim_silence_vad: bool,
}

/// Server-reported synthesis telemetry parsed from `POST /v1/tts` response headers.
#[derive(Debug, Clone, Default)]
pub struct WavTelemetry {
    /// Real-time factor (`elapsed / audio_duration`).
    pub rtf: Option<f64>,
    /// Time to first audio in milliseconds.
    pub ttfa_ms: Option<u64>,
    /// Synthesized audio duration in seconds.
    pub duration_secs: Option<f64>,
    /// Server peak Metal GPU memory in megabytes.
    pub peak_memory_mb: Option<f64>,
    /// Number of generated audio patches.
    pub patches: Option<usize>,
    /// Whether the server's in-memory prompt cache hit.
    pub prompt_cache_hit: Option<bool>,
}

/// Complete WAV output and telemetry returned by `POST /v1/tts`.
#[derive(Debug)]
pub struct WavResponse {
    /// Raw 48 kHz 16-bit PCM WAV file bytes.
    pub wav_bytes: Vec<u8>,
    /// Telemetry parsed from response headers.
    pub telemetry: WavTelemetry,
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: String,
}

/// Async HTTP client targeting a running `voxcpm` server.
#[derive(Debug, Clone)]
pub struct VoxCpmClient {
    base_url: String,
    http: Client,
}

impl VoxCpmClient {
    /// Validate `base_url` (`http://` or `https://`) and construct a new client.
    pub fn new(base_url: &str) -> Result<Self> {
        let trimmed = base_url.trim();
        let parsed = Url::parse(trimmed).with_context(|| {
            format!("invalid server URL '{trimmed}' (expected http://host:port)")
        })?;
        if !matches!(parsed.scheme(), "http" | "https") {
            bail!(
                "unsupported server URL scheme '{}' (only http and https are allowed)",
                parsed.scheme()
            );
        }
        if parsed.host_str().is_none() {
            bail!("server URL '{trimmed}' is missing a host");
        }
        let normalized = trimmed.trim_end_matches('/').to_owned();
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .no_proxy()
            .build()
            .context("failed to initialize HTTP client")?;
        Ok(Self {
            base_url: normalized,
            http,
        })
    }

    /// Borrow the normalized server base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    /// Query `GET /health` with an explicit timeout and verify the server identifies as `voxcpm`.
    pub async fn health(&self, timeout: Duration) -> Result<HealthResponse> {
        let resp = self
            .http
            .get(self.endpoint("/health"))
            .timeout(timeout)
            .send()
            .await
            .with_context(|| format!("failed to reach voxcpm server at {}", self.base_url))?;
        let resp = ensure_success(resp).await?;
        let health: HealthResponse = resp
            .json()
            .await
            .context("failed to decode /health JSON response")?;
        if !health.service.is_empty() && health.service != SERVICE_IDENTIFIER {
            bail!(
                "endpoint {} is not a voxcpm server (service='{}')",
                self.base_url,
                health.service
            );
        }
        if health.status != "ok" {
            bail!(
                "voxcpm server at {} reported unhealthy status '{}'",
                self.base_url,
                health.status
            );
        }
        Ok(health)
    }

    /// List built-in Voice Design presets via `GET /v1/presets`.
    pub async fn presets(&self) -> Result<Vec<PresetItem>> {
        let resp = self
            .http
            .get(self.endpoint("/v1/presets"))
            .timeout(CONTROL_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("failed to query presets from {}", self.base_url))?;
        let resp = ensure_success(resp).await?;
        resp.json()
            .await
            .context("failed to decode /v1/presets JSON")
    }

    /// List saved voice profiles via `GET /v1/voices`.
    pub async fn list_voices(&self) -> Result<Vec<VoiceProfileMeta>> {
        let resp = self
            .http
            .get(self.endpoint("/v1/voices"))
            .timeout(CONTROL_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("failed to list voices from {}", self.base_url))?;
        let resp = ensure_success(resp).await?;
        resp.json()
            .await
            .context("failed to decode /v1/voices JSON")
    }

    /// Fetch metadata for one saved voice via `GET /v1/voices/{name}`.
    pub async fn get_voice(&self, name: &str) -> Result<VoiceProfileMeta> {
        let resp = self
            .http
            .get(self.endpoint(&format!("/v1/voices/{name}")))
            .timeout(CONTROL_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("failed to fetch voice '{name}' from {}", self.base_url))?;
        let resp = ensure_success(resp).await?;
        resp.json()
            .await
            .context("failed to decode voice metadata JSON")
    }

    /// Save or update a voice profile via `POST /v1/voices`.
    pub async fn save_voice(&self, payload: &SaveVoiceRequest) -> Result<VoiceProfileMeta> {
        let resp = self
            .http
            .post(self.endpoint("/v1/voices"))
            .timeout(Duration::from_secs(30))
            .json(payload)
            .send()
            .await
            .with_context(|| format!("failed to save voice on {}", self.base_url))?;
        let resp = ensure_success(resp).await?;
        resp.json()
            .await
            .context("failed to decode saved voice JSON")
    }

    /// Delete a saved voice profile via `DELETE /v1/voices/{name}`.
    pub async fn delete_voice(&self, name: &str) -> Result<()> {
        let resp = self
            .http
            .delete(self.endpoint(&format!("/v1/voices/{name}")))
            .timeout(CONTROL_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("failed to delete voice '{name}' on {}", self.base_url))?;
        let _ = ensure_success(resp).await?;
        Ok(())
    }

    /// Perform non-streaming synthesis via `POST /v1/tts`, returning WAV bytes and telemetry.
    pub async fn synthesize_wav(&self, payload: &TtsRequest) -> Result<WavResponse> {
        let resp = self
            .http
            .post(self.endpoint("/v1/tts"))
            .timeout(SYNTHESIS_TIMEOUT)
            .json(payload)
            .send()
            .await
            .with_context(|| format!("synthesis request to {} failed", self.base_url))?;
        let resp = ensure_success(resp).await?;
        let telemetry = parse_wav_telemetry(resp.headers());
        let wav_bytes = resp
            .bytes()
            .await
            .context("failed to read WAV body from server")?
            .to_vec();
        Ok(WavResponse {
            wav_bytes,
            telemetry,
        })
    }

    /// Open a streaming PCM synthesis response via `POST /v1/tts/stream`.
    pub async fn synthesize_stream(&self, payload: &TtsRequest) -> Result<Response> {
        let resp = self
            .http
            .post(self.endpoint("/v1/tts/stream"))
            .timeout(SYNTHESIS_TIMEOUT)
            .json(payload)
            .send()
            .await
            .with_context(|| format!("streaming synthesis request to {} failed", self.base_url))?;
        ensure_success(resp).await
    }

    /// Request graceful shutdown via `POST /internal/shutdown` authenticated with `token`.
    pub async fn shutdown(&self, token: &str) -> Result<()> {
        let resp = self
            .http
            .post(self.endpoint("/internal/shutdown"))
            .header(SHUTDOWN_TOKEN_HEADER, token)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .with_context(|| format!("shutdown request to {} failed", self.base_url))?;
        let _ = ensure_success(resp).await?;
        Ok(())
    }
}

async fn ensure_success(resp: Response) -> Result<Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(&body) {
        bail!("server returned {status}: {}", env.error);
    }
    let detail = body.trim();
    if detail.is_empty() {
        bail!("server returned HTTP {status}");
    }
    bail!("server returned HTTP {status}: {detail}");
}

fn parse_header<T: std::str::FromStr>(
    headers: &reqwest::header::HeaderMap,
    name: &str,
) -> Option<T> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<T>().ok())
}

fn parse_wav_telemetry(headers: &reqwest::header::HeaderMap) -> WavTelemetry {
    WavTelemetry {
        rtf: parse_header(headers, "x-voxcpm-rtf"),
        ttfa_ms: parse_header(headers, "x-voxcpm-ttfa-ms"),
        duration_secs: parse_header(headers, "x-voxcpm-duration-secs"),
        peak_memory_mb: parse_header(headers, "x-voxcpm-peak-memory-mb"),
        patches: parse_header(headers, "x-voxcpm-patches"),
        prompt_cache_hit: parse_header(headers, "x-voxcpm-prompt-cache-hit"),
    }
}

/// Stateful decoder for little-endian signed 16-bit mono PCM byte streams (`s16le`)
/// arriving in arbitrarily sized HTTP chunks.
///
/// Preserves a single trailing odd byte across chunk boundaries so sample framing
/// never shifts or corrupts audio.
#[derive(Debug, Default)]
pub struct Pcm16StreamDecoder {
    pending_byte: Option<u8>,
}

impl Pcm16StreamDecoder {
    /// Decode the next chunk of raw `s16le` bytes into normalized `[-1.0, 1.0]` `f32` samples.
    pub fn decode_chunk(&mut self, bytes: &[u8]) -> Vec<f32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut samples = Vec::with_capacity(bytes.len().div_ceil(2));
        let mut slice = bytes;

        if let Some(first) = self.pending_byte.take()
            && let Some((&second, rest)) = slice.split_first()
        {
            let raw = i16::from_le_bytes([first, second]);
            samples.push(f32::from(raw) / f32::from(i16::MAX));
            slice = rest;
        }

        let (pairs, remainder) = slice.as_chunks::<2>();
        for &[lo, hi] in pairs {
            let raw = i16::from_le_bytes([lo, hi]);
            samples.push(f32::from(raw) / f32::from(i16::MAX));
        }

        if let Some(&rem) = remainder.first() {
            self.pending_byte = Some(rem);
        }

        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reject_invalid_server_urls() {
        assert!(VoxCpmClient::new("not-a-url").is_err());
        assert!(VoxCpmClient::new("ftp://127.0.0.1:8080").is_err());
        assert!(VoxCpmClient::new("file:///etc/passwd").is_err());
    }

    #[test]
    fn test_should_normalize_trailing_slash_on_valid_url() {
        let client = VoxCpmClient::new("http://127.0.0.1:8080/").expect("valid URL");
        assert_eq!(client.base_url(), "http://127.0.0.1:8080");
    }

    #[test]
    fn test_should_decode_s16le_across_odd_byte_chunk_boundaries() {
        let expected_i16 = [0i16, 16_384, -16_384, i16::MAX, -i16::MAX];
        let raw_bytes: Vec<u8> = expected_i16.iter().flat_map(|s| s.to_le_bytes()).collect();

        let mut decoder = Pcm16StreamDecoder::default();
        let mut decoded = Vec::new();
        // Split at odd offsets: 1, 2, 3, 4 bytes.
        decoded.extend(decoder.decode_chunk(&raw_bytes[0..1]));
        decoded.extend(decoder.decode_chunk(&raw_bytes[1..3]));
        decoded.extend(decoder.decode_chunk(&raw_bytes[3..6]));
        decoded.extend(decoder.decode_chunk(&raw_bytes[6..]));

        assert_eq!(decoded.len(), expected_i16.len());
        for (got, want) in decoded.iter().zip(expected_i16.iter()) {
            let expected = f32::from(*want) / f32::from(i16::MAX);
            assert!((got - expected).abs() < 1e-6);
        }
    }

    #[tokio::test]
    async fn test_should_roundtrip_health_shutdown_and_streaming_pcm_over_http() {
        use axum::{
            Json, Router,
            body::Body,
            http::{HeaderMap, HeaderValue, StatusCode, header},
            response::IntoResponse,
            routing::{get, post},
        };
        use futures_util::StreamExt;
        use tokio::net::TcpListener;

        let token = "test-shutdown-secret-token";
        let expected_samples = [0i16, 8192, -8192, 16384, -16384, i16::MAX];
        let raw_pcm: Vec<u8> = expected_samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let raw_pcm_clone = raw_pcm.clone();

        let app = Router::new()
            .route(
                "/health",
                get(|| async {
                    Json(HealthResponse {
                        service: SERVICE_IDENTIFIER.to_owned(),
                        status: "ok".to_owned(),
                        version: "0.3.0".to_owned(),
                        model: "mlx-community/VoxCPM2-8bit".to_owned(),
                        model_loaded: true,
                        sample_rate: 48_000,
                        voices_dir: "/tmp/voices".to_owned(),
                        pid: 1234,
                        mode: "daemon".to_owned(),
                        uptime_secs: 10,
                        idle_secs: 2,
                        idle_timeout_secs: Some(1800),
                        in_flight: 0,
                        total_requests: 3,
                    })
                }),
            )
            .route(
                "/internal/shutdown",
                post(move |headers: HeaderMap| async move {
                    let provided = headers
                        .get(SHUTDOWN_TOKEN_HEADER)
                        .and_then(|v| v.to_str().ok());
                    if provided == Some(token) {
                        StatusCode::ACCEPTED.into_response()
                    } else {
                        (
                            StatusCode::UNAUTHORIZED,
                            Json(serde_json::json!({ "error": "unauthorized" })),
                        )
                            .into_response()
                    }
                }),
            )
            .route(
                "/v1/tts",
                post(|| async {
                    let mut headers = HeaderMap::new();
                    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
                    headers.insert("x-voxcpm-rtf", HeaderValue::from_static("0.3500"));
                    headers.insert("x-voxcpm-ttfa-ms", HeaderValue::from_static("210"));
                    headers.insert("x-voxcpm-duration-secs", HeaderValue::from_static("2.500"));
                    headers.insert(
                        "x-voxcpm-peak-memory-mb",
                        HeaderValue::from_static("3850.0"),
                    );
                    headers.insert("x-voxcpm-patches", HeaderValue::from_static("16"));
                    headers.insert(
                        "x-voxcpm-prompt-cache-hit",
                        HeaderValue::from_static("true"),
                    );
                    (StatusCode::OK, headers, b"RIFFfakewav".to_vec())
                }),
            )
            .route(
                "/v1/tts/stream",
                post(move || {
                    let bytes = raw_pcm_clone.clone();
                    async move {
                        let mut headers = HeaderMap::new();
                        headers.insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static(
                                "audio/pcm; rate=48000; channels=1; format=s16le",
                            ),
                        );
                        (StatusCode::OK, headers, Body::from(bytes))
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = VoxCpmClient::new(&format!("http://{addr}")).expect("client");

        // 1. Health check
        let health = client
            .health(Duration::from_secs(2))
            .await
            .expect("health ok");
        assert_eq!(health.service, SERVICE_IDENTIFIER);
        assert_eq!(health.sample_rate, 48_000);
        assert_eq!(health.idle_timeout_secs, Some(1800));

        // 2. Shutdown auth rejection & acceptance
        assert!(client.shutdown("wrong-token").await.is_err());
        client.shutdown(token).await.expect("valid shutdown token");

        // 3. Batch WAV + telemetry header parsing
        let req = TtsRequest {
            text: "hello".into(),
            instruct: None,
            preset: None,
            voice: None,
            ref_audio_wav_base64: None,
            prompt_audio_wav_base64: None,
            prompt_text: None,
            trim_silence_vad: true,
            steps: 10,
            cfg: 2.0,
            use_cfg_zero_star: true,
            temperature: 1.0,
            speed: 1.0,
            preserve_pitch: true,
            pitch_semitones: 0.0,
            max_tokens: 2000,
            seed: None,
            auto_chunk: true,
            chunk_max_units: 180,
            stream_chunk_patches: 2,
            normalize_text: true,
            retry_badcase: true,
        };
        let wav = client.synthesize_wav(&req).await.expect("wav ok");
        assert_eq!(wav.wav_bytes, b"RIFFfakewav");
        assert_eq!(wav.telemetry.ttfa_ms, Some(210));
        assert_eq!(wav.telemetry.patches, Some(16));
        assert_eq!(wav.telemetry.prompt_cache_hit, Some(true));

        // 4. Streaming PCM round-trip
        let resp = client.synthesize_stream(&req).await.expect("stream ok");
        let mut stream = resp.bytes_stream();
        let mut decoder = Pcm16StreamDecoder::default();
        let mut decoded = Vec::new();
        while let Some(chunk) = stream.next().await {
            decoded.extend(decoder.decode_chunk(&chunk.expect("chunk")));
        }
        assert_eq!(decoded.len(), expected_samples.len());
        for (got, want) in decoded.iter().zip(expected_samples.iter()) {
            let expected = f32::from(*want) / f32::from(i16::MAX);
            assert!((got - expected).abs() < 1e-6);
        }

        server_task.abort();
    }
}
