//! Complete VoxCPM2 MLX inference model: loading, batch synthesis, and low-latency streaming.

use std::{
    borrow::Cow,
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use mlx_rs::{
    Array, Dtype, memory, nn,
    ops::{self, indexing::TryIndexOp},
    random, transforms,
};
use serde::Deserialize;
use tracing::{debug, info, warn};
use typed_builder::TypedBuilder;

use crate::{
    audio::{
        MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, StreamingTimePitch,
        apply_edge_fade, clean_reference_audio, read_wav_mono, read_wav_mono_bytes, resample_mono,
        trim_silence_vad,
    },
    config::VoxCpmConfig,
    error::{Result, VoxCpmError},
    hub::{ResolvedModelFiles, resolve_model_files},
    model::{
        audio_vae::AudioVae,
        dit::{CfmSampleOptions, UnifiedCfm, VoxCpmLocDiTV2},
        encoder::VoxCpmLocEnc,
        fsq::ScalarQuantizationLayer,
        linear::{LoraAdapter, MaybeQuantizedLinear},
        minicpm::MiniCpmModel,
    },
    presets::find_preset,
    text::{chunk_text, normalize_text},
    tokenizer::VoxCpmTokenizer,
    voices::{VoiceName, VoiceStore},
};

const AUDIO_START_TOKEN: i32 = 101;
const REF_AUDIO_START_TOKEN: i32 = 103;
const REF_AUDIO_END_TOKEN: i32 = 104;

/// Maximum text byte length accepted per synthesis request (DoS guard).
pub const MAX_TEXT_BYTES: usize = 32_768;

/// Maximum instruct/style description byte length.
pub const MAX_INSTRUCT_BYTES: usize = 1_024;

/// Audio conditioning prompt for reference cloning and/or continuation ("Ultimate Cloning").
#[derive(Debug, Clone, Default)]
pub struct VoicePrompt {
    /// Reference voice audio (mono `f32` samples + sample rate) for controllable timbre cloning.
    pub ref_audio: Option<(Vec<f32>, u32)>,
    /// Continuation prompt audio (mono `f32` samples + sample rate).
    pub prompt_audio: Option<(Vec<f32>, u32)>,
    /// Verbatim transcript of `prompt_audio` (required when `prompt_audio` is set).
    pub prompt_text: Option<String>,
    /// Whether to apply energy-based VAD silence trimming on reference/prompt audio (default
    /// `true`).
    pub trim_silence_vad: bool,
}

impl VoicePrompt {
    /// Load a reference cloning prompt from a WAV file with VAD silence trimming enabled.
    pub fn from_ref_wav(path: impl AsRef<Path>, trim_silence_vad: bool) -> Result<Self> {
        let wav = read_wav_mono(path)?;
        Ok(Self {
            ref_audio: Some(wav),
            prompt_audio: None,
            prompt_text: None,
            trim_silence_vad,
        })
    }

    /// Load an Ultimate Cloning continuation prompt (WAV + transcript).
    pub fn from_continuation_wav(
        path: impl AsRef<Path>,
        prompt_text: impl Into<String>,
        trim_silence_vad: bool,
    ) -> Result<Self> {
        let wav = read_wav_mono(path)?;
        Ok(Self {
            ref_audio: None,
            prompt_audio: Some(wav),
            prompt_text: Some(prompt_text.into()),
            trim_silence_vad,
        })
    }

    /// Construct a [`VoicePrompt`] from optional in-memory reference and/or continuation WAV bytes.
    pub fn from_wav_bytes(
        ref_wav: Option<&[u8]>,
        prompt_wav: Option<&[u8]>,
        prompt_text: Option<String>,
        trim_silence_vad: bool,
    ) -> Result<Option<Self>> {
        if ref_wav.is_none() && prompt_wav.is_none() {
            return Ok(None);
        }
        let ref_audio = match ref_wav {
            Some(bytes) => Some(read_wav_mono_bytes(bytes)?),
            None => None,
        };
        let prompt_audio = match prompt_wav {
            Some(bytes) => Some(read_wav_mono_bytes(bytes)?),
            None => None,
        };
        Ok(Some(Self {
            ref_audio,
            prompt_audio,
            prompt_text,
            trim_silence_vad,
        }))
    }
}

/// Parameters for a VoxCPM2 synthesis request.
#[derive(Debug, Clone, TypedBuilder)]
pub struct SynthesisRequest {
    /// Input text to synthesize (30+ languages, natural code-switching).
    #[builder(setter(into))]
    pub text: String,

    /// Optional natural-language voice design / style control prompt (prepended as
    /// `(instruct)text`).
    #[builder(default, setter(strip_option, into))]
    pub instruct: Option<String>,

    /// Optional voice cloning / continuation audio prompt.
    #[builder(default, setter(strip_option))]
    pub voice_prompt: Option<VoicePrompt>,

    /// Number of CFM Euler ODE denoising steps per patch (default 10; 1–4 for distilled models).
    #[builder(default = 10)]
    pub inference_timesteps: usize,

    /// Classifier-Free Guidance scale (default 2.0; 1.0 for CFG-distilled models).
    #[builder(default = 2.0)]
    pub cfg_value: f32,

    /// Enable CFG-Zero* projection scaling and zero-init step (default `true`).
    #[builder(default = true)]
    pub use_cfg_zero_star: bool,

    /// Initial Gaussian noise temperature for CFM sampling (default 1.0).
    #[builder(default = 1.0)]
    pub temperature: f32,

    /// Speech playback speed multiplier in `0.5..=2.0` (default `1.0`, e.g. `1.2`).
    #[builder(default = 1.0)]
    pub speed: f32,

    /// Preserve original vocal pitch when `speed != 1.0` (iMovie-style Preserve Pitch, default
    /// `true`). Set to `false` for classic varispeed where pitch rises/falls with speed.
    #[builder(default = true)]
    pub preserve_pitch: bool,

    /// Pitch fine-tuning in semitones (`-6.0..=+6.0`, default `0.0`). Negative values (e.g.
    /// `-1.0` to `-1.5`) add warmth/depth; positive values brighten the voice.
    #[builder(default = 0.0)]
    pub pitch_semitones: f32,

    /// Maximum autoregressive audio patches to generate per text chunk (default 2000 ≈ 320 s).
    #[builder(default = 2000)]
    pub max_tokens: usize,

    /// Minimum generated patches before stop head can terminate (default 2).
    #[builder(default = 2)]
    pub min_tokens: usize,

    /// Causal prefix length in patches used for continuation / streaming AudioVAE context (default
    /// 4).
    #[builder(default = 4)]
    pub streaming_prefix_len: usize,

    /// Number of new patches accumulated per emitted streaming audio chunk (default 2 = 320 ms).
    #[builder(default = 2)]
    pub stream_chunk_patches: usize,

    /// Automatically split long text at Chinese/English punctuation boundaries (default `true`).
    #[builder(default = true)]
    pub auto_chunk: bool,

    /// Weighted length threshold per chunk when `auto_chunk` is enabled (default 180 ≈ 90 CJK
    /// chars).
    #[builder(default = 180)]
    pub chunk_max_units: usize,

    /// Normalize Markdown, symbols, and stray CJK whitespace before synthesis (default `true`).
    #[builder(default = true)]
    pub normalize_text: bool,

    /// Automatically retry non-streaming segments when generated audio-to-text ratio exceeds
    /// `retry_badcase_ratio_threshold` (guards against stop-head stalls / babbling, default
    /// `true`).
    #[builder(default = true)]
    pub retry_badcase: bool,

    /// Maximum retry attempts per segment when `retry_badcase` is enabled (default `3`).
    #[builder(default = 3)]
    pub retry_badcase_max_times: usize,

    /// Maximum audio patches per text token before classifying a segment as a badcase (default
    /// `6.0`, matching OpenBMB VoxCPM2).
    #[builder(default = 6.0)]
    pub retry_badcase_ratio_threshold: f32,

    /// Optional deterministic RNG seed for reproducible output.
    #[builder(default, setter(strip_option))]
    pub seed: Option<u64>,
}

impl SynthesisRequest {
    /// Apply a built-in Voice Design preset by ID (sets `instruct` unless already overridden).
    pub fn with_preset(mut self, preset_id: &str) -> Result<Self> {
        let preset = find_preset(preset_id).ok_or_else(|| {
            VoxCpmError::InvalidInput(format!("unknown voice preset '{preset_id}'"))
        })?;
        if self.instruct.is_none() {
            self.instruct = Some(preset.instruct.to_string());
        }
        Ok(self)
    }

    /// Apply a saved voice profile from `store` (fills `voice_prompt` and default `instruct`
    /// while preserving any explicitly provided overrides).
    pub fn with_saved_voice(mut self, store: &VoiceStore, name: &VoiceName) -> Result<Self> {
        let (vp, default_instruct) = store.load_for_synthesis(name)?;
        if self.voice_prompt.is_none() {
            self.voice_prompt = vp;
        }
        if self.instruct.is_none() {
            self.instruct = default_instruct;
        }
        Ok(self)
    }

    /// Validate external request fields before touching the inference engine.
    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(VoxCpmError::InvalidInput("text must not be empty".into()));
        }
        if self.text.len() > MAX_TEXT_BYTES {
            return Err(VoxCpmError::InvalidInput(format!(
                "text exceeds maximum length of {MAX_TEXT_BYTES} bytes"
            )));
        }
        if let Some(inst) = &self.instruct
            && inst.len() > MAX_INSTRUCT_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "instruct exceeds maximum length of {MAX_INSTRUCT_BYTES} bytes"
            )));
        }
        if !(1..=100).contains(&self.inference_timesteps) {
            return Err(VoxCpmError::InvalidInput(
                "inference_timesteps must be in 1..=100".into(),
            ));
        }
        if !(0.0..=10.0).contains(&self.cfg_value) || !self.cfg_value.is_finite() {
            return Err(VoxCpmError::InvalidInput(
                "cfg_value must be finite and in 0.0..=10.0".into(),
            ));
        }
        if !(0.0..=5.0).contains(&self.temperature) || !self.temperature.is_finite() {
            return Err(VoxCpmError::InvalidInput(
                "temperature must be finite and in 0.0..=5.0".into(),
            ));
        }
        if !(MIN_SPEED..=MAX_SPEED).contains(&self.speed) || !self.speed.is_finite() {
            return Err(VoxCpmError::InvalidInput(format!(
                "speed must be finite and in {MIN_SPEED}..={MAX_SPEED}"
            )));
        }
        if !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&self.pitch_semitones)
            || !self.pitch_semitones.is_finite()
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "pitch_semitones must be finite and in \
                 {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES}"
            )));
        }
        if !(1..=8192).contains(&self.max_tokens) {
            return Err(VoxCpmError::InvalidInput(
                "max_tokens must be in 1..=8192".into(),
            ));
        }
        if let Some(vp) = &self.voice_prompt
            && vp.prompt_audio.is_some()
            && vp
                .prompt_text
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            return Err(VoxCpmError::InvalidInput(
                "prompt_text is required when prompt_audio is provided".into(),
            ));
        }
        Ok(())
    }
}

/// One emitted chunk of 48 kHz mono `f32` PCM audio.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// Zero-based sequential chunk index across the request.
    pub chunk_index: usize,
    /// Mono PCM samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Output sample rate in Hz (48 000 for VoxCPM2).
    pub sample_rate: u32,
    /// `true` when this is the final chunk of the synthesis request.
    pub is_final: bool,
}

/// Telemetry summary produced at the end of a synthesis request.
#[derive(Debug, Clone)]
pub struct GenerationStats {
    /// Total generated text token count across all chunks.
    pub text_tokens: usize,
    /// Total generated acoustic patches (at 6.25 Hz).
    pub audio_patches: usize,
    /// Total output PCM samples.
    pub total_samples: usize,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Generated audio duration in seconds.
    pub audio_duration_secs: f64,
    /// Time to first audio chunk (TTFA).
    pub ttfa: Duration,
    /// Total wall-clock generation time.
    pub elapsed: Duration,
    /// Standard Real-Time Factor (`elapsed / audio_duration_secs`; `< 1.0` is faster than real
    /// time).
    pub rtf: f64,
    /// Peak MLX unified memory footprint in bytes.
    pub peak_memory_bytes: usize,
    /// Whether the encoded reference/prompt audio latents were served from the in-memory cache.
    pub prompt_cache_hit: bool,
}

/// Full VoxCPM2 Apple Silicon MLX model.
///
/// **Threading contract**: MLX Metal GPU streams are thread-affine. Always own and call
/// `VoxCpm2Model` on a single dedicated OS thread (see [`crate::worker::InferenceEngine`]).
#[derive(Debug)]
pub struct VoxCpm2Model {
    config: VoxCpmConfig,
    tokenizer: VoxCpmTokenizer,
    base_lm: MiniCpmModel,
    residual_lm: MiniCpmModel,
    feat_encoder: VoxCpmLocEnc,
    feat_decoder: UnifiedCfm,
    fsq_layer: ScalarQuantizationLayer,
    enc_to_lm_proj: MaybeQuantizedLinear,
    lm_to_dit_proj: MaybeQuantizedLinear,
    res_to_dit_proj: MaybeQuantizedLinear,
    fusion_concat_proj: MaybeQuantizedLinear,
    stop_proj: MaybeQuantizedLinear,
    stop_head: MaybeQuantizedLinear,
    audio_vae: AudioVae,
    prompt_cache: RefCell<PromptCache>,
}

impl VoxCpm2Model {
    /// Load a VoxCPM2 MLX model from either a local directory path or a HuggingFace repo ID
    /// (e.g. `"mlx-community/VoxCPM2-8bit"`, `"mlx-community/VoxCPM2-4bit"`,
    /// `"mlx-community/VoxCPM2-bf16"`).
    pub fn from_pretrained(model_spec: &str) -> Result<Self> {
        let resolved = resolve_model_files(model_spec)?;
        Self::from_resolved_files(&resolved)
    }

    /// Load a VoxCPM2 MLX model from pre-resolved local file paths.
    pub fn from_resolved_files(files: &ResolvedModelFiles) -> Result<Self> {
        let t0 = Instant::now();
        let config = VoxCpmConfig::from_file(&files.config_path)?;
        let tokenizer = VoxCpmTokenizer::from_file(&files.tokenizer_path)?;

        let mut weights: HashMap<String, Array> = HashMap::new();
        for shard_path in &files.weight_files {
            debug!(path = %shard_path.display(), "loading safetensors shard");
            let shard = Array::load_safetensors(shard_path)?;
            weights.extend(shard);
        }
        let total_tensors = weights.len();

        let quant = config.quantization.as_ref();
        let lm_hidden = config.lm_config.hidden_size;
        let enc_hidden = config.encoder_config.hidden_dim;
        let dit_hidden = config.dit_config.hidden_dim;

        let base_lm = MiniCpmModel::load(&mut weights, "base_lm", &config.lm_config, quant)?;

        let res_cfg = config.residual_lm_config();
        let residual_lm = MiniCpmModel::load(&mut weights, "residual_lm", &res_cfg, quant)?;

        let enc_cfg = config.loc_enc_lm_config();
        let feat_encoder =
            VoxCpmLocEnc::load(&mut weights, "feat_encoder", &enc_cfg, config.feat_dim)?;

        let dit_cfg = config.loc_dit_lm_config();
        let estimator = VoxCpmLocDiTV2::load(
            &mut weights,
            "feat_decoder.estimator",
            &dit_cfg,
            config.feat_dim,
        )?;
        let feat_decoder = UnifiedCfm::new(
            config.feat_dim,
            config.dit_config.cfm_config.clone(),
            estimator,
            config.dit_config.mean_mode,
        );

        let fsq_layer = ScalarQuantizationLayer::load(
            &mut weights,
            "fsq_layer",
            lm_hidden,
            lm_hidden,
            config.scalar_quantization_latent_dim,
            config.scalar_quantization_scale,
        )?;

        let enc_to_lm_proj = MaybeQuantizedLinear::load(
            &mut weights,
            "enc_to_lm_proj",
            enc_hidden,
            lm_hidden,
            true,
            None,
            None,
        )?;
        let lm_to_dit_proj = MaybeQuantizedLinear::load(
            &mut weights,
            "lm_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
        )?;
        let res_to_dit_proj = MaybeQuantizedLinear::load(
            &mut weights,
            "res_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
        )?;
        let fusion_concat_proj = MaybeQuantizedLinear::load(
            &mut weights,
            "fusion_concat_proj",
            lm_hidden * 2,
            lm_hidden,
            true,
            None,
            None,
        )?;
        let stop_proj = MaybeQuantizedLinear::load(
            &mut weights,
            "stop_proj",
            lm_hidden,
            lm_hidden,
            true,
            None,
            None,
        )?;
        let stop_head =
            MaybeQuantizedLinear::load(&mut weights, "stop_head", lm_hidden, 2, false, None, None)?;

        let audio_vae = AudioVae::load(&mut weights, "audio_vae", &config.audio_vae_config)?;

        if !weights.is_empty() {
            debug!(
                unused_count = weights.len(),
                "some safetensors keys were unused during loading"
            );
        }

        info!(
            tensors = total_tensors,
            load_ms = t0.elapsed().as_millis(),
            quant_bits = quant.map(|q| q.bits),
            out_sr = config.audio_vae_config.out_sample_rate,
            "loaded VoxCPM2 MLX model"
        );

        Ok(Self {
            config,
            tokenizer,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            fsq_layer,
            enc_to_lm_proj,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_proj,
            stop_head,
            audio_vae,
            prompt_cache: RefCell::new(PromptCache::new(MAX_PROMPT_CACHE_ENTRIES)),
        })
    }

    /// Model configuration reference.
    #[must_use]
    pub fn config(&self) -> &VoxCpmConfig {
        &self.config
    }

    /// Output sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.audio_vae.out_sample_rate
    }

    /// Load and attach OpenBMB VoxCPM2 LoRA adapter weights from a checkpoint directory
    /// (containing `lora_weights.safetensors` and optional `lora_config.json`) or a direct
    /// `.safetensors` file.
    ///
    /// Supports LoRA adapters targeting `base_lm`, `residual_lm`, `feat_decoder` (`LocDiT`),
    /// and projection layers (`enc_to_lm_proj`, `lm_to_dit_proj`, `res_to_dit_proj`,
    /// `fusion_concat_proj`). Returns the number of linear layers updated.
    #[allow(clippy::disallowed_methods)]
    pub fn load_lora(&mut self, lora_path: impl AsRef<Path>) -> Result<usize> {
        let (weights_path, config_path) = resolve_lora_paths(lora_path.as_ref())?;
        let alpha_override = load_lora_alpha(config_path.as_deref())?;

        let tensors = Array::load_safetensors(&weights_path)?;
        let mut adapters = build_lora_adapters(tensors, alpha_override)?;
        let total_pairs = adapters.len();

        self.unload_lora();

        let mut applied = 0usize;
        applied += self.base_lm.apply_lora("base_lm", &mut adapters);
        applied += self.residual_lm.apply_lora("residual_lm", &mut adapters);
        applied += self.feat_decoder.apply_lora("feat_decoder", &mut adapters);

        for (name, proj) in [
            ("enc_to_lm_proj", &mut self.enc_to_lm_proj),
            ("lm_to_dit_proj", &mut self.lm_to_dit_proj),
            ("res_to_dit_proj", &mut self.res_to_dit_proj),
            ("fusion_concat_proj", &mut self.fusion_concat_proj),
        ] {
            if let Some(adapter) = adapters.remove(name) {
                proj.set_lora(Some(adapter));
                applied += 1;
            }
        }

        if applied == 0 {
            return Err(VoxCpmError::Weight {
                key: weights_path.display().to_string(),
                message: format!(
                    "no matching VoxCPM2 LoRA target layers found in checkpoint ({total_pairs} \
                     LoRA pairs parsed)"
                ),
            });
        }
        if !adapters.is_empty() {
            warn!(
                skipped = adapters.len(),
                "some LoRA adapter keys did not match VoxCPM2 target modules"
            );
        }

        info!(
            path = %weights_path.display(),
            applied_layers = applied,
            skipped_layers = adapters.len(),
            "loaded VoxCPM2 LoRA adapter"
        );
        Ok(applied)
    }

    /// Detach all active LoRA adapters, restoring the base VoxCPM2 weights cleanly.
    pub fn unload_lora(&mut self) {
        self.base_lm.clear_lora();
        self.residual_lm.clear_lora();
        self.feat_decoder.clear_lora();
        self.enc_to_lm_proj.set_lora(None);
        self.lm_to_dit_proj.set_lora(None);
        self.res_to_dit_proj.set_lora(None);
        self.fusion_concat_proj.set_lora(None);
    }

    /// Synthesize a complete utterance into a contiguous 48 kHz mono `f32` PCM vector.
    pub fn synthesize(&self, req: &SynthesisRequest) -> Result<(Vec<f32>, GenerationStats)> {
        req.validate()?;
        let mut all_samples = Vec::new();
        let stats = self.synthesize_internal(req, false, |chunk| {
            all_samples.extend_from_slice(&chunk.samples);
            true
        })?;
        Ok((all_samples, stats))
    }

    /// Synthesize speech and stream 48 kHz PCM chunks to `on_chunk` as patches are generated.
    ///
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    pub fn synthesize_streaming<F>(
        &self,
        req: &SynthesisRequest,
        on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        req.validate()?;
        self.synthesize_internal(req, true, on_chunk)
    }

    fn synthesize_internal<F>(
        &self,
        req: &SynthesisRequest,
        stream_vae: bool,
        mut on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        let _ = memory::reset_peak_memory();
        let start = Instant::now();
        if let Some(seed) = req.seed {
            random::seed(seed)?;
        }

        // When `instruct` is requested alongside a continuation voice prompt, automatically switch
        // to VoxCPM2's Reference-Only Controllable Cloning mode so speaker timbre is preserved
        // while style control (`(instruct)text`) works cleanly without colliding with continuation.
        let effective_prompt =
            resolve_effective_voice_prompt(req.voice_prompt.as_ref(), req.instruct.as_deref());

        // Pre-encode voice prompt latents once (or reuse from the bounded LRU cache across
        // requests).
        let (encoded_prompt, prompt_cache_hit) = match effective_prompt.as_deref() {
            Some(vp) => {
                let (encoded, hit) = self.encode_voice_prompt(vp)?;
                (Some(encoded), hit)
            }
            None => (None, false),
        };

        let prepared_text = if req.normalize_text {
            let norm = normalize_text(&req.text);
            if norm.trim().is_empty() {
                req.text.trim().to_string()
            } else {
                norm
            }
        } else {
            req.text.trim().to_string()
        };

        let text_chunks = if req.auto_chunk {
            chunk_text(&prepared_text, req.chunk_max_units)
        } else {
            vec![prepared_text]
        };

        let has_continuation = encoded_prompt
            .as_ref()
            .is_some_and(|p| p.prompt_feat.is_some() && p.prompt_text.is_some());

        let mut total_text_tokens = 0usize;
        let mut total_patches = 0usize;
        let mut total_samples = 0usize;
        let mut emitted_chunks = 0usize;
        let mut first_audio_at: Option<Duration> = None;
        let mut cancelled = false;

        let num_text_chunks = text_chunks.len();
        let edge_fade_samples = ((self.sample_rate() as usize) * 8) / 1000; // 8 ms cosine ramp

        for (seg_idx, seg_text) in text_chunks.iter().enumerate() {
            if cancelled {
                break;
            }
            let is_last_segment = seg_idx + 1 == num_text_chunks;
            let formatted_text = if has_continuation {
                seg_text.clone()
            } else {
                match &req.instruct {
                    Some(inst) if !inst.trim().is_empty() => {
                        format!("({}){seg_text}", inst.trim())
                    }
                    _ => seg_text.clone(),
                }
            };

            let tp = StreamingTimePitch::new(
                self.sample_rate(),
                req.speed,
                req.preserve_pitch,
                req.pitch_semitones,
            )?;
            let mut time_pitch = if tp.is_passthrough() { None } else { Some(tp) };
            let mut seg_first_chunk = true;
            let mut dsp_err: Option<VoxCpmError> = None;

            let seg_stats = self.generate_segment_with_retries(
                &formatted_text,
                encoded_prompt.as_ref(),
                req,
                stream_vae,
                seg_idx,
                |raw_samples, seg_done| {
                    let mut samples = match &mut time_pitch {
                        Some(tp) => {
                            let mut processed = match tp.push(&raw_samples) {
                                Ok(v) => v,
                                Err(e) => {
                                    dsp_err = Some(e);
                                    return false;
                                }
                            };
                            if seg_done {
                                match tp.finish() {
                                    Ok(tail) => processed.extend(tail),
                                    Err(e) => {
                                        dsp_err = Some(e);
                                        return false;
                                    }
                                }
                            }
                            processed
                        }
                        None => raw_samples,
                    };

                    if !samples.is_empty() {
                        let fi = if seg_first_chunk {
                            edge_fade_samples
                        } else {
                            0
                        };
                        let fo = if seg_done { edge_fade_samples } else { 0 };
                        if fi > 0 || fo > 0 {
                            apply_edge_fade(&mut samples, fi, fo);
                        }
                        seg_first_chunk = false;
                    }

                    if samples.is_empty() && !(is_last_segment && seg_done) {
                        return true;
                    }
                    if first_audio_at.is_none() && !samples.is_empty() {
                        first_audio_at = Some(start.elapsed());
                    }
                    total_samples += samples.len();
                    let chunk = AudioChunk {
                        chunk_index: emitted_chunks,
                        samples,
                        sample_rate: self.sample_rate(),
                        is_final: is_last_segment && seg_done,
                    };
                    emitted_chunks += 1;
                    let keep_going = on_chunk(chunk);
                    if !keep_going {
                        cancelled = true;
                    }
                    keep_going
                },
            )?;

            if let Some(err) = dsp_err {
                return Err(err);
            }
            total_text_tokens += seg_stats.0;
            total_patches += seg_stats.1;

            // Insert a subtle 80 ms natural pause between multi-sentence chunks.
            if !is_last_segment && !cancelled {
                let pause_len = (self.sample_rate() as usize * 80) / 1000;
                total_samples += pause_len;
                let chunk = AudioChunk {
                    chunk_index: emitted_chunks,
                    samples: vec![0.0; pause_len],
                    sample_rate: self.sample_rate(),
                    is_final: false,
                };
                emitted_chunks += 1;
                if !on_chunk(chunk) {
                    cancelled = true;
                }
            }
        }

        let elapsed = start.elapsed();
        let audio_duration_secs = (total_samples as f64) / f64::from(self.sample_rate());
        let rtf = if audio_duration_secs > 0.0 {
            elapsed.as_secs_f64() / audio_duration_secs
        } else {
            0.0
        };
        let peak_memory_bytes = memory::peak_memory().unwrap_or(0);

        Ok(GenerationStats {
            text_tokens: total_text_tokens,
            audio_patches: total_patches,
            total_samples,
            sample_rate: self.sample_rate(),
            audio_duration_secs,
            ttfa: first_audio_at.unwrap_or(elapsed),
            elapsed,
            rtf,
            peak_memory_bytes,
            prompt_cache_hit,
        })
    }

    fn encode_voice_prompt(&self, vp: &VoicePrompt) -> Result<(EncodedVoicePrompt, bool)> {
        let key = PromptCacheKey::from_prompt(vp);
        if let Some(cached) = self.prompt_cache.borrow_mut().get(&key) {
            debug!("reused cached AudioVAE voice prompt latents");
            return Ok((
                EncodedVoicePrompt {
                    ref_feat: cached.ref_feat,
                    prompt_feat: cached.prompt_feat,
                    prompt_text: vp.prompt_text.clone(),
                },
                true,
            ));
        }

        let ref_feat = match &vp.ref_audio {
            Some((samples, sr)) => Some(self.encode_audio_patches(
                samples,
                *sr,
                PadSide::Right,
                vp.trim_silence_vad,
            )?),
            None => None,
        };
        let prompt_feat = match &vp.prompt_audio {
            Some((samples, sr)) => {
                Some(self.encode_audio_patches(samples, *sr, PadSide::Left, vp.trim_silence_vad)?)
            }
            None => None,
        };

        self.prompt_cache.borrow_mut().insert(
            key,
            CachedAudioLatents {
                ref_feat: ref_feat.clone(),
                prompt_feat: prompt_feat.clone(),
            },
        );

        Ok((
            EncodedVoicePrompt {
                ref_feat,
                prompt_feat,
                prompt_text: vp.prompt_text.clone(),
            },
            false,
        ))
    }

    /// Resample audio to 16 kHz, optionally trim silence with VAD, pad to patch boundary,
    /// and encode via `AudioVAE` into `(num_patches, patch_size, latent_dim)`.
    fn encode_audio_patches(
        &self,
        samples: &[f32],
        sample_rate: u32,
        pad_side: PadSide,
        trim_vad: bool,
    ) -> Result<Array> {
        let encode_sr = self.audio_vae.encode_sample_rate;
        let mut mono = if sample_rate != encode_sr {
            resample_mono(samples, sample_rate, encode_sr)?
        } else {
            samples.to_vec()
        };

        // Strip DC offset & sub-75 Hz room rumble/AC hum before resampling/encoding.
        mono = clean_reference_audio(&mono, encode_sr);

        if trim_vad {
            mono = trim_silence_vad(&mono, encode_sr, 200.0, 40.0);
        }
        if mono.is_empty() {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio is empty after preprocessing".into(),
            ));
        }

        let patch_len = self.config.patch_size * self.audio_vae.encode_chunk_size;
        let rem = mono.len() % patch_len;
        if rem != 0 {
            let pad = patch_len - rem;
            match pad_side {
                PadSide::Left => {
                    let mut padded = vec![0.0_f32; pad];
                    padded.extend_from_slice(&mono);
                    mono = padded;
                }
                PadSide::Right => {
                    mono.resize(mono.len() + pad, 0.0);
                }
            }
        }

        let n = mono.len() as i32;
        let audio_nlc = Array::from_slice(&mono, &[1, n, 1]);
        let feat = self.audio_vae.encode(&audio_nlc)?; // (1, T', D)
        let feat = feat.squeeze_axes(&[0])?; // (T', D)
        let t_prime = usize::try_from(feat.shape()[0])
            .map_err(|_| VoxCpmError::Audio("negative latent frame count".into()))?;
        let num_patches = t_prime / self.config.patch_size;
        if num_patches == 0 {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio too short to form one acoustic patch".into(),
            ));
        }
        let used_frames = (num_patches * self.config.patch_size) as i32;
        let feat = feat.try_index((..used_frames, ..))?;
        let patched = feat.reshape(&[
            num_patches as i32,
            self.config.patch_size as i32,
            self.config.feat_dim as i32,
        ])?;
        patched.eval()?;
        Ok(patched)
    }

    fn generate_segment_with_retries<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        stream_vae: bool,
        seg_idx: usize,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let target_token_len = self.tokenizer.encode(text)?.len().max(1);
        let ratio_limit = (req.retry_badcase_ratio_threshold.max(2.0) * (target_token_len as f32))
            .ceil() as usize;
        let max_len_capped = if req.retry_badcase {
            (ratio_limit + 10).min(req.max_tokens)
        } else {
            req.max_tokens
        };

        if stream_vae || !req.retry_badcase {
            return self.generate_segment(text, prompt, req, max_len_capped, stream_vae, emit);
        }

        let max_attempts = req.retry_badcase_max_times.max(1);
        let mut last_result: Option<(Vec<f32>, usize, usize)> = None;
        for attempt in 0..max_attempts {
            if attempt > 0
                && let Some(base_seed) = req.seed
            {
                let retry_seed = base_seed
                    .wrapping_add((seg_idx as u64) * 100)
                    .wrapping_add(attempt as u64);
                random::seed(retry_seed)?;
            }
            let mut buffered = Vec::new();
            let (tokens, patches) =
                self.generate_segment(text, prompt, req, max_len_capped, false, |samples, _| {
                    buffered.extend_from_slice(&samples);
                    true
                })?;
            let is_badcase = patches >= ratio_limit && attempt + 1 < max_attempts;
            if is_badcase {
                warn!(
                    attempt = attempt + 1,
                    patches,
                    target_token_len,
                    ratio = patches as f32 / target_token_len as f32,
                    "badcase detected (audio/text ratio exceeded threshold); retrying segment"
                );
                last_result = Some((buffered, tokens, patches));
                continue;
            }
            emit(buffered, true);
            return Ok((tokens, patches));
        }

        if let Some((buffered, tokens, patches)) = last_result {
            emit(buffered, true);
            return Ok((tokens, patches));
        }
        emit(Vec::new(), true);
        Ok((0, 0))
    }

    fn generate_segment<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        max_tokens: usize,
        stream_vae: bool,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let patch_size = self.config.patch_size as i32;
        let latent_dim = self.config.feat_dim as i32;
        let scale_emb = if self.config.lm_config.use_mup {
            self.config.lm_config.scale_emb
        } else {
            1.0
        };

        let ref_feat = prompt.and_then(|p| p.ref_feat.as_ref());
        let prompt_feat = prompt.and_then(|p| p.prompt_feat.as_ref());
        let prompt_text = prompt.and_then(|p| p.prompt_text.as_deref());
        let has_continuation = prompt_feat.is_some() && prompt_text.is_some();

        // Build combined text_token, audio_feat, text_mask, audio_mask sequences.
        let (text_ids, text_token, audio_feat, text_mask, audio_mask) =
            self.build_prefill_inputs(text, ref_feat, prompt_feat, prompt_text)?;
        let token_count = text_ids.len();

        // Add batch dimension: (1, S) and (1, S, P, D)
        let seq_len = text_token.shape()[0];
        let text_token = text_token.reshape(&[1, seq_len])?;
        let audio_feat = audio_feat.reshape(&[1, seq_len, patch_size, latent_dim])?;

        // Text embeddings
        let mut text_embed = self.base_lm.embed_tokens(&text_token)?;
        let dtype = text_embed.dtype();
        if (scale_emb - 1.0).abs() > 1e-6 {
            text_embed = text_embed.multiply(Array::from_f32(scale_emb).as_dtype(dtype)?)?;
        }

        let text_mask_3d = text_mask.reshape(&[1, seq_len, 1])?.as_dtype(dtype)?;
        let audio_mask_3d = audio_mask.reshape(&[1, seq_len, 1])?.as_dtype(dtype)?;

        // Encode audio prefix patches through LocEnc + enc_to_lm_proj
        let feat_embed = self.feat_encoder.forward(&audio_feat.as_dtype(dtype)?)?;
        let feat_embed = self.enc_to_lm_proj.forward(&feat_embed)?;

        let combined_embed = text_mask_3d
            .multiply(&text_embed)?
            .add(audio_mask_3d.multiply(&feat_embed)?)?;

        let mut prefix_feat_cond = audio_feat.try_index((.., seq_len - 1, .., ..))?; // (1, P, D)

        // Prefill TSLM (base_lm)
        let mut lm_cache = self.base_lm.new_cache();
        let enc_outputs = self
            .base_lm
            .forward(&combined_embed, true, Some(&mut lm_cache))?;

        // Apply FSQ to audio positions only
        let enc_outputs = self
            .fsq_layer
            .forward(&enc_outputs)?
            .multiply(&audio_mask_3d)?
            .add(enc_outputs.multiply(&text_mask_3d)?)?;

        let mut lm_hidden = enc_outputs.try_index((.., seq_len - 1, ..))?; // (1, H)

        // Prefill RALM (residual_lm) with V2 fusion_concat_proj
        let masked_feat = audio_mask_3d.multiply(&feat_embed)?;
        let residual_input = self
            .fusion_concat_proj
            .forward(&ops::concatenate(&[&enc_outputs, &masked_feat], -1)?)?;
        let mut res_cache = self.residual_lm.new_cache();
        let residual_outputs =
            self.residual_lm
                .forward(&residual_input, true, Some(&mut res_cache))?;
        let mut residual_hidden = residual_outputs.try_index((.., seq_len - 1, ..))?; // (1, H)

        // Materialize prefill outputs & caches in one GPU submission.
        {
            let mut to_eval: Vec<&Array> = vec![&lm_hidden, &residual_hidden, &prefix_feat_cond];
            to_eval.extend(lm_cache.arrays());
            to_eval.extend(res_cache.arrays());
            transforms::eval(to_eval)?;
        }

        // Seed continuation context patches for seamless AudioVAE transitions.
        let mut context_prefix: Vec<Array> = Vec::new();
        if has_continuation && let Some(pf) = prompt_feat {
            let pf_len = usize::try_from(pf.shape()[0]).unwrap_or(0);
            let ctx_len = req.streaming_prefix_len.saturating_sub(1).min(pf_len);
            for idx in (pf_len - ctx_len)..pf_len {
                let p = pf
                    .try_index((idx as i32, .., ..))?
                    .reshape(&[1, 1, patch_size, latent_dim])?;
                context_prefix.push(p);
            }
        }
        let initial_context_len = context_prefix.len();
        let decode_patch_len = self.config.patch_size * self.audio_vae.decode_chunk_size;

        // Track generated patches (and stateful streaming AudioVAE decoder).
        let mut all_generated: Vec<Array> = if stream_vae {
            Vec::new()
        } else {
            context_prefix.clone()
        };
        let mut streaming_vae = if stream_vae {
            let mut dec = self.audio_vae.streaming_decoder();
            // Prime causal conv states with continuation prompt prefix patches (discarding
            // their warmup waveform) so the very first generated patch transitions seamlessly.
            if !context_prefix.is_empty() {
                let ctx_refs: Vec<&Array> = context_prefix.iter().collect();
                let stacked_ctx = ops::concatenate(&ctx_refs, 1)?;
                let flat_ctx = stacked_ctx.reshape(&[1, -1, latent_dim])?;
                let _ = dec.decode_chunk(&flat_ctx)?;
            }
            Some(dec)
        } else {
            None
        };
        let mut stream_pending: Vec<Array> = Vec::new();
        let stream_chunk_size = req.stream_chunk_patches.max(1);

        let mut generated_patches = 0usize;
        let mut stopped = false;

        for step in 0..max_tokens {
            // V2: concatenate projected TSLM and RALM states -> (1, 2 * H_dit)
            let dit_h1 = self.lm_to_dit_proj.forward(&lm_hidden)?;
            let dit_h2 = self.res_to_dit_proj.forward(&residual_hidden)?;
            let dit_h = ops::concatenate(&[&dit_h1, &dit_h2], -1)?;

            let cond_in = prefix_feat_cond.transpose_axes(&[0, 2, 1])?; // (1, D, P)
            let pred_feat = self.feat_decoder.sample(
                &dit_h,
                &cond_in,
                CfmSampleOptions {
                    n_timesteps: req.inference_timesteps,
                    patch_size: self.config.patch_size,
                    temperature: req.temperature,
                    cfg_value: req.cfg_value,
                    use_cfg_zero_star: req.use_cfg_zero_star,
                },
            )?;
            let pred_feat = pred_feat.transpose_axes(&[0, 2, 1])?; // (1, P, D)
            let pred_patch_4d = pred_feat.reshape(&[1, 1, patch_size, latent_dim])?;

            // Stop prediction on current lm_hidden
            let stop_logits = self
                .stop_head
                .forward(&nn::silu(self.stop_proj.forward(&lm_hidden)?)?)?;
            let stop_flag_arr = ops::indexing::argmax_axis(&stop_logits, -1, false)?;

            // Build autoregressive step graph BEFORE the single eval boundary so DiT + LocEnc
            // + TSLM + FSQ + RALM + stop head execute in ONE Metal command buffer per patch!
            let curr_embed = self
                .enc_to_lm_proj
                .forward(&self.feat_encoder.forward(&pred_patch_4d.as_dtype(dtype)?)?)?;
            let new_lm_out = self
                .base_lm
                .forward(&curr_embed, true, Some(&mut lm_cache))?;
            let next_lm_hidden = self
                .fsq_layer
                .forward(&new_lm_out.try_index((.., 0, ..))?)?;

            let next_lm_3d = next_lm_hidden.reshape(&[1, 1, -1])?;
            let curr_res_in = self
                .fusion_concat_proj
                .forward(&ops::concatenate(&[&next_lm_3d, &curr_embed], -1)?)?;
            let new_res_out = self
                .residual_lm
                .forward(&curr_res_in, true, Some(&mut res_cache))?;
            let next_res_hidden = new_res_out.try_index((.., 0, ..))?;

            // Single per-patch GPU evaluation boundary.
            {
                let mut to_eval: Vec<&Array> = vec![
                    &pred_patch_4d,
                    &stop_flag_arr,
                    &next_lm_hidden,
                    &next_res_hidden,
                ];
                to_eval.extend(lm_cache.arrays());
                to_eval.extend(res_cache.arrays());
                transforms::eval(to_eval)?;
            }

            let stop_flag = stop_flag_arr.as_dtype(Dtype::Int32)?;
            stop_flag.eval()?;
            let is_stop = stop_flag.item_exact::<i32>() == 1;

            generated_patches += 1;
            if stream_vae {
                stream_pending.push(pred_patch_4d);
            } else {
                all_generated.push(pred_patch_4d);
            }

            let hit_stop = step > req.min_tokens && is_stop;
            let hit_max = step + 1 == max_tokens;

            if let Some(vae_dec) = streaming_vae.as_mut()
                && (stream_pending.len() >= stream_chunk_size || hit_stop || hit_max)
            {
                let refs: Vec<&Array> = stream_pending.iter().collect();
                let stacked = ops::concatenate(&refs, 1)?;
                let flat = stacked.reshape(&[1, -1, latent_dim])?;
                let audio = vae_dec.decode_chunk(&flat)?;
                let audio_f32 = audio.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
                audio_f32.eval()?;
                let pcm = audio_f32.as_slice::<f32>().to_vec();
                stream_pending.clear();

                let seg_done = hit_stop || hit_max;
                if !emit(pcm, seg_done) {
                    stopped = true;
                    break;
                }
            }

            if hit_stop {
                stopped = true;
                break;
            }

            lm_hidden = next_lm_hidden;
            residual_hidden = next_res_hidden;
            prefix_feat_cond = pred_feat;
        }

        // Flush remaining patches in non-streaming mode (single AudioVAE decode pass).
        if !stream_vae {
            if all_generated.is_empty() {
                emit(Vec::new(), true);
            } else {
                let refs: Vec<&Array> = all_generated.iter().collect();
                let stacked = ops::concatenate(&refs, 1)?; // (1, Total, P, D)
                let flat = stacked.reshape(&[1, -1, latent_dim])?;
                let audio = self.audio_vae.decode(&flat)?;
                let audio_f32 = audio.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
                audio_f32.eval()?;
                let mut pcm = audio_f32.as_slice::<f32>().to_vec();

                if has_continuation && initial_context_len > 0 {
                    let trim_samples = decode_patch_len * initial_context_len;
                    if trim_samples < pcm.len() {
                        pcm.drain(0..trim_samples);
                    }
                }
                emit(pcm, true);
            }
        } else if !stopped
            && !stream_pending.is_empty()
            && let Some(vae_dec) = streaming_vae.as_mut()
        {
            let refs: Vec<&Array> = stream_pending.iter().collect();
            let stacked = ops::concatenate(&refs, 1)?;
            let flat = stacked.reshape(&[1, -1, latent_dim])?;
            let audio = vae_dec.decode_chunk(&flat)?;
            let audio_f32 = audio.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
            audio_f32.eval()?;
            let pcm = audio_f32.as_slice::<f32>().to_vec();
            emit(pcm, true);
        }

        Ok((token_count, generated_patches))
    }

    fn build_prefill_inputs(
        &self,
        text: &str,
        ref_feat: Option<&Array>,
        prompt_feat: Option<&Array>,
        prompt_text: Option<&str>,
    ) -> Result<(Vec<i32>, Array, Array, Array, Array)> {
        let patch_size = self.config.patch_size as i32;
        let latent_dim = self.config.feat_dim as i32;

        let combined_text = match (prompt_feat, prompt_text) {
            (Some(_), Some(pt)) => format!("{pt}{text}"),
            _ => text.to_string(),
        };
        let text_ids = self.tokenizer.encode(&combined_text)?;
        let mut text_toks = text_ids.clone();
        text_toks.push(AUDIO_START_TOKEN);
        let text_len = text_toks.len() as i32;

        let text_token_arr = Array::from_slice(&text_toks, &[text_len]);
        let text_pad_feat = ops::zeros::<f32>(&[text_len, patch_size, latent_dim])?;
        let text_ones = ops::ones::<f32>(&[text_len])?;
        let text_zeros = ops::zeros::<f32>(&[text_len])?;

        let mut token_parts: Vec<Array> = Vec::new();
        let mut feat_parts: Vec<Array> = Vec::new();
        let mut t_mask_parts: Vec<Array> = Vec::new();
        let mut a_mask_parts: Vec<Array> = Vec::new();

        // Optional reference voice prefix: [ref_start, ref_audio_patches, ref_end]
        if let Some(rf) = ref_feat {
            let ref_len = rf.shape()[0];
            let z1 = ops::zeros::<f32>(&[1, patch_size, latent_dim])?;
            let ref_tokens = ops::concatenate(
                &[
                    &Array::from_slice(&[REF_AUDIO_START_TOKEN], &[1]),
                    &ops::zeros::<i32>(&[ref_len])?,
                    &Array::from_slice(&[REF_AUDIO_END_TOKEN], &[1]),
                ],
                0,
            )?;
            let ref_feats = ops::concatenate(&[&z1, rf, &z1], 0)?;
            let ref_t_mask = ops::concatenate(
                &[
                    &ops::ones::<f32>(&[1])?,
                    &ops::zeros::<f32>(&[ref_len])?,
                    &ops::ones::<f32>(&[1])?,
                ],
                0,
            )?;
            let ref_a_mask = ops::concatenate(
                &[
                    &ops::zeros::<f32>(&[1])?,
                    &ops::ones::<f32>(&[ref_len])?,
                    &ops::zeros::<f32>(&[1])?,
                ],
                0,
            )?;
            token_parts.push(ref_tokens);
            feat_parts.push(ref_feats);
            t_mask_parts.push(ref_t_mask);
            a_mask_parts.push(ref_a_mask);
        }

        // Text segment
        token_parts.push(text_token_arr);
        feat_parts.push(text_pad_feat);
        t_mask_parts.push(text_ones);
        a_mask_parts.push(text_zeros);

        // Optional continuation prompt audio suffix
        if let (Some(pf), Some(_)) = (prompt_feat, prompt_text) {
            let pf_len = pf.shape()[0];
            token_parts.push(ops::zeros::<i32>(&[pf_len])?);
            feat_parts.push(pf.clone());
            t_mask_parts.push(ops::zeros::<f32>(&[pf_len])?);
            a_mask_parts.push(ops::ones::<f32>(&[pf_len])?);
        }

        let concat = |parts: &[Array]| -> Result<Array> {
            if parts.len() == 1 {
                return Ok(parts[0].clone());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Ok(ops::concatenate(&refs, 0)?)
        };

        Ok((
            text_ids,
            concat(&token_parts)?,
            concat(&feat_parts)?,
            concat(&t_mask_parts)?,
            concat(&a_mask_parts)?,
        ))
    }
}

/// Maximum number of encoded voice prompts retained in memory per model instance.
const MAX_PROMPT_CACHE_ENTRIES: usize = 8;

#[derive(Debug, Clone, Copy)]
enum PadSide {
    Left,
    Right,
}

struct EncodedVoicePrompt {
    ref_feat: Option<Array>,
    prompt_feat: Option<Array>,
    prompt_text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AudioFingerprint {
    sample_rate: u32,
    len: usize,
    hash_a: u64,
    hash_b: u64,
}

impl AudioFingerprint {
    fn from_pcm(samples: &[f32], sample_rate: u32) -> Self {
        // Two independent 64-bit mixing hashes over every sample's exact IEEE-754 bits.
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &s in samples {
            let bits = u64::from(s.to_bits());
            h1 ^= bits;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_add(bits.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            h2 = h2.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        Self {
            sample_rate,
            len: samples.len(),
            hash_a: h1,
            hash_b: h2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PromptCacheKey {
    ref_sig: Option<AudioFingerprint>,
    prompt_sig: Option<AudioFingerprint>,
    trim_silence_vad: bool,
}

impl PromptCacheKey {
    fn from_prompt(vp: &VoicePrompt) -> Self {
        Self {
            ref_sig: vp
                .ref_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            prompt_sig: vp
                .prompt_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            trim_silence_vad: vp.trim_silence_vad,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedAudioLatents {
    ref_feat: Option<Array>,
    prompt_feat: Option<Array>,
}

/// Small bounded LRU cache for AudioVAE-encoded reference/prompt audio latents.
#[derive(Debug)]
struct PromptCache {
    capacity: usize,
    entries: Vec<(PromptCacheKey, CachedAudioLatents)>,
}

impl PromptCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    fn get(&mut self, key: &PromptCacheKey) -> Option<CachedAudioLatents> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        let value = entry.1.clone();
        self.entries.push(entry);
        Some(value)
    }

    fn insert(&mut self, key: PromptCacheKey, value: CachedAudioLatents) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, value));
    }
}

/// Minimal LoRA config schema compatible with OpenBMB `lora_config.json`.
#[derive(Debug, Deserialize)]
struct LoraConfigFile {
    #[serde(default)]
    lora_config: Option<LoraHyperparams>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct LoraHyperparams {
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[allow(clippy::disallowed_methods)]
fn resolve_lora_paths(path: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    if path.is_dir() {
        let weights = path.join("lora_weights.safetensors");
        if !weights.is_file() {
            return Err(VoxCpmError::Config(format!(
                "missing lora_weights.safetensors in LoRA directory {}",
                path.display()
            )));
        }
        let cfg = path.join("lora_config.json");
        let cfg_opt = cfg.is_file().then_some(cfg);
        return Ok((weights, cfg_opt));
    }
    if path.is_file() {
        let cfg_opt = path
            .parent()
            .map(|p| p.join("lora_config.json"))
            .filter(|p| p.is_file());
        return Ok((path.to_path_buf(), cfg_opt));
    }
    Err(VoxCpmError::InvalidInput(format!(
        "LoRA checkpoint path '{}' does not exist",
        path.display()
    )))
}

#[allow(clippy::disallowed_methods)]
fn load_lora_alpha(config_path: Option<&Path>) -> Result<Option<f32>> {
    let Some(path) = config_path else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).map_err(|e| VoxCpmError::io_path(path, e))?;
    let parsed: LoraConfigFile = serde_json::from_str(&raw)
        .map_err(|e| VoxCpmError::Config(format!("invalid {}: {e}", path.display())))?;
    let alpha = parsed
        .lora_config
        .and_then(|c| c.alpha.or(c.lora_alpha))
        .or(parsed.alpha)
        .or(parsed.lora_alpha);
    Ok(alpha)
}

fn parse_lora_key(raw_key: &str) -> Option<(String, bool)> {
    let normalized = raw_key.replace("._orig_mod.", ".");
    for (suffix, is_a) in [
        (".lora_A.weight", true),
        (".lora_A", true),
        (".lora_a.weight", true),
        (".lora_a", true),
        (".lora_B.weight", false),
        (".lora_B", false),
        (".lora_b.weight", false),
        (".lora_b", false),
    ] {
        if let Some(prefix) = normalized.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_a));
        }
    }
    None
}

fn build_lora_adapters(
    tensors: HashMap<String, Array>,
    alpha_override: Option<f32>,
) -> Result<HashMap<String, LoraAdapter>> {
    let mut pairs: HashMap<String, (Option<Array>, Option<Array>)> = HashMap::new();
    for (key, arr) in tensors {
        if let Some((prefix, is_a)) = parse_lora_key(&key) {
            let entry = pairs.entry(prefix).or_insert((None, None));
            if is_a {
                entry.0 = Some(arr);
            } else {
                entry.1 = Some(arr);
            }
        }
    }

    let mut adapters = HashMap::with_capacity(pairs.len());
    for (prefix, (a_opt, b_opt)) in pairs {
        let (Some(lora_a), Some(lora_b)) = (a_opt, b_opt) else {
            return Err(VoxCpmError::weight(
                prefix,
                "incomplete LoRA pair (expected both lora_A and lora_B)",
            ));
        };
        let a_shape = lora_a.shape();
        let b_shape = lora_b.shape();
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] <= 0 || a_shape[0] != b_shape[1] {
            return Err(VoxCpmError::weight(
                prefix,
                format!(
                    "incompatible LoRA shapes: lora_A={a_shape:?}, lora_B={b_shape:?} (expected \
                     [r, in] and [out, r])"
                ),
            ));
        }
        let rank = a_shape[0] as f32;
        // Default to OpenBMB LoRAConfig convention (alpha = 2 * r) when lora_config.json is absent.
        let alpha = alpha_override.unwrap_or(rank * 2.0);
        let scale = alpha / rank;
        adapters.insert(
            prefix,
            LoraAdapter {
                lora_a,
                lora_b,
                scale,
            },
        );
    }
    Ok(adapters)
}

/// Resolve the effective [`VoicePrompt`] given an optional style `instruct`.
///
/// When `instruct` is non-empty and the voice prompt includes continuation audio (`prompt_audio`),
/// automatically switches to VoxCPM2's Reference-Only Controllable Cloning mode (using `ref_audio`
/// if available, or promoting `prompt_audio` to `ref_audio` for legacy continuation-only profiles)
/// so the speaker's timbre is preserved while natural-language style control takes full effect.
fn resolve_effective_voice_prompt<'a>(
    voice_prompt: Option<&'a VoicePrompt>,
    instruct: Option<&str>,
) -> Option<Cow<'a, VoicePrompt>> {
    let vp = voice_prompt?;
    let has_instruct = instruct.is_some_and(|s| !s.trim().is_empty());
    if !has_instruct || vp.prompt_audio.is_none() {
        return Some(Cow::Borrowed(vp));
    }
    let ref_audio = vp.ref_audio.clone().or_else(|| vp.prompt_audio.clone());
    debug!(
        promoted_from_prompt = vp.ref_audio.is_none(),
        "switching voice prompt to reference-only controllable cloning mode for style `instruct`"
    );
    Some(Cow::Owned(VoicePrompt {
        ref_audio,
        prompt_audio: None,
        prompt_text: None,
        trim_silence_vad: vp.trim_silence_vad,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_switch_to_controllable_ref_mode_when_instruct_applied_to_cloned_voice() {
        let ultimate = VoicePrompt {
            ref_audio: Some((vec![0.1, 0.2], 48_000)),
            prompt_audio: Some((vec![0.1, 0.2], 48_000)),
            prompt_text: Some("hello".into()),
            trim_silence_vad: true,
        };
        // Default (no instruct) keeps full Ultimate Cloning (ref + prompt).
        let eff_default = resolve_effective_voice_prompt(Some(&ultimate), None).expect("some");
        assert!(eff_default.ref_audio.is_some());
        assert!(eff_default.prompt_audio.is_some());
        assert_eq!(eff_default.prompt_text.as_deref(), Some("hello"));

        // With style instruct, drops continuation prompt and keeps ref_audio only.
        let eff_styled =
            resolve_effective_voice_prompt(Some(&ultimate), Some("calm studio podcast style"))
                .expect("some");
        assert!(eff_styled.ref_audio.is_some());
        assert!(eff_styled.prompt_audio.is_none());
        assert!(eff_styled.prompt_text.is_none());

        // Legacy continuation-only saved voice promotes prompt_audio to ref_audio.
        let legacy = VoicePrompt {
            ref_audio: None,
            prompt_audio: Some((vec![0.3, -0.3], 48_000)),
            prompt_text: Some("old sample".into()),
            trim_silence_vad: true,
        };
        let eff_legacy =
            resolve_effective_voice_prompt(Some(&legacy), Some("gentle whisper")).expect("some");
        assert_eq!(eff_legacy.ref_audio.as_ref().map(|(s, _)| s.len()), Some(2));
        assert!(eff_legacy.prompt_audio.is_none());
        assert!(eff_legacy.prompt_text.is_none());
    }

    #[test]
    fn test_should_parse_openbmb_lora_keys_and_compute_scaled_delta() {
        let mut tensors = HashMap::new();
        // OpenBMB torch.compile-style key + standard key
        tensors.insert(
            "base_lm.layers.0._orig_mod.self_attn.q_proj.lora_A".to_string(),
            Array::from_slice(&[1.0_f32, 0.0, 0.0, 1.0], &[2, 2]),
        );
        tensors.insert(
            "base_lm.layers.0._orig_mod.self_attn.q_proj.lora_B".to_string(),
            Array::from_slice(&[0.5_f32, 0.0, 0.0, 0.5], &[2, 2]),
        );

        let adapters = build_lora_adapters(tensors, Some(4.0)).expect("valid lora");
        let adapter = adapters
            .get("base_lm.layers.0.self_attn.q_proj")
            .expect("normalized key present");
        assert!((adapter.scale - 2.0).abs() < 1e-6);

        let x = Array::from_slice(&[2.0_f32, -3.0], &[1, 2])
            .as_dtype(Dtype::Bfloat16)
            .expect("bf16");
        let delta = adapter
            .forward(&x)
            .expect("lora forward")
            .as_dtype(Dtype::Float32)
            .expect("f32");
        delta.eval().expect("eval");
        let vals = delta.as_slice::<f32>();
        assert!((vals[0] - 2.0).abs() < 0.05);
        assert!((vals[1] + 3.0).abs() < 0.05);
    }

    #[test]
    fn test_should_distinguish_prompt_fingerprints_and_evict_lru() {
        let a = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
        let a_same = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
        let a_diff_sample = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.31], 48_000);
        let a_diff_sr = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 16_000);
        assert_eq!(a, a_same);
        assert_ne!(a, a_diff_sample);
        assert_ne!(a, a_diff_sr);

        let mut cache = PromptCache::new(2);
        let k1 = PromptCacheKey {
            ref_sig: Some(a),
            prompt_sig: None,
            trim_silence_vad: true,
        };
        let k2 = PromptCacheKey {
            ref_sig: Some(a_diff_sample),
            prompt_sig: None,
            trim_silence_vad: true,
        };
        let k3 = PromptCacheKey {
            ref_sig: Some(a_diff_sr),
            prompt_sig: None,
            trim_silence_vad: false,
        };
        let empty = CachedAudioLatents {
            ref_feat: None,
            prompt_feat: None,
        };
        cache.insert(k1, empty.clone());
        cache.insert(k2, empty.clone());
        // Touch k1 so k2 becomes least recently used.
        assert!(cache.get(&k1).is_some());
        cache.insert(k3, empty);
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
        assert!(cache.get(&k2).is_none());
    }
}
