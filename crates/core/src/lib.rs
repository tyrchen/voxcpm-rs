//! Apple Silicon MLX inference engine for VoxCPM2 text-to-speech and voice cloning.
//!
//! Built directly on `mlx-rs` (`metal` + `accelerate`), `voxcpm-rs-core` supports:
//! - Unified safetensors checkpoints from `mlx-community/VoxCPM2-{8bit,4bit,bf16}` as well as
//!   custom mixed-precision checkpoints (dynamic per-layer dense/quantized dispatch).
//! - Zero-shot TTS, natural-language voice design (`(instruct)text`), controllable reference
//!   cloning, and Ultimate Cloning (audio continuation).
//! - Low-latency streaming AudioVAE V2 decoding (16 kHz encode / 48 kHz decode).
//! - Thread-safe async orchestration via [`InferenceEngine`], which pins all MLX Metal GPU
//!   execution to a single dedicated OS thread.

pub mod audio;
pub mod config;
pub mod datasets;
pub mod error;
pub mod hub;
pub mod model;
pub mod presets;
pub mod text;
pub mod tokenizer;
pub mod voices;
pub mod worker;

pub use config::VoxCpmConfig;
pub use datasets::{
    ClipAudioMetrics, ClipId, ClipQuality, DEFAULT_TRAINING_PROMPTS, DatasetClip,
    DatasetExportSummary, DatasetName, DatasetRecord, DatasetStore, DatasetSummary, RecordingStyle,
};
pub use error::{Result, VoxCpmError};
pub use hub::{
    DEFAULT_MODEL_REPO, ResolvedModelFiles, expand_model_shorthand, resolve_model_files,
};
pub use model::{AudioChunk, GenerationStats, SynthesisRequest, VoicePrompt, VoxCpm2Model};
pub use presets::{BUILTIN_PRESETS, VoicePreset, find_preset};
pub use voices::{SaveVoiceInput, VoiceAudioKind, VoiceName, VoiceProfileMeta, VoiceStore};
pub use worker::{DEFAULT_QUEUE_CAPACITY, EngineHandle, InferenceEngine, StreamEvent};

/// Crate version, taken from `Cargo.toml` at compile time.
///
/// # Examples
///
/// ```
/// assert!(!voxcpm_rs_core::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn test_should_expose_package_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
