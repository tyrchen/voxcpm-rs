//! VoxCPM2 MLX neural network layers and full model implementation.

pub mod audio_vae;
pub mod dit;
pub mod encoder;
pub mod fsq;
pub mod linear;
pub mod minicpm;
pub mod voxcpm2;

pub use voxcpm2::{
    AudioChunk, GenerationStats, MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES, SynthesisRequest, VoicePrompt,
    VoxCpm2Model,
};
