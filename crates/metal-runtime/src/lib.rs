//! Zero-MLX native Apple Metal 3/4 AOT compute runtime for `voxcpm-rs` (`clade:DES-418`).
//!
//! This crate isolates all `objc2-metal` FFI and unified-memory pointer operations behind a safe,
//! bounds-checked Rust API so `voxcpm-rs-core` and `voxcpm-cli` remain `#![forbid(unsafe_code)]`.
#![allow(unsafe_code)]

pub mod context;
pub mod loader;
pub mod ops;
pub mod vae_ops;

use thiserror::Error;

/// Portable AOT-compiled Apple Metal 3.1/3.2 shader library (`voxcpm_metal3.metallib`),
/// compatible with M1–M5 Macs on macOS 14.4+.
pub const EMBEDDED_METALLIB_METAL3: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxcpm_metal3.metallib"));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (`voxcpm_metal4.metallib`),
/// embedded when built with a Metal 4 SDK.
#[cfg(has_metal4_metallib)]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/voxcpm_metal4.metallib"
)));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (unavailable when built without Metal 4
/// SDK).
#[cfg(not(has_metal4_metallib))]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = None;

/// Errors produced by the native Apple Metal runtime and safetensors loader.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device was found on this host.
    #[error("no Apple Metal GPU device found")]
    NoDevice,
    /// Metal object creation or pipeline compilation failed.
    #[error("Metal initialization failed: {0}")]
    Init(String),
    /// Requested compute kernel function was not found in the embedded `.metallib`.
    #[error("missing Metal kernel '{0}'")]
    MissingKernel(String),
    /// GPU command buffer reported an execution error.
    #[error("Metal command buffer execution failed: {0}")]
    CommandBuffer(String),
    /// Safetensors header, key lookup, or dtype error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// Buffer bounds, alignment, or tensor shape mismatch.
    #[error("invalid buffer/tensor shape: {0}")]
    Shape(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub use context::{
    BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalResidencySet, PodElement,
    ScratchArena,
};
pub use loader::{EmbeddingWeight, LinearWeight, LoraWeights, SafetensorsReader, TensorInfo};
pub use ops::MetalOps;
pub use vae_ops::AudioVaeOps;
