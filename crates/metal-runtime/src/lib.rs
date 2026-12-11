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

/// Legacy-compatible AOT-compiled Apple Metal 2.4/3.0 shader library (`voxcpm_metal2.metallib`),
/// targeting macOS 12.0+ with `simdgroup_matrix` GEMM/QMM and software BF16 conversion.
pub const EMBEDDED_METALLIB_METAL2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxcpm_metal2.metallib"));

/// Portable AOT-compiled Apple Metal 3.1/3.2 shader library (`voxcpm_metal3.metallib`),
/// targeting macOS 14.0+ with native hardware `bfloat` and `simdgroup_matrix` across M1–M5.
pub const EMBEDDED_METALLIB_METAL3: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxcpm_metal3.metallib"));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (`voxcpm_metal4.metallib`),
/// targeting macOS 26.0+ on M5+ when built with a Metal 4 SDK.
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
    BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalResidencySet, MetalTier, PodElement,
    ScratchArena,
};
pub use loader::{EmbeddingWeight, LinearWeight, LoraWeights, SafetensorsReader, TensorInfo};
pub use ops::MetalOps;
pub use vae_ops::AudioVaeOps;

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_metallib_os_version(bytes: &[u8]) -> (u16, u16) {
        assert!(bytes.len() >= 16, "metallib too short: {}", bytes.len());
        assert_eq!(&bytes[0..4], b"MTLB", "missing MTLB magic header");
        let major = u16::from_le_bytes([bytes[12], bytes[13]]);
        let minor = u16::from_le_bytes([bytes[14], bytes[15]]);
        (major, minor)
    }

    #[test]
    fn test_should_stamp_portable_macos_deployment_targets_in_embedded_metallibs() {
        let (m2_major, m2_minor) = parse_metallib_os_version(EMBEDDED_METALLIB_METAL2);
        assert!(
            m2_major <= 13,
            "Metal 2.4 compat metallib deployment target too high: macOS {m2_major}.{m2_minor}"
        );

        let (m3_major, m3_minor) = parse_metallib_os_version(EMBEDDED_METALLIB_METAL3);
        assert!(
            m3_major <= 15,
            "Metal 3 metallib deployment target too high: macOS {m3_major}.{m3_minor}"
        );

        if let Some(m4_bytes) = EMBEDDED_METALLIB_METAL4 {
            let (m4_major, m4_minor) = parse_metallib_os_version(m4_bytes);
            assert_eq!(
                (m4_major, m4_minor),
                (26, 0),
                "Metal 4 metallib must target macOS 26.0, got macOS {m4_major}.{m4_minor}"
            );
        }
    }

    #[test]
    fn test_should_initialize_all_embedded_metal_tiers() {
        let m2 = MetalContext::new_metal2().expect("Metal 2.4 compat tier must load");
        assert_eq!(m2.tier(), MetalTier::Metal2Compat);
        assert!(!m2.supports_nax());

        let m3 = MetalContext::new_metal3().expect("Metal 3 tier must load");
        assert_eq!(m3.tier(), MetalTier::Metal3);
        assert!(!m3.supports_nax());

        let default_ctx = MetalContext::new().expect("default Metal tier must load");
        assert!(default_ctx.aot_metallib_kb() > 0);
    }
}
