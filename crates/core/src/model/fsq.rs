//! Finite Scalar Quantization (FSQ) bottleneck layer for VoxCPM2.

use std::collections::HashMap;

use mlx_rs::{Array, ops};

use crate::{error::Result, model::linear::MaybeQuantizedLinear};

/// Projects LM hidden states through a bounded scalar quantization bottleneck:
/// `out_proj(round(tanh(in_proj(x)) * scale) / scale)`.
#[derive(Debug, Clone)]
pub struct ScalarQuantizationLayer {
    in_proj: MaybeQuantizedLinear,
    out_proj: MaybeQuantizedLinear,
    scale: f32,
}

impl ScalarQuantizationLayer {
    /// Load `fsq_layer.{in_proj, out_proj}` from `weights`.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        latent_dim: usize,
        scale: usize,
    ) -> Result<Self> {
        let in_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.in_proj"),
            in_dim,
            latent_dim,
            true,
            None,
            None,
        )?;
        let out_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.out_proj"),
            latent_dim,
            out_dim,
            true,
            None,
            None,
        )?;
        Ok(Self {
            in_proj,
            out_proj,
            scale: scale as f32,
        })
    }

    /// Apply scalar quantization in the input's native dtype (BF16/F32).
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.in_proj.forward(x)?;
        let h = ops::tanh(&h)?;
        let scale = Array::from_f32(self.scale).as_dtype(h.dtype())?;
        let q = ops::round(h.multiply(&scale)?, None)?.divide(&scale)?;
        self.out_proj.forward(&q)
    }
}
