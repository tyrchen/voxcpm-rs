//! Local acoustic patch encoder (`LocEnc`) for VoxCPM2.

use std::collections::HashMap;

use mlx_rs::{
    Array,
    ops::{self, indexing::TryIndexOp},
};

use crate::{
    config::LmConfig,
    error::Result,
    model::{
        linear::{MaybeQuantizedLinear, take_tensor},
        minicpm::MiniCpmModel,
    },
};

/// Encodes each `(patch_size, feat_dim)` continuous acoustic latent patch into a single
/// `hidden_size` summary vector via a non-causal MiniCPM encoder with a learnable `[CLS]` token.
#[derive(Debug, Clone)]
pub struct VoxCpmLocEnc {
    special_token: Array,
    in_proj: MaybeQuantizedLinear,
    encoder: MiniCpmModel,
    hidden_size: i32,
}

impl VoxCpmLocEnc {
    /// Load `feat_encoder` weights from `weights` at `prefix`.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        input_dim: usize,
    ) -> Result<Self> {
        let special_token = take_tensor(weights, &format!("{prefix}.special_token"))?;
        let in_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.in_proj"),
            input_dim,
            config.hidden_size,
            true,
            None,
            None,
        )?;
        let encoder = MiniCpmModel::load(weights, &format!("{prefix}.encoder"), config, None)?;
        Ok(Self {
            special_token,
            in_proj,
            encoder,
            hidden_size: config.hidden_size as i32,
        })
    }

    /// Encode input patches `x` of shape `(B, T, P, D)` -> `(B, T, hidden_size)`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let t = shape[1];
        let p = shape[2];

        let h = self.in_proj.forward(x)?;
        let cls = ops::broadcast_to(&self.special_token, &[b, t, 1, self.hidden_size])?
            .as_dtype(h.dtype())?;
        let seq = ops::concatenate(&[&cls, &h], 2)?;
        let seq = seq.reshape(&[b * t, p + 1, self.hidden_size])?;

        let out = self.encoder.forward(&seq, false, None)?;
        let cls_out = out.try_index((.., 0, ..))?;
        Ok(cls_out.reshape(&[b, t, self.hidden_size])?)
    }
}
