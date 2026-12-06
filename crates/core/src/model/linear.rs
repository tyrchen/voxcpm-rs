//! Dynamic dense/quantized linear and embedding layers with optional LoRA adapters.

use std::collections::HashMap;

use mlx_rs::{
    Array,
    ops::{self, DequantizeOptions, QuantizedMatmulOptions},
};

use crate::error::{Result, VoxCpmError};

/// Helper to remove a required tensor from a loaded safetensors map.
pub(crate) fn take_tensor(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .remove(key)
        .ok_or_else(|| VoxCpmError::weight(key, "missing required tensor"))
}

/// Optional additive low-rank adapter (`x @ A^T @ B^T * scale`) for hot-swappable voices/styles.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// Down-projection weight `(rank, in_features)`.
    pub lora_a: Array,
    /// Up-projection weight `(out_features, rank)`.
    pub lora_b: Array,
    /// Scaling factor (`alpha / rank`).
    pub scale: f32,
}

impl LoraAdapter {
    /// Compute the low-rank residual update for `x`, aligning dtypes cleanly.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let dtype = x.dtype();
        let a_t = self.lora_a.t().as_dtype(dtype)?;
        let b_t = self.lora_b.t().as_dtype(dtype)?;
        let h = ops::matmul(x, &a_t)?;
        let out = ops::matmul(&h, &b_t)?;
        let scale = Array::from_f32(self.scale).as_dtype(dtype)?;
        Ok(out.multiply(&scale)?)
    }
}

/// Linear layer that transparently executes either dense matmul (BF16/F16/F32)
/// or MLX affine quantized matmul (4-bit / 8-bit / mixed precision).
#[derive(Debug, Clone)]
pub struct MaybeQuantizedLinear {
    kind: LinearKind,
    bias: Option<Array>,
    lora: Option<LoraAdapter>,
}

#[derive(Debug, Clone)]
enum LinearKind {
    Dense {
        /// Stored pre-transposed as `(in_features, out_features)` for zero-cost forward matmul.
        weight_t: Array,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
}

impl MaybeQuantizedLinear {
    /// Load a dense or quantized linear layer from `weights` at `prefix`.
    ///
    /// Automatically detects MLX affine quantization by inspecting `<prefix>.scales`
    /// and infers per-layer `(group_size, bits)` directly from tensor dimensions so
    /// uniform (4-bit / 8-bit / bf16) and mixed-precision checkpoints all work seamlessly.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        default_group_size: Option<i32>,
        default_bits: Option<i32>,
    ) -> Result<Self> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let bias_key = format!("{prefix}.bias");

        let weight = take_tensor(weights, &weight_key)?;
        let bias = if expect_bias {
            Some(take_tensor(weights, &bias_key)?)
        } else {
            weights.remove(&bias_key)
        };

        let kind = if let Some(scales) = weights.remove(&scales_key) {
            let biases = take_tensor(weights, &biases_key)?;
            let (group_size, bits) = infer_quant_params(
                &weight_key,
                weight.shape(),
                scales.shape(),
                in_features,
                default_group_size,
                default_bits,
            )?;
            LinearKind::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            }
        } else {
            // Expected shape is (out_features, in_features). Support transposed fallback.
            let shape = weight.shape();
            let weight_t = if shape.len() == 2
                && shape[0] as usize == out_features
                && shape[1] as usize == in_features
            {
                weight.t()
            } else if shape.len() == 2
                && shape[0] as usize == in_features
                && shape[1] as usize == out_features
            {
                weight
            } else {
                return Err(VoxCpmError::weight(
                    weight_key,
                    format!("expected shape [{out_features}, {in_features}], got {shape:?}"),
                ));
            };
            LinearKind::Dense { weight_t }
        };

        Ok(Self {
            kind,
            bias,
            lora: None,
        })
    }

    /// Attach or replace an optional runtime LoRA adapter.
    pub fn set_lora(&mut self, adapter: Option<LoraAdapter>) {
        self.lora = adapter;
    }

    /// Forward pass `y = x W^T (+ b) (+ lora(x))`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let mut out = match &self.kind {
            LinearKind::Dense { weight_t } => ops::matmul(x, weight_t)?,
            LinearKind::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => ops::quantized_matmul(
                x,
                weight,
                scales,
                Some(biases),
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                },
            )?,
        };

        if let Some(bias) = &self.bias {
            out = out.add(bias)?;
        }
        if let Some(lora) = &self.lora {
            let delta = lora.forward(x)?;
            out = out.add(&delta)?;
        }
        Ok(out)
    }
}

/// Embedding layer supporting both dense (BF16/F16/F32) and MLX affine quantized embeddings.
#[derive(Debug, Clone)]
pub struct MaybeQuantizedEmbedding {
    kind: EmbeddingKind,
    embed_dim: usize,
}

#[derive(Debug, Clone)]
enum EmbeddingKind {
    Dense {
        weight: Array,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
}

impl MaybeQuantizedEmbedding {
    /// Load a dense or quantized embedding table at `prefix`.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        default_group_size: Option<i32>,
        default_bits: Option<i32>,
    ) -> Result<Self> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");

        let weight = take_tensor(weights, &weight_key)?;
        if weight.ndim() != 2 || weight.shape()[0] as usize != vocab_size {
            return Err(VoxCpmError::weight(
                weight_key,
                format!("expected vocab dim {vocab_size}, got {:?}", weight.shape()),
            ));
        }

        let kind = if let Some(scales) = weights.remove(&scales_key) {
            let biases = take_tensor(weights, &biases_key)?;
            let (group_size, bits) = infer_quant_params(
                &weight_key,
                weight.shape(),
                scales.shape(),
                embed_dim,
                default_group_size,
                default_bits,
            )?;
            EmbeddingKind::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            }
        } else {
            if weight.shape()[1] as usize != embed_dim {
                return Err(VoxCpmError::weight(
                    weight_key,
                    format!("expected embed_dim {embed_dim}, got {:?}", weight.shape()),
                ));
            }
            EmbeddingKind::Dense { weight }
        };

        Ok(Self { kind, embed_dim })
    }

    /// Look up token embeddings for an integer array `ids` of arbitrary shape `(...)` -> `(...,
    /// D)`.
    pub fn forward(&self, ids: &Array) -> Result<Array> {
        let orig_shape = ids.shape().to_vec();
        let flat = ids.reshape(&[-1])?;

        let gathered = match &self.kind {
            EmbeddingKind::Dense { weight } => weight.take_axis(&flat, 0)?,
            EmbeddingKind::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let w = weight.take_axis(&flat, 0)?;
                let s = scales.take_axis(&flat, 0)?;
                let b = biases.take_axis(&flat, 0)?;
                ops::dequantize(
                    &w,
                    &s,
                    Some(&b),
                    DequantizeOptions {
                        group_size: Some(*group_size),
                        bits: Some(*bits),
                        ..Default::default()
                    },
                )?
            }
        };

        let mut out_shape = orig_shape;
        out_shape.push(
            i32::try_from(self.embed_dim)
                .map_err(|_| VoxCpmError::Config("embed_dim exceeds i32::MAX".into()))?,
        );
        Ok(gathered.reshape(&out_shape)?)
    }
}

/// Infer `(group_size, bits)` for MLX affine-quantized U32 weights from `(weight, scales)` shapes.
fn infer_quant_params(
    key: &str,
    weight_shape: &[i32],
    scales_shape: &[i32],
    in_features: usize,
    default_group_size: Option<i32>,
    default_bits: Option<i32>,
) -> Result<(i32, i32)> {
    if weight_shape.len() != 2 || scales_shape.len() != 2 {
        return Err(VoxCpmError::weight(
            key,
            format!(
                "expected 2D quantized weight & scales, got {weight_shape:?} and {scales_shape:?}"
            ),
        ));
    }

    let n_groups = usize::try_from(scales_shape[1])
        .map_err(|_| VoxCpmError::weight(key, "negative scales dim"))?;
    let packed_cols = usize::try_from(weight_shape[1])
        .map_err(|_| VoxCpmError::weight(key, "negative weight dim"))?;

    let group_size = if n_groups > 0 && in_features.is_multiple_of(n_groups) {
        i32::try_from(in_features / n_groups)
            .map_err(|_| VoxCpmError::weight(key, "group_size exceeds i32"))?
    } else if let Some(gs) = default_group_size {
        gs
    } else {
        return Err(VoxCpmError::weight(
            key,
            format!("cannot infer group_size for in_features={in_features}, n_groups={n_groups}"),
        ));
    };

    let bits = if in_features > 0 && (packed_cols * 32).is_multiple_of(in_features) {
        i32::try_from((packed_cols * 32) / in_features)
            .map_err(|_| VoxCpmError::weight(key, "bits exceeds i32"))?
    } else if let Some(b) = default_bits {
        b
    } else {
        return Err(VoxCpmError::weight(
            key,
            format!("cannot infer bits for in_features={in_features}, packed_cols={packed_cols}"),
        ));
    };

    Ok((group_size, bits))
}
