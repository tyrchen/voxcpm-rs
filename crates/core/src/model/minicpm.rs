//! MiniCPM-4 transformer backbone with cached LongRoPE and fused Metal SDPA.

use std::collections::HashMap;

use mlx_rs::{
    Array, Dtype, fast,
    fast::ScaledDotProductAttentionMask,
    nn,
    ops::{self, indexing::TryIndexOp},
};

use crate::{
    config::{LmConfig, QuantizationConfig},
    error::{Result, VoxCpmError},
    model::linear::{LoraAdapter, MaybeQuantizedEmbedding, MaybeQuantizedLinear, take_tensor},
};

/// Fast Metal RMSNorm layer (`mlx_rs::fast::rms_norm`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Array,
    eps: f32,
}

impl RmsNorm {
    /// Load `<prefix>.weight` from `weights`.
    pub fn load(weights: &mut HashMap<String, Array>, prefix: &str, eps: f32) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        Ok(Self { weight, eps })
    }

    /// Normalize along the last axis.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(x, Some(&self.weight), self.eps)?)
    }
}

/// LongRoPE positional embeddings with precomputed on-device `cos`/`sin` tables.
///
/// Unlike the Python reference (which calls `position_ids.max().item()` on every call,
/// stalling the Metal pipeline 10+ times per patch), this implementation tracks sequence
/// offsets purely on CPU and slices a cached table with zero GPU syncs.
#[derive(Debug, Clone)]
pub struct MiniCpmLongRoPe {
    inv_freq: Array,
    short_factor: Array,
    long_factor: Array,
    original_max_position_embeddings: usize,
    scaling_factor: f32,
    /// Precomputed short-context `(cos, sin)` tables of shape `(cached_len, head_dim)` in `f32`.
    cos_short: Array,
    sin_short: Array,
    cached_len: usize,
}

impl MiniCpmLongRoPe {
    /// Default precomputed position cache size (covers up to ~10 minutes of 6.25 Hz speech).
    const INITIAL_CACHE_LEN: usize = 4096;

    /// Load or construct LongRoPE frequencies and precompute the short-context cache.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
    ) -> Result<Self> {
        let head_dim = config.head_dim();
        let half_dim = head_dim / 2;

        let inv_freq = match weights.remove(&format!("{prefix}.inv_freq")) {
            Some(arr) => arr.as_dtype(Dtype::Float32)?,
            None => {
                let mut freqs = Vec::with_capacity(half_dim);
                for i in 0..half_dim {
                    let exp = (i as f32) / (half_dim as f32);
                    freqs.push(1.0_f32 / config.rope_theta.powf(exp));
                }
                Array::from_slice(&freqs, &[half_dim as i32])
            }
        };

        let short_factor = match weights.remove(&format!("{prefix}.short_factor")) {
            Some(arr) => arr.as_dtype(Dtype::Float32)?,
            None => {
                let v = config
                    .rope_scaling
                    .as_ref()
                    .filter(|r| !r.short_factor.is_empty())
                    .map(|r| r.short_factor.clone())
                    .unwrap_or_else(|| vec![1.0; half_dim]);
                Array::from_slice(&v, &[v.len() as i32])
            }
        };

        let long_factor = match weights.remove(&format!("{prefix}.long_factor")) {
            Some(arr) => arr.as_dtype(Dtype::Float32)?,
            None => {
                let v = config
                    .rope_scaling
                    .as_ref()
                    .filter(|r| !r.long_factor.is_empty())
                    .map(|r| r.long_factor.clone())
                    .unwrap_or_else(|| vec![1.0; half_dim]);
                Array::from_slice(&v, &[v.len() as i32])
            }
        };

        let orig_max = config.original_max_position_embeddings().max(2);
        let scale = (config.max_position_embeddings as f64) / (orig_max as f64);
        let scaling_factor = (1.0 + scale.max(1.0).ln() / (orig_max as f64).ln()).sqrt() as f32;

        let cached_len = Self::INITIAL_CACHE_LEN.min(orig_max);
        let (cos_short, sin_short) =
            compute_cos_sin(0, cached_len, &inv_freq, &short_factor, scaling_factor)?;
        cos_short.eval()?;
        sin_short.eval()?;

        Ok(Self {
            inv_freq,
            short_factor,
            long_factor,
            original_max_position_embeddings: orig_max,
            scaling_factor,
            cos_short,
            sin_short,
            cached_len,
        })
    }

    /// Return `(cos, sin)` of shape `(1, 1, seq_len, head_dim)` for positions
    /// `offset..offset+seq_len`.
    pub fn get_cos_sin(&self, offset: usize, seq_len: usize) -> Result<(Array, Array)> {
        let end = offset
            .checked_add(seq_len)
            .ok_or_else(|| VoxCpmError::InvalidInput("sequence offset overflow".into()))?;

        let (cos, sin) = if end <= self.cached_len {
            let start_i = i32::try_from(offset)
                .map_err(|_| VoxCpmError::InvalidInput("offset exceeds i32".into()))?;
            let end_i = i32::try_from(end)
                .map_err(|_| VoxCpmError::InvalidInput("end exceeds i32".into()))?;
            (
                self.cos_short.try_index(start_i..end_i)?,
                self.sin_short.try_index(start_i..end_i)?,
            )
        } else {
            let factors = if end > self.original_max_position_embeddings {
                &self.long_factor
            } else {
                &self.short_factor
            };
            compute_cos_sin(
                offset,
                seq_len,
                &self.inv_freq,
                factors,
                self.scaling_factor,
            )?
        };

        // Shape (1, 1, L, D) to broadcast directly over (B, H, L, D)
        let d = cos.shape()[1];
        let l = i32::try_from(seq_len)
            .map_err(|_| VoxCpmError::InvalidInput("seq_len exceeds i32".into()))?;
        Ok((cos.reshape(&[1, 1, l, d])?, sin.reshape(&[1, 1, l, d])?))
    }
}

fn compute_cos_sin(
    offset: usize,
    seq_len: usize,
    inv_freq: &Array,
    factors: &Array,
    scaling_factor: f32,
) -> Result<(Array, Array)> {
    let positions: Vec<f32> = (offset..offset + seq_len).map(|i| i as f32).collect();
    let t = Array::from_slice(&positions, &[seq_len as i32, 1]);
    let inv_f = Array::from_f32(1.0)
        .divide(factors)?
        .multiply(inv_freq)?
        .reshape(&[1, -1])?;
    let freqs = t.multiply(&inv_f)?;
    let emb = ops::concatenate(&[&freqs, &freqs], -1)?;
    let scale = Array::from_f32(scaling_factor);
    let cos = ops::cos(&emb)?.multiply(&scale)?;
    let sin = ops::sin(&emb)?.multiply(&scale)?;
    Ok((cos, sin))
}

/// Apply rotary embeddings to `q` and `k` in SDPA layout `(B, H, L, D)`.
fn apply_rotary_pos_emb(q: &Array, k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
    let q_dtype = q.dtype();
    let k_dtype = k.dtype();
    let q_rot = q
        .multiply(cos)?
        .add(rotate_half(q)?.multiply(sin)?)?
        .as_dtype(q_dtype)?;
    let k_rot = k
        .multiply(cos)?
        .add(rotate_half(k)?.multiply(sin)?)?
        .as_dtype(k_dtype)?;
    Ok((q_rot, k_rot))
}

fn rotate_half(x: &Array) -> Result<Array> {
    let d = *x
        .shape()
        .last()
        .ok_or_else(|| VoxCpmError::InvalidInput("rotate_half requires ndim >= 1".into()))?;
    let half = d / 2;
    let x1 = x.try_index((.., .., .., ..half))?;
    let x2 = x.try_index((.., .., .., half..))?;
    let neg_x2 = x2.negative()?;
    Ok(ops::concatenate(&[&neg_x2, &x1], -1)?)
}

/// Per-layer KV cache stored natively in SDPA layout `(B, num_kv_heads, seq_len, head_dim)`.
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    /// Cached keys `(B, H_kv, T, D)`.
    pub keys: Option<Array>,
    /// Cached values `(B, H_kv, T, D)`.
    pub values: Option<Array>,
}

impl LayerKvCache {
    /// Current cached sequence length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys
            .as_ref()
            .and_then(|k| k.shape().get(2).copied())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// Whether the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append new `(k, v)` tensors of shape `(B, H_kv, L, D)` and return the full views.
    pub fn update(&mut self, k: Array, v: Array) -> Result<(Array, Array)> {
        let (full_k, full_v) = match (&self.keys, &self.values) {
            (Some(prev_k), Some(prev_v)) => (
                ops::concatenate(&[prev_k, &k], 2)?,
                ops::concatenate(&[prev_v, &v], 2)?,
            ),
            _ => (k, v),
        };
        self.keys = Some(full_k.clone());
        self.values = Some(full_v.clone());
        Ok((full_k, full_v))
    }
}

/// Collection of per-layer KV caches for a `MiniCpmModel`.
#[derive(Debug, Clone)]
pub struct ModelKvCache {
    layers: Vec<LayerKvCache>,
}

impl ModelKvCache {
    /// Allocate an empty cache for `num_layers` layers.
    #[must_use]
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
        }
    }

    /// Current cached token offset.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::len)
    }

    /// Collect references to all cached KV tensors for batched `mlx_rs::transforms::eval`.
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers
            .iter()
            .flat_map(|l| l.keys.iter().chain(l.values.iter()))
    }
}

/// Grouped-query self-attention using `mlx_rs::fast::scaled_dot_product_attention`.
#[derive(Debug, Clone)]
struct Attention {
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
}

impl Attention {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let head_dim = config.head_dim();
        let q_out = config.num_attention_heads * head_dim;
        let kv_out = config.num_key_value_heads * head_dim;
        let gs = quant.map(|q| q.group_size);
        let bits = quant.map(|q| q.bits);

        let q_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.q_proj"),
            config.hidden_size,
            q_out,
            false,
            gs,
            bits,
        )?;
        let k_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.k_proj"),
            config.hidden_size,
            kv_out,
            false,
            gs,
            bits,
        )?;
        let v_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.v_proj"),
            config.hidden_size,
            kv_out,
            false,
            gs,
            bits,
        )?;
        let o_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.o_proj"),
            q_out,
            config.hidden_size,
            false,
            gs,
            bits,
        )?;

        Ok(Self {
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_key_value_heads as i32,
            head_dim: head_dim as i32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        })
    }

    fn forward(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        is_causal: bool,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, l, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let (q, k) = match rope {
            Some((cos, sin)) => apply_rotary_pos_emb(&q, &k, cos, sin)?,
            None => (q, k),
        };

        let (k, v) = match cache {
            Some(c) => c.update(k, v)?,
            None => (k, v),
        };

        let mask = if is_causal && l > 1 {
            Some(ScaledDotProductAttentionMask::Causal)
        } else {
            None
        };

        let out = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, mask, None)?;
        let out =
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, l, self.num_heads * self.head_dim])?;
        self.o_proj.forward(&out)
    }

    fn apply_lora(&mut self, prefix: &str, adapters: &mut HashMap<String, LoraAdapter>) -> usize {
        let mut applied = 0usize;
        for (name, proj) in [
            ("q_proj", &mut self.q_proj),
            ("k_proj", &mut self.k_proj),
            ("v_proj", &mut self.v_proj),
            ("o_proj", &mut self.o_proj),
        ] {
            if let Some(adapter) = adapters.remove(&format!("{prefix}.{name}")) {
                proj.set_lora(Some(adapter));
                applied += 1;
            }
        }
        applied
    }

    fn clear_lora(&mut self) {
        self.q_proj.set_lora(None);
        self.k_proj.set_lora(None);
        self.v_proj.set_lora(None);
        self.o_proj.set_lora(None);
    }
}

/// SwiGLU feed-forward block.
#[derive(Debug, Clone)]
struct Mlp {
    gate_proj: MaybeQuantizedLinear,
    up_proj: MaybeQuantizedLinear,
    down_proj: MaybeQuantizedLinear,
}

impl Mlp {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let gs = quant.map(|q| q.group_size);
        let bits = quant.map(|q| q.bits);

        let gate_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.gate_proj"),
            config.hidden_size,
            config.intermediate_size,
            false,
            gs,
            bits,
        )?;
        let up_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.up_proj"),
            config.hidden_size,
            config.intermediate_size,
            false,
            gs,
            bits,
        )?;
        let down_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.down_proj"),
            config.intermediate_size,
            config.hidden_size,
            false,
            gs,
            bits,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let gate = nn::silu(self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&gate.multiply(&up)?)
    }

    fn apply_lora(&mut self, prefix: &str, adapters: &mut HashMap<String, LoraAdapter>) -> usize {
        let mut applied = 0usize;
        for (name, proj) in [
            ("gate_proj", &mut self.gate_proj),
            ("up_proj", &mut self.up_proj),
            ("down_proj", &mut self.down_proj),
        ] {
            if let Some(adapter) = adapters.remove(&format!("{prefix}.{name}")) {
                proj.set_lora(Some(adapter));
                applied += 1;
            }
        }
        applied
    }

    fn clear_lora(&mut self) {
        self.gate_proj.set_lora(None);
        self.up_proj.set_lora(None);
        self.down_proj.set_lora(None);
    }
}

/// Single MiniCPM transformer decoder layer.
#[derive(Debug, Clone)]
struct MiniCpmDecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mup_scale: Option<f32>,
}

impl MiniCpmDecoderLayer {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let self_attn = Attention::load(weights, &format!("{prefix}.self_attn"), config, quant)?;
        let mlp = Mlp::load(weights, &format!("{prefix}.mlp"), config, quant)?;
        let input_layernorm = RmsNorm::load(
            weights,
            &format!("{prefix}.input_layernorm"),
            config.rms_norm_eps,
        )?;
        let post_attention_layernorm = RmsNorm::load(
            weights,
            &format!("{prefix}.post_attention_layernorm"),
            config.rms_norm_eps,
        )?;
        let mup_scale = if config.use_mup {
            Some(config.scale_depth / (config.num_hidden_layers as f32).sqrt())
        } else {
            None
        };

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            mup_scale,
        })
    }

    fn forward(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        is_causal: bool,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Array> {
        let normed = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&normed, rope, is_causal, cache)?;
        let x = match self.mup_scale {
            Some(s) => x.add(attn_out.multiply(Array::from_f32(s).as_dtype(attn_out.dtype())?)?)?,
            None => x.add(&attn_out)?,
        };

        let normed = self.post_attention_layernorm.forward(&x)?;
        let mlp_out = self.mlp.forward(&normed)?;
        let out = match self.mup_scale {
            Some(s) => x.add(mlp_out.multiply(Array::from_f32(s).as_dtype(mlp_out.dtype())?)?)?,
            None => x.add(&mlp_out)?,
        };
        Ok(out)
    }

    fn apply_lora(&mut self, prefix: &str, adapters: &mut HashMap<String, LoraAdapter>) -> usize {
        self.self_attn
            .apply_lora(&format!("{prefix}.self_attn"), adapters)
            + self.mlp.apply_lora(&format!("{prefix}.mlp"), adapters)
    }

    fn clear_lora(&mut self) {
        self.self_attn.clear_lora();
        self.mlp.clear_lora();
    }
}

/// MiniCPM-4 transformer stack reused across `base_lm`, `residual_lm`, `LocEnc`, and `LocDiT`.
#[derive(Debug, Clone)]
pub struct MiniCpmModel {
    embed_tokens: Option<MaybeQuantizedEmbedding>,
    layers: Vec<MiniCpmDecoderLayer>,
    norm: RmsNorm,
    rope: Option<MiniCpmLongRoPe>,
}

impl MiniCpmModel {
    /// Load a `MiniCpmModel` at `prefix` from `weights`.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let embed_tokens = if config.vocab_size > 0 {
            Some(MaybeQuantizedEmbedding::load(
                weights,
                &format!("{prefix}.embed_tokens"),
                config.vocab_size,
                config.hidden_size,
                quant.map(|q| q.group_size),
                quant.map(|q| q.bits),
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MiniCpmDecoderLayer::load(
                weights,
                &format!("{prefix}.layers.{i}"),
                config,
                quant,
            )?);
        }

        let norm = RmsNorm::load(weights, &format!("{prefix}.norm"), config.rms_norm_eps)?;
        let rope = if config.no_rope {
            None
        } else {
            Some(MiniCpmLongRoPe::load(
                weights,
                &format!("{prefix}.rope"),
                config,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rope,
        })
    }

    /// Number of transformer layers in this stack.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Create an empty KV cache matching this model's layer count.
    #[must_use]
    pub fn new_cache(&self) -> ModelKvCache {
        ModelKvCache::new(self.layers.len())
    }

    /// Look up token embeddings (requires `vocab_size > 0`).
    pub fn embed_tokens(&self, input_ids: &Array) -> Result<Array> {
        let embed = self.embed_tokens.as_ref().ok_or_else(|| {
            VoxCpmError::Config("embed_tokens called on vocab_size=0 model".into())
        })?;
        embed.forward(input_ids)
    }

    /// Run a forward pass over `inputs_embeds` of shape `(B, L, D)`.
    pub fn forward(
        &self,
        inputs_embeds: &Array,
        is_causal: bool,
        mut cache: Option<&mut ModelKvCache>,
    ) -> Result<Array> {
        let seq_len = usize::try_from(inputs_embeds.shape()[1])
            .map_err(|_| VoxCpmError::InvalidInput("negative sequence length".into()))?;
        let offset = cache.as_ref().map_or(0, |c| c.offset());

        let rope_pair = match &self.rope {
            Some(rope) => Some(rope.get_cos_sin(offset, seq_len)?),
            None => None,
        };
        let rope_ref = rope_pair.as_ref().map(|(c, s)| (c, s));

        let mut h = inputs_embeds.clone();
        for (idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().and_then(|c| c.layers.get_mut(idx));
            h = layer.forward(&h, rope_ref, is_causal, layer_cache)?;
        }

        self.norm.forward(&h)
    }

    /// Attach matching [`LoraAdapter`] entries keyed under `<prefix>.layers.<idx>.<subpath>`.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraAdapter>,
    ) -> usize {
        let mut applied = 0usize;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            applied += layer.apply_lora(&format!("{prefix}.layers.{idx}"), adapters);
        }
        applied
    }

    /// Remove all attached LoRA adapters from every layer in this stack.
    pub fn clear_lora(&mut self) {
        for layer in &mut self.layers {
            layer.clear_lora();
        }
    }
}
