//! Local Diffusion Transformer (`LocDiT` V2) and Conditional Flow Matching (`UnifiedCFM`) solver.

use std::{collections::HashMap, f32::consts::FRAC_PI_2};

use mlx_rs::{
    Array, Dtype, nn,
    ops::{self, indexing::TryIndexOp},
    random,
};

use crate::{
    config::{CfmConfig, LmConfig},
    error::{Result, VoxCpmError},
    model::{
        linear::{LoraAdapter, MaybeQuantizedLinear},
        minicpm::MiniCpmModel,
    },
};

/// Sinusoidal timestep embedding with precomputed inverse frequencies.
#[derive(Debug, Clone)]
struct SinusoidalPosEmb {
    freqs: Array,
}

impl SinusoidalPosEmb {
    fn new(dim: usize) -> Result<Self> {
        if !dim.is_multiple_of(2) || dim < 2 {
            return Err(VoxCpmError::Config(format!(
                "SinusoidalPosEmb dim must be even and >= 2, got {dim}"
            )));
        }
        let half_dim = dim / 2;
        let step = 10000.0_f32.ln() / ((half_dim - 1).max(1) as f32);
        let vals: Vec<f32> = (0..half_dim).map(|i| (-(i as f32) * step).exp()).collect();
        let freqs = Array::from_slice(&vals, &[1, half_dim as i32]);
        freqs.eval()?;
        Ok(Self { freqs })
    }

    fn forward(&self, t: &Array, scale: f32) -> Result<Array> {
        let t_col = t.as_dtype(Dtype::Float32)?.reshape(&[-1, 1])?;
        let scaled = t_col.multiply(Array::from_f32(scale))?;
        let args = scaled.multiply(&self.freqs)?;
        let sin = ops::sin(&args)?;
        let cos = ops::cos(&args)?;
        Ok(ops::concatenate(&[&sin, &cos], -1)?)
    }
}

/// Two-layer SiLU MLP for timestep and step-size conditioning.
#[derive(Debug, Clone)]
struct TimestepEmbedding {
    linear_1: MaybeQuantizedLinear,
    linear_2: MaybeQuantizedLinear,
}

impl TimestepEmbedding {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_channels: usize,
        embed_dim: usize,
    ) -> Result<Self> {
        let linear_1 = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.linear_1"),
            in_channels,
            embed_dim,
            true,
            None,
            None,
        )?;
        let linear_2 = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.linear_2"),
            embed_dim,
            embed_dim,
            true,
            None,
            None,
        )?;
        Ok(Self { linear_1, linear_2 })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = nn::silu(self.linear_1.forward(x)?)?;
        self.linear_2.forward(&h)
    }
}

/// VoxCPM2 Local Diffusion Transformer supporting multi-token `mu` conditioning.
#[derive(Debug, Clone)]
pub struct VoxCpmLocDiTV2 {
    in_proj: MaybeQuantizedLinear,
    cond_proj: MaybeQuantizedLinear,
    out_proj: MaybeQuantizedLinear,
    time_embeddings: SinusoidalPosEmb,
    time_mlp: TimestepEmbedding,
    delta_time_mlp: TimestepEmbedding,
    decoder: MiniCpmModel,
    hidden_size: i32,
}

impl VoxCpmLocDiTV2 {
    /// Load `feat_decoder.estimator` from `weights` at `prefix`.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &LmConfig,
        in_channels: usize,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let in_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.in_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
        )?;
        let cond_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.cond_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
        )?;
        let out_proj = MaybeQuantizedLinear::load(
            weights,
            &format!("{prefix}.out_proj"),
            hidden,
            in_channels,
            true,
            None,
            None,
        )?;
        let time_embeddings = SinusoidalPosEmb::new(hidden)?;
        let time_mlp =
            TimestepEmbedding::load(weights, &format!("{prefix}.time_mlp"), hidden, hidden)?;
        let delta_time_mlp =
            TimestepEmbedding::load(weights, &format!("{prefix}.delta_time_mlp"), hidden, hidden)?;
        let decoder = MiniCpmModel::load(weights, &format!("{prefix}.decoder"), config, None)?;

        Ok(Self {
            in_proj,
            cond_proj,
            out_proj,
            time_embeddings,
            time_mlp,
            delta_time_mlp,
            decoder,
            hidden_size: hidden as i32,
        })
    }

    /// Estimate velocity field for noisy latent `x` of shape `(N, C, T)`.
    ///
    /// - `mu`: `(N, 2 * hidden_size)` concatenated `[lm_to_dit, res_to_dit]` conditioning
    /// - `t`, `dt`: `(N,)` timestep and step-size tensors
    /// - `cond`: `(N, C, T_prefix)` previous patch latent conditioning
    pub fn forward(
        &self,
        x: &Array,
        mu: &Array,
        t: &Array,
        cond: &Array,
        dt: &Array,
    ) -> Result<Array> {
        // (N, C, T) -> (N, T, C) -> (N, T, H)
        let x_nlc = x.transpose_axes(&[0, 2, 1])?;
        let x_proj = self.in_proj.forward(&x_nlc)?;
        let dtype = x_proj.dtype();

        // (N, C, T') -> (N, T', C) -> (N, T', H)
        let cond_nlc = cond.transpose_axes(&[0, 2, 1])?;
        let cond_proj = self.cond_proj.forward(&cond_nlc)?;
        let prefix = cond_nlc.shape()[1];

        let t_emb = self.time_embeddings.forward(t, 1000.0)?.as_dtype(dtype)?;
        let t_emb = self.time_mlp.forward(&t_emb)?;

        let dt_emb = self.time_embeddings.forward(dt, 1000.0)?.as_dtype(dtype)?;
        let dt_emb = self.delta_time_mlp.forward(&dt_emb)?;

        let n = x_nlc.shape()[0];
        let t_comb = t_emb.add(&dt_emb)?.reshape(&[n, 1, self.hidden_size])?;

        // V2: mu is (N, 2 * H) -> (N, num_mu_tokens, H)
        let mu_tokens = mu.reshape(&[n, -1, self.hidden_size])?;
        let num_mu_tokens = mu_tokens.shape()[1];

        let hidden = ops::concatenate(&[&mu_tokens, &t_comb, &cond_proj, &x_proj], 1)?;
        let hidden = self.decoder.forward(&hidden, false, None)?;

        let start = num_mu_tokens + 1 + prefix;
        let hidden = hidden.try_index((.., start.., ..))?;
        let out = self.out_proj.forward(&hidden)?;
        Ok(out.transpose_axes(&[0, 2, 1])?)
    }

    /// Attach matching LoRA adapters keyed under `<prefix>.decoder.layers.*`.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraAdapter>,
    ) -> usize {
        self.decoder
            .apply_lora(&format!("{prefix}.decoder"), adapters)
    }

    /// Remove all attached LoRA adapters from the DiT transformer stack.
    pub fn clear_lora(&mut self) {
        self.decoder.clear_lora();
    }
}

/// Sampling hyperparameters for a single [`UnifiedCfm::sample`] call.
#[derive(Debug, Clone, Copy)]
pub struct CfmSampleOptions {
    /// Number of Euler ODE steps.
    pub n_timesteps: usize,
    /// Number of latent frames per patch.
    pub patch_size: usize,
    /// Initial Gaussian noise temperature.
    pub temperature: f32,
    /// Classifier-Free Guidance scale.
    pub cfg_value: f32,
    /// Whether to enable CFG-Zero* projection scaling and zero-init step.
    pub use_cfg_zero_star: bool,
}

/// Conditional Flow Matching ODE sampler wrapping `VoxCpmLocDiTV2`.
#[derive(Debug, Clone)]
pub struct UnifiedCfm {
    in_channels: i32,
    cfm_params: CfmConfig,
    estimator: VoxCpmLocDiTV2,
    mean_mode: bool,
}

impl UnifiedCfm {
    /// Construct a `UnifiedCfm` sampler around a loaded `VoxCpmLocDiTV2` estimator.
    #[must_use]
    pub fn new(
        in_channels: usize,
        cfm_params: CfmConfig,
        estimator: VoxCpmLocDiTV2,
        mean_mode: bool,
    ) -> Self {
        Self {
            in_channels: in_channels as i32,
            cfm_params,
            estimator,
            mean_mode,
        }
    }

    /// Default classifier-free guidance rate from model config.
    #[must_use]
    pub fn default_cfg_rate(&self) -> f32 {
        self.cfm_params.inference_cfg_rate
    }

    /// Attach matching LoRA adapters to the underlying `LocDiT` estimator.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraAdapter>,
    ) -> usize {
        self.estimator
            .apply_lora(&format!("{prefix}.estimator"), adapters)
    }

    /// Remove all attached LoRA adapters from the underlying `LocDiT` estimator.
    pub fn clear_lora(&mut self) {
        self.estimator.clear_lora();
    }

    /// Sample one continuous latent patch `(B, C, patch_size)` using Sway-scheduled Euler ODE.
    ///
    /// Executes all `n_timesteps` steps inside a single lazy MLX graph with zero GPU syncs.
    pub fn sample(&self, mu: &Array, cond: &Array, opts: CfmSampleOptions) -> Result<Array> {
        if opts.n_timesteps == 0 {
            return Err(VoxCpmError::InvalidInput(
                "inference_timesteps must be >= 1".into(),
            ));
        }

        let b = mu.shape()[0];
        let mut z = random::normal::<f32>(
            &[b, self.in_channels, opts.patch_size as i32],
            None,
            None,
            None,
        )?;
        if (opts.temperature - 1.0).abs() > 1e-6 {
            z = z.multiply(Array::from_f32(opts.temperature))?;
        }

        // Compute Sway-warped t_span on CPU (len = n_timesteps + 1, from 1.0 down to 0.0).
        let sway_coef = 1.0_f32;
        let t_span: Vec<f32> = (0..=opts.n_timesteps)
            .map(|i| {
                let lin = 1.0 - (i as f32) / (opts.n_timesteps as f32);
                lin + sway_coef * ((FRAC_PI_2 * lin).cos() - 1.0 + lin)
            })
            .collect();

        self.solve_euler(z, &t_span, mu, cond, opts.cfg_value, opts.use_cfg_zero_star)
    }

    fn solve_euler(
        &self,
        mut current_x: Array,
        t_span: &[f32],
        mu: &Array,
        cond: &Array,
        cfg_value: f32,
        use_cfg_zero_star: bool,
    ) -> Result<Array> {
        // Keep the transformer estimator in native model dtype (BF16) for full Metal throughput,
        // while integrating the Euler ODE state (`current_x`) and CFG-Zero* `st_star` in Float32
        // to eliminate 7-bit BF16 mantissa quantization grain across the denoising steps.
        let model_dtype = mu.dtype();
        let b = current_x.shape()[0];
        let zero_init_steps = if use_cfg_zero_star {
            ((t_span.len() as f32 * 0.04) as usize).max(1)
        } else {
            0
        };

        // Fast path for CFG-free distilled checkpoints (cfg_value == 1.0 and no CFG-Zero*).
        let single_branch = !use_cfg_zero_star && (cfg_value - 1.0).abs() < 1e-6;

        // Precompute constant conditioning tensors outside the Euler loop.
        let cond_typed = cond.as_dtype(model_dtype)?;
        let (mu_cfg, cond_cfg, zeros_dt_2b) = if single_branch {
            (None, None, None)
        } else {
            let mu_zero = ops::zeros::<f32>(mu.shape())?.as_dtype(model_dtype)?;
            let mu_in = ops::concatenate(&[mu, &mu_zero], 0)?;
            let cond_in = ops::concatenate(&[&cond_typed, &cond_typed], 0)?;
            let dt_zero = ops::zeros::<f32>(&[2 * b])?.as_dtype(model_dtype)?;
            (Some(mu_in), Some(cond_in), Some(dt_zero))
        };
        let zeros_dt_1b = ops::zeros::<f32>(&[b])?.as_dtype(model_dtype)?;
        let cfg_arr = Array::from_f32(cfg_value);
        let eps_arr = Array::from_f32(1e-8);

        let mut t = t_span[0];
        let mut dt = t_span[0] - t_span[1];

        for step in 1..t_span.len() {
            let dphi_dt = if use_cfg_zero_star && step <= zero_init_steps {
                None
            } else if single_branch {
                let x_model = current_x.as_dtype(model_dtype)?;
                let t_val = ops::full::<f32>(&[b], Array::from_f32(t))?.as_dtype(model_dtype)?;
                let dt_val = if self.mean_mode {
                    ops::full::<f32>(&[b], Array::from_f32(dt))?.as_dtype(model_dtype)?
                } else {
                    zeros_dt_1b.clone()
                };
                Some(
                    self.estimator
                        .forward(&x_model, mu, &t_val, &cond_typed, &dt_val)?
                        .as_dtype(Dtype::Float32)?,
                )
            } else {
                let x_model = current_x.as_dtype(model_dtype)?;
                let x_in = ops::concatenate(&[&x_model, &x_model], 0)?;
                let t_val =
                    ops::full::<f32>(&[2 * b], Array::from_f32(t))?.as_dtype(model_dtype)?;
                let dt_val = if self.mean_mode {
                    ops::full::<f32>(&[2 * b], Array::from_f32(dt))?.as_dtype(model_dtype)?
                } else {
                    zeros_dt_2b
                        .as_ref()
                        .ok_or_else(|| VoxCpmError::Config("missing zeros_dt_2b".into()))?
                        .clone()
                };
                let mu_in = mu_cfg
                    .as_ref()
                    .ok_or_else(|| VoxCpmError::Config("missing mu_cfg".into()))?;
                let cond_in = cond_cfg
                    .as_ref()
                    .ok_or_else(|| VoxCpmError::Config("missing cond_cfg".into()))?;

                let out = self
                    .estimator
                    .forward(&x_in, mu_in, &t_val, cond_in, &dt_val)?
                    .as_dtype(Dtype::Float32)?;

                let pos = out.try_index(..b)?;
                let neg = out.try_index(b..)?;

                let guided = if use_cfg_zero_star {
                    let pos_flat = pos.reshape(&[b, -1])?;
                    let neg_flat = neg.reshape(&[b, -1])?;
                    let dot = pos_flat.multiply(&neg_flat)?.sum_axis(1, true)?;
                    let sq_norm = neg_flat.square()?.sum_axis(1, true)?.add(&eps_arr)?;
                    let st_star = dot.divide(&sq_norm)?.reshape(&[b, 1, 1])?;
                    let neg_scaled = neg.multiply(&st_star)?;
                    neg_scaled.add(cfg_arr.multiply(pos.subtract(&neg_scaled)?)?)?
                } else {
                    neg.add(cfg_arr.multiply(pos.subtract(&neg)?)?)?
                };
                Some(guided)
            };

            if let Some(velocity) = dphi_dt {
                let dt_arr = Array::from_f32(dt);
                current_x = current_x.subtract(dt_arr.multiply(&velocity)?)?;
            }

            t -= dt;
            if step < t_span.len() - 1 {
                dt = t - t_span[step + 1];
            }
        }

        Ok(current_x)
    }
}
