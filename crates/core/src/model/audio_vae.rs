//! Asymmetric 16 kHz -> 48 kHz `AudioVAE` V2 (causal encoder & SR-conditioned causal decoder).

use std::collections::HashMap;

use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::TryIndexOp},
    random,
};

use crate::{
    config::AudioVaeConfig,
    error::{Result, VoxCpmError},
    model::linear::take_tensor,
};

/// Causal 1D convolution in MLX channel-last `(B, T, C)` layout.
#[derive(Debug, Clone)]
struct CausalConv1d {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
    dilation: i32,
    pad_val: i32,
    groups: i32,
}

impl CausalConv1d {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        stride: usize,
        dilation: usize,
        padding: usize,
        groups: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = if has_bias {
            Some(take_tensor(weights, &format!("{prefix}.bias"))?)
        } else {
            weights.remove(&format!("{prefix}.bias"))
        };
        Ok(Self {
            weight,
            bias,
            stride: stride as i32,
            dilation: dilation as i32,
            pad_val: padding as i32,
            groups: groups as i32,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut out = if self.pad_val > 0 {
            let widths = [(0, 0), (self.pad_val * 2, 0), (0, 0)];
            let x_pad = ops::pad(x, &widths[..], None, None)?;
            ops::conv1d(
                &x_pad,
                &self.weight,
                self.stride,
                0,
                self.dilation,
                self.groups,
            )?
        } else {
            ops::conv1d(x, &self.weight, self.stride, 0, self.dilation, self.groups)?
        };
        if let Some(bias) = &self.bias {
            out = out.add(bias)?;
        }
        Ok(out)
    }
}

/// Causal 1D transposed convolution in MLX channel-last `(B, T, C)` layout.
#[derive(Debug, Clone)]
struct CausalTransposeConv1d {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
    trim: i32,
}

impl CausalTransposeConv1d {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = weights.remove(&format!("{prefix}.bias"));
        let trim = (padding as i32) * 2 - (output_padding as i32);
        Ok(Self {
            weight,
            bias,
            stride: stride as i32,
            trim,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut y = ops::conv_transpose1d(x, &self.weight, self.stride, 0, 1, 0, 1)?;
        if let Some(bias) = &self.bias {
            y = y.add(bias)?;
        }
        if self.trim > 0 {
            let new_len = y.shape()[1] - self.trim;
            if new_len <= 0 {
                return Err(VoxCpmError::Audio(format!(
                    "CausalTransposeConv1d trim {} exceeds output length {}",
                    self.trim,
                    y.shape()[1]
                )));
            }
            y = y.try_index((.., ..new_len, ..))?;
        }
        Ok(y)
    }
}

/// Periodic Snake activation: `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2`.
#[derive(Debug, Clone)]
struct Snake1d {
    alpha: Array,
    inv_alpha: Array,
}

impl Snake1d {
    fn load(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let alpha = take_tensor(weights, &format!("{prefix}.alpha"))?;
        let eps = Array::from_f32(1e-9).as_dtype(alpha.dtype())?;
        let one = Array::from_f32(1.0).as_dtype(alpha.dtype())?;
        let inv_alpha = one.divide(alpha.add(&eps)?)?;
        inv_alpha.eval()?;
        Ok(Self { alpha, inv_alpha })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let s = ops::sin(self.alpha.multiply(x)?)?;
        let s2 = s.square()?;
        Ok(x.add(self.inv_alpha.multiply(&s2)?)?)
    }
}

/// Dilated causal residual unit (`Snake -> CausalConv(k=7) -> Snake -> CausalConv(k=1)`).
#[derive(Debug, Clone)]
struct CausalResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv1d,
    snake2: Snake1d,
    conv2: CausalConv1d,
}

impl CausalResidualUnit {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dilation: usize,
        kernel: usize,
        groups: usize,
    ) -> Result<Self> {
        let pad = ((kernel - 1) * dilation) / 2;
        let snake1 = Snake1d::load(weights, &format!("{prefix}.snake1"))?;
        let conv1 = CausalConv1d::load(
            weights,
            &format!("{prefix}.conv1"),
            1,
            dilation,
            pad,
            groups,
            true,
        )?;
        let snake2 = Snake1d::load(weights, &format!("{prefix}.snake2"))?;
        let conv2 = CausalConv1d::load(weights, &format!("{prefix}.conv2"), 1, 1, 0, 1, true)?;
        Ok(Self {
            snake1,
            conv1,
            snake2,
            conv2,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.snake1.forward(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.snake2.forward(&h)?;
        let h = self.conv2.forward(&h)?;
        Ok(x.add(&h)?)
    }
}

/// Single downsampling encoder stage.
#[derive(Debug, Clone)]
struct CausalEncoderBlock {
    res1: CausalResidualUnit,
    res2: CausalResidualUnit,
    res3: CausalResidualUnit,
    snake: Snake1d,
    conv: CausalConv1d,
}

impl CausalEncoderBlock {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        stride: usize,
        groups: usize,
    ) -> Result<Self> {
        let res1 = CausalResidualUnit::load(weights, &format!("{prefix}.res1"), 1, 7, groups)?;
        let res2 = CausalResidualUnit::load(weights, &format!("{prefix}.res2"), 3, 7, groups)?;
        let res3 = CausalResidualUnit::load(weights, &format!("{prefix}.res3"), 9, 7, groups)?;
        let snake = Snake1d::load(weights, &format!("{prefix}.snake"))?;
        let conv = CausalConv1d::load(
            weights,
            &format!("{prefix}.conv"),
            stride,
            1,
            stride.div_ceil(2),
            1,
            true,
        )?;
        Ok(Self {
            res1,
            res2,
            res3,
            snake,
            conv,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.res1.forward(x)?;
        let h = self.res2.forward(&h)?;
        let h = self.res3.forward(&h)?;
        let h = self.snake.forward(&h)?;
        self.conv.forward(&h)
    }
}

/// Causal 16 kHz waveform -> 25 Hz continuous latent encoder.
#[derive(Debug, Clone)]
struct CausalEncoder {
    conv_in: CausalConv1d,
    blocks: Vec<CausalEncoderBlock>,
    fc_mu: CausalConv1d,
}

impl CausalEncoder {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &AudioVaeConfig,
    ) -> Result<Self> {
        let conv_in = CausalConv1d::load(weights, &format!("{prefix}.conv_in"), 1, 1, 3, 1, true)?;
        let mut blocks = Vec::with_capacity(config.encoder_rates.len());
        let mut curr_dim = config.encoder_dim;
        for (i, &stride) in config.encoder_rates.iter().enumerate() {
            let next_dim = curr_dim * 2;
            let groups = if config.depthwise { next_dim / 2 } else { 1 };
            blocks.push(CausalEncoderBlock::load(
                weights,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
            )?);
            curr_dim = next_dim;
        }
        let fc_mu = CausalConv1d::load(weights, &format!("{prefix}.fc_mu"), 1, 1, 1, 1, true)?;
        Ok(Self {
            conv_in,
            blocks,
            fc_mu,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.conv_in.forward(x)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        self.fc_mu.forward(&h)
    }
}

/// Optional stochastic noise injection layer inside decoder blocks.
#[derive(Debug, Clone)]
struct NoiseBlock {
    linear: CausalConv1d,
}

impl NoiseBlock {
    fn load(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let linear = CausalConv1d::load(weights, &format!("{prefix}.linear"), 1, 1, 0, 1, false)?;
        Ok(Self { linear })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let noise = random::normal::<f32>(&[shape[0], shape[1], 1], None, None, None)?
            .as_dtype(x.dtype())?;
        let h = self.linear.forward(x)?;
        Ok(x.add(noise.multiply(&h)?)?)
    }
}

/// Single upsampling decoder stage.
#[derive(Debug, Clone)]
struct CausalDecoderBlock {
    snake: Snake1d,
    conv_t: CausalTransposeConv1d,
    noise: Option<NoiseBlock>,
    res1: CausalResidualUnit,
    res2: CausalResidualUnit,
    res3: CausalResidualUnit,
}

impl CausalDecoderBlock {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        stride: usize,
        groups: usize,
        use_noise_block: bool,
    ) -> Result<Self> {
        let snake = Snake1d::load(weights, &format!("{prefix}.snake"))?;
        let conv_t = CausalTransposeConv1d::load(
            weights,
            &format!("{prefix}.conv_t"),
            stride,
            stride.div_ceil(2),
            stride % 2,
        )?;
        let noise = if use_noise_block {
            Some(NoiseBlock::load(weights, &format!("{prefix}.noise"))?)
        } else {
            None
        };
        let res1 = CausalResidualUnit::load(weights, &format!("{prefix}.res1"), 1, 7, groups)?;
        let res2 = CausalResidualUnit::load(weights, &format!("{prefix}.res2"), 3, 7, groups)?;
        let res3 = CausalResidualUnit::load(weights, &format!("{prefix}.res3"), 9, 7, groups)?;
        Ok(Self {
            snake,
            conv_t,
            noise,
            res1,
            res2,
            res3,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.snake.forward(x)?;
        h = self.conv_t.forward(&h)?;
        if let Some(noise) = &self.noise {
            h = noise.forward(&h)?;
        }
        h = self.res1.forward(&h)?;
        h = self.res2.forward(&h)?;
        self.res3.forward(&h)
    }
}

/// Sample-rate conditioning layer (FiLM scale + bias per decoder block).
#[derive(Debug, Clone)]
struct SampleRateConditionLayer {
    kind: SrCondKind,
    out_layer: Option<(Snake1d, CausalConv1d)>,
}

#[derive(Debug, Clone)]
enum SrCondKind {
    ScaleBias {
        scale_embed: Array,
        bias_embed: Array,
    },
    Add {
        cond_embed: Array,
    },
    Concat {
        cond_embed: Array,
    },
}

impl SampleRateConditionLayer {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cond_type: &str,
        out_layer: bool,
    ) -> Result<Self> {
        let kind = match cond_type {
            "scale_bias" | "scale_bias_init" => {
                let scale_embed = take_tensor(weights, &format!("{prefix}.scale_embed.weight"))?;
                let bias_embed = take_tensor(weights, &format!("{prefix}.bias_embed.weight"))?;
                SrCondKind::ScaleBias {
                    scale_embed,
                    bias_embed,
                }
            }
            "add" => {
                let cond_embed = take_tensor(weights, &format!("{prefix}.cond_embed.weight"))?;
                SrCondKind::Add { cond_embed }
            }
            "concat" => {
                let cond_embed = take_tensor(weights, &format!("{prefix}.cond_embed.weight"))?;
                SrCondKind::Concat { cond_embed }
            }
            other => {
                return Err(VoxCpmError::Config(format!(
                    "unsupported AudioVAE cond_type: {other}"
                )));
            }
        };

        let out_layer = if out_layer {
            let snake = Snake1d::load(weights, &format!("{prefix}.out_snake"))?;
            let conv =
                CausalConv1d::load(weights, &format!("{prefix}.out_conv"), 1, 1, 0, 1, true)?;
            Some((snake, conv))
        } else {
            None
        };

        Ok(Self { kind, out_layer })
    }

    fn forward(&self, x: &Array, sr_idx: i32) -> Result<Array> {
        let mut h = match &self.kind {
            SrCondKind::ScaleBias {
                scale_embed,
                bias_embed,
            } => {
                let scale = scale_embed.try_index(sr_idx)?.reshape(&[1, 1, -1])?;
                let bias = bias_embed.try_index(sr_idx)?.reshape(&[1, 1, -1])?;
                x.multiply(&scale)?.add(&bias)?
            }
            SrCondKind::Add { cond_embed } => {
                let cond = cond_embed.try_index(sr_idx)?.reshape(&[1, 1, -1])?;
                x.add(&cond)?
            }
            SrCondKind::Concat { cond_embed } => {
                let cond = cond_embed.try_index(sr_idx)?.reshape(&[1, 1, -1])?;
                let cond =
                    ops::broadcast_to(&cond, &[x.shape()[0], x.shape()[1], cond.shape()[2]])?;
                ops::concatenate(&[x, &cond], -1)?
            }
        };

        if let Some((snake, conv)) = &self.out_layer {
            h = snake.forward(&h)?;
            h = conv.forward(&h)?;
        }
        Ok(h)
    }
}

/// Depthwise-separable or standard `conv_in` front-end of `CausalDecoder`.
#[derive(Debug, Clone)]
enum DecoderConvIn {
    Depthwise { dw: CausalConv1d, pw: CausalConv1d },
    Dense(CausalConv1d),
}

impl DecoderConvIn {
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Depthwise { dw, pw } => pw.forward(&dw.forward(x)?),
            Self::Dense(conv) => conv.forward(x),
        }
    }
}

/// Causal 25 Hz continuous latent -> 48 kHz waveform decoder with sample-rate conditioning.
#[derive(Debug, Clone)]
struct CausalDecoder {
    conv_in: DecoderConvIn,
    blocks: Vec<CausalDecoderBlock>,
    sr_cond_layers: Vec<SampleRateConditionLayer>,
    sr_boundaries: Option<Vec<i32>>,
    snake_out: Snake1d,
    conv_out: CausalConv1d,
}

impl CausalDecoder {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &AudioVaeConfig,
    ) -> Result<Self> {
        let conv_in = if config.depthwise {
            let dw = CausalConv1d::load(
                weights,
                &format!("{prefix}.conv_in.layers.0"),
                1,
                1,
                3,
                config.latent_dim,
                true,
            )?;
            let pw = CausalConv1d::load(
                weights,
                &format!("{prefix}.conv_in.layers.1"),
                1,
                1,
                0,
                1,
                true,
            )?;
            DecoderConvIn::Depthwise { dw, pw }
        } else {
            let conv = CausalConv1d::load(weights, &format!("{prefix}.conv_in"), 1, 1, 3, 1, true)?;
            DecoderConvIn::Dense(conv)
        };

        let mut blocks = Vec::with_capacity(config.decoder_rates.len());
        for (i, &stride) in config.decoder_rates.iter().enumerate() {
            let output_dim = config.decoder_dim >> (i + 1);
            let groups = if config.depthwise { output_dim } else { 1 };
            blocks.push(CausalDecoderBlock::load(
                weights,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
                config.use_noise_block,
            )?);
        }

        // Consume optional `_sr_boundaries` buffer tensor if present in safetensors.
        let sr_boundaries = match weights.remove(&format!("{prefix}._sr_boundaries")) {
            Some(buf) => {
                let buf_i32 = buf.as_dtype(Dtype::Int32)?;
                buf_i32.eval()?;
                Some(buf_i32.as_slice::<i32>().to_vec())
            }
            None => config.sr_bin_boundaries.clone(),
        };

        let mut sr_cond_layers = Vec::new();
        if sr_boundaries.is_some() {
            for i in 0..blocks.len() {
                sr_cond_layers.push(SampleRateConditionLayer::load(
                    weights,
                    &format!("{prefix}.sr_cond_layers.{i}"),
                    &config.cond_type,
                    config.cond_out_layer,
                )?);
            }
        }

        let snake_out = Snake1d::load(weights, &format!("{prefix}.snake_out"))?;
        let conv_out =
            CausalConv1d::load(weights, &format!("{prefix}.conv_out"), 1, 1, 3, 1, true)?;

        Ok(Self {
            conv_in,
            blocks,
            sr_cond_layers,
            sr_boundaries,
            snake_out,
            conv_out,
        })
    }

    fn sr_bucket_idx(&self, sample_rate: i32) -> i32 {
        match &self.sr_boundaries {
            Some(bounds) => bounds.iter().filter(|&&b| sample_rate >= b).count() as i32,
            None => 0,
        }
    }

    fn forward(&self, x: &Array, sample_rate: i32) -> Result<Array> {
        let mut h = self.conv_in.forward(x)?;
        if !self.sr_cond_layers.is_empty() {
            let sr_idx = self.sr_bucket_idx(sample_rate);
            for (block, cond) in self.blocks.iter().zip(self.sr_cond_layers.iter()) {
                h = cond.forward(&h, sr_idx)?;
                h = block.forward(&h)?;
            }
        } else {
            for block in &self.blocks {
                h = block.forward(&h)?;
            }
        }
        h = self.snake_out.forward(&h)?;
        h = self.conv_out.forward(&h)?;
        Ok(ops::tanh(&h)?)
    }
}

/// Complete VoxCPM2 `AudioVAE` V2 codec (16 kHz encoder, 48 kHz decoder).
#[derive(Debug, Clone)]
pub struct AudioVae {
    encoder: CausalEncoder,
    decoder: CausalDecoder,
    /// Encoder hop length in 16 kHz samples (640).
    pub encode_chunk_size: usize,
    /// Decoder hop length in 48 kHz samples (1920).
    pub decode_chunk_size: usize,
    /// Continuous latent dimension (64).
    pub latent_dim: usize,
    /// Encoder input sample rate (16 000 Hz).
    pub encode_sample_rate: u32,
    /// Decoder output sample rate (48 000 Hz).
    pub out_sample_rate: u32,
}

impl AudioVae {
    /// Load `audio_vae` from pre-converted MLX safetensors weights.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        config: &AudioVaeConfig,
    ) -> Result<Self> {
        let encoder = CausalEncoder::load(weights, &format!("{prefix}.encoder"), config)?;
        let decoder = CausalDecoder::load(weights, &format!("{prefix}.decoder"), config)?;
        Ok(Self {
            encoder,
            decoder,
            encode_chunk_size: config.encode_hop_length(),
            decode_chunk_size: config.decode_hop_length(),
            latent_dim: config.latent_dim,
            encode_sample_rate: config.sample_rate,
            out_sample_rate: config.out_sample_rate,
        })
    }

    /// Encode a 16 kHz mono f32 waveform `(1, T, 1)` into latent frames `(1, T', latent_dim)`.
    pub fn encode(&self, audio_nlc: &Array) -> Result<Array> {
        let length = usize::try_from(audio_nlc.shape()[1])
            .map_err(|_| VoxCpmError::Audio("negative audio length".into()))?;
        let pad_to = self.encode_chunk_size;
        let rem = length % pad_to;
        let padded = if rem != 0 {
            let right_pad = (pad_to - rem) as i32;
            let widths = [(0, 0), (0, right_pad), (0, 0)];
            ops::pad(audio_nlc, &widths[..], None, None)?
        } else {
            audio_nlc.clone()
        };
        self.encoder.forward(&padded)
    }

    /// Decode latent frames `z` of shape `(B, T_frames, latent_dim)` into waveform `(B,
    /// T_samples)`.
    pub fn decode(&self, z: &Array) -> Result<Array> {
        let z_f32 = z.as_dtype(Dtype::Float32)?;
        let out = self.decoder.forward(&z_f32, self.out_sample_rate as i32)?;
        Ok(out.squeeze_axes(&[-1])?)
    }
}
