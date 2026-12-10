# voxcpm-rs

纯 Rust 编写的 **Zero-MLX 原生 Apple Silicon Metal** 版 **VoxCPM2** 语音合成与声音克隆引擎：零 C++/MLX 运行时依赖、零外部 `mlx.metallib` 文件，AOT 编译内嵌 Metal 3 + Metal 4 NAX 着色器库；包含可直接被第三方 Rust 程序引入的核心库（`voxcpm-rs-core`），以及集成了本地命令行、实时播放、双语 Studio WebUI（`/`）、交互式 API 文档页（`/docs`）和流式 HTTP 服务于一体的统一 CLI（`voxcpm`）。

无需 Python 环境、无需外部 CDN，完全离线运行在 Apple Silicon Mac 上，输出 **48 kHz 原生高清人声**，并直接集成 **macOS 原生 Apple `AUNewTimePitch`（与 iMovie / Final Cut Pro 同源）** 实现自然顺滑的变速不变调（Preserve Pitch）。

---

## 核心特性

- **统一 safetensors 权重加载**：开箱支持 HuggingFace `mlx-community/VoxCPM2-8bit`（约 3.2 GB，默认推荐）、`4bit`（约 2.3 GB）、`bf16`（约 4.6 GB）以及自定义混合精度模型，自动逐层检测 `scales` / `biases` 动态分发量化或稠密矩阵计算。
- **5 种语音合成与克隆模式**：
  1. **Zero-Shot 零样本多语种 TTS**（中 / 英 / 30+ 语种自然混读）
  2. **Voice Design 自然语言声音设计**（内置 8 组双语预设，支持 `(instruct)text` 风格控制）
  3. **Quick Reference Clone 快速音色克隆**（5–15 秒音频即可模仿音色，无需逐字稿，可自由调语速与语气）
  4. **Ultimate Clone 高保真逐字稿续写克隆**（音频 + 精确逐字稿，最高音色与韵律还原度）
  5. **复用共享语音库**（`~/.voxcpm/voices`，WebUI 录制/上传保存的声音在 CLI 与第三方 Rust 程序中立即可用）
- **Apple iMovie 同款原生变速保调（`AUNewTimePitch`）**：调用 macOS `AudioToolbox.framework` 原生频峰相位锁定 + 群延迟瞬态保护引擎，支持 `0.5x–2.0x` 变速保调与 `-6..+6` 半音微调；取消保调时切换为 Apple 原生 `AUVarispeed`。
- **低延迟流式播放**：基于 AudioVAE V2 有状态流式解码，首音延迟（TTFA）低至 **~196 ms**；CLI 使用 `cpal` CoreAudio 实时输出，WebUI 使用 `AudioWorklet` 环形缓冲 + 硬件采样率自适应保护。
- **双语 WebUI + 内置 `/docs` 文档**：`GET /` 提供面向普通用户的三步式中文/英文语音工作台与声音克隆向导，`GET /docs` 提供交互式 API 文档、在线试调（Try It Live）与 Rust Crate / CLI 代码示例。

---

## 设计思路与架构原理

`voxcpm-rs` 围绕 **Apple Silicon 统一内存（Unified Memory）+ Metal GPU 异步计算图 + 零毛刺流式音频输出** 从零设计，整体推理流水线如下：

```mermaid
flowchart LR
    A["输入文本<br/>中/英/混读"] --> B["双语标点分段<br/>+ OpenBMB CJK 分词"]
    B --> C["MiniCPM-4 主干<br/>(Native Metal 3 / Metal 4 NAX)"]
    C --> D["LocDiT CFM 扩散<br/>FP32 Euler ODE + CFG-Zero*"]
    D --> E["AudioVAE V2 有状态流式解码<br/>48 kHz 原生 PCM"]
    E --> F["Apple AUNewTimePitch<br/>(iMovie 同款 Preserve Pitch)"]
    F --> G["CoreAudio / HTTP Stream / WAV"]
```

### 关键工程做法

1. **Zero-MLX 原生 Metal 3 / Metal 4 NAX AOT 引擎**
   - 独立 [`crates/metal-runtime`](crates/metal-runtime) (`voxcpm-metal-runtime`) 在编译期通过 Xcode `xcrun metal` 将手写 MSL 着色器分别 AOT 编译为通用 Metal 3 与 Apple M5+ Metal 4 NAX（`mpp::tensor_ops::matmul2d`）双 `.metallib` 并以 `include_bytes!` 静态内嵌到二进制中，彻底杜绝外部 `mlx.metallib` 版本错配问题，洁净编译仅约 **8 秒**。
   - 权重直接通过 `pread` 零拷贝载入 Apple Silicon 统一内存（`MTLStorageModeShared`），原生支持 `mlx-community/VoxCPM2-{8bit,4bit,bf16}` 的 MLX 仿射量化与稠密 BF16/FP32 权重。
2. **Pinned Metal Actor 线程模型 + 单 CommandBatch 零同步热路径**
   - `InferenceEngine` 将整个 `VoxCpm2Model` 固定在**唯一一条专用 OS 线程**中，对外通过有界 `tokio::sync::mpsc` 通道暴露完全 `Send + Sync + Clone` 的异步句柄，天然支持高并发 HTTP 请求排队与优雅停机。
   - 整个 Prefill 与每一步 6.25 Hz 音频 Patch 自回归（`base_lm` + `residual_lm` + `FSQ` + `LocDiT/CFM` + `LocEnc`）各封装为**单次 Metal `CommandBatch`**，配合预分配 `ScratchArena` 零堆分配缓冲池，消除高频 GPU/CPU 同步抖动。
3. **FP32 CFM Euler ODE 与 CFG-Zero\***
   - 扩散估计器在 BF16 权重下走 NAX 硬件张量加速运行，而 Euler ODE 积分状态 `current_x` 与 `st_star` 投影缩放全程保持 **FP32**，彻底消除多步迭代的 BF16 量化毛刺；当 `cfg == 1.0` 时自动走单分支快速路径。
4. **AudioVAE V2 纯 Metal 有状态流式解码 + 静音裁切**
   - 参考音编码为 16 kHz、生成解码为 48 kHz；基于深度可分离/转置 1D 卷积缓存（causal conv ring state）实现与整段批量解码数值等价（`max_err < 1e-4`）的逐块流式解码，并在段首尾施加 3 ms 余弦淡入淡出。参考音频默认经过能量 VAD 裁切（尾部静音 ≤ 200 ms），防止 Stop Head 拖尾产生噪声。
5. **Apple 原生 `AUNewTimePitch` 与最小化 FFI 安全隔离**
   - 变速保调不采用易产生粗糙感或发尖感的手写时域 WSOLA，而是直接封装 macOS 系统自带的 `AudioToolbox.framework` `AUNewTimePitch`（开启 `OfflineRender` 最高音质、`EnableSpectralCoherence` 频峰相位锁定、`EnableTransientPreservation` 瞬态保护）。
   - 所有 `unsafe` Metal / AudioToolbox FFI 严格隔离在 [`voxcpm-metal-runtime`](crates/metal-runtime) 与 [`voxcpm-au-timepitch`](crates/au-timepitch) 两个薄底层 crate 中，让 `voxcpm-rs-core` 和 `voxcpm-cli` 全程保持 **`#![forbid(unsafe_code)]`**。

### Workspace 模块划分

| Crate | 类型 | 职责 |
| --- | --- | --- |
| [`crates/metal-runtime`](crates/metal-runtime) (`voxcpm-metal-runtime`) | Library (Metal) | 原生 Apple Metal 3 / Metal 4 NAX AOT 运行时、统一内存 `ScratchArena`、直接 `pread` safetensors 加载器与全部计算内核 |
| [`crates/core`](crates/core) (`voxcpm-rs-core`) | Library | 纯安全 Rust 的 VoxCPM2 模型编排、AudioVAE V2、Tokenizer、分段器、内置预设、共享 `VoiceStore`、`InferenceEngine` Actor（`#![forbid(unsafe_code)]`） |
| [`crates/au-timepitch`](crates/au-timepitch) (`voxcpm-au-timepitch`) | Library (FFI) | macOS `AudioToolbox` `AUNewTimePitch` & `AUVarispeed` 的 RAII 安全流式封装 |
| [`apps/cli`](apps/cli) (`voxcpm-cli` → `voxcpm`) | Binary | 统一命令行工具（`speak` / `daemon` / `voice` / `presets` / `download` / `info`，支持自动路由到常驻后台服务）+ 内嵌 Studio WebUI 与流式 HTTP API（`voxcpm serve`） |

---

## 实测性能（Apple M5 Pro 64 GB，`VoxCPM2-8bit`，Zero-MLX Metal 4 NAX）

| 场景 | 首音延迟 (TTFA) | RTF (`耗时 / 音频时长`，`< 1.0` 快于实时) | 峰值 Metal 内存 | 外部运行时依赖 |
| --- | ---: | ---: | ---: | ---: |
| 批量合成（1.0x） | — | **~0.50**（~2.0× 实时） | **3.07 GB** | **无**（零 `mlx.metallib`） |
| 流式合成（1.0x，chunk=2） | **~196 ms** | **~0.50**（~2.0× 实时） | **3.07 GB** | **无**（零 `mlx.metallib`） |

---

## 快速开始

> **运行要求**：Apple Silicon Mac（M1/M2/M3/M4/M5），macOS，Rust 2024 edition（见 [`rust-toolchain.toml`](rust-toolchain.toml)）。首次运行会自动从 HuggingFace Hub 下载并缓存默认模型 `mlx-community/VoxCPM2-8bit`（约 3.2 GB）。

### 方式一：安装统一 CLI 并启动后台 Daemon 或前台 WebUI

只需安装 **一个** 二进制 `voxcpm`：

```bash
# 从 crates.io 安装（或本地 cargo install --path apps/cli）
cargo install voxcpm-cli

# 推荐：启动后台常驻守护进程（默认空闲 30 分钟自动卸载模型权重释放内存，服务保持在线，下次请求自动热重加载）
voxcpm daemon start                      # 等价于 --model 8bit --idle-timeout 30m
voxcpm daemon status                     # 查看 PID、模型驻留状态、空闲卸载倒计时、请求计数
voxcpm daemon logs -f                    # 实时查看后台日志 (~/.voxcpm/daemon.log)
voxcpm daemon restart -m 4bit            # 切换模型并重启
voxcpm daemon stop                       # 优雅停机（支持 --force）

# 或者前台运行内置 Studio WebUI + 交互式文档 + HTTP 流式服务（默认 http://127.0.0.1:8080）
voxcpm serve                             # 前台模式默认常驻不卸载，也支持 --idle-timeout 30m
# 本地源码开发可直接运行：make serve 或 make daemon-start
```

启动后浏览器访问：
- **语音工作台 & 声音克隆向导**：`http://127.0.0.1:8080/`
- **交互式 HTTP API / Rust Crate / CLI 文档与在线试调**：`http://127.0.0.1:8080/docs`

> **CLI 自动路由**：运行 `voxcpm speak` 时会自动探测本地已启动的 `voxcpm daemon` 或 `voxcpm serve`（通过 `~/.voxcpm/daemon.json` 与 `/health`），热复用模型与 `PromptCache`，无需每次冷加载权重；若未启动则自动退回单次本地直跑。也可通过 `--server http://host:8080`（或 `VOXCPM_SERVER`）强制指向指定/远程服务，或用 `--local` 强制本地直跑。

### 方式二：本地 CLI（`voxcpm`）

```bash
# 预下载 8-bit 模型（可选，不执行也会在首次 speak 时自动下载）
make download-8bit

# 1. 零样本中英混读 + 实时播放
cargo run --release --bin voxcpm -- speak \
  "你好！这是纯 Rust + 原生 Apple Metal 运行的 VoxCPM2 本地语音合成。" \
  --play -o out.wav

# 2. 使用内置声音预设 + 1.2 倍速保调（默认开启 Apple AUNewTimePitch）
cargo run --release --bin voxcpm -- presets
cargo run --release --bin voxcpm -- speak \
  "欢迎收听本期技术播客，1.2 倍速依然自然清晰。" \
  --preset podcast-male -s 1.2 --stream --play

# 3. 克隆并保存专属声音（与 WebUI 共用 ~/.voxcpm/voices）
cargo run --release --bin voxcpm -- voice save tyr \
  --prompt-audio sample.wav \
  --prompt-text "今天天气真不错，我正在录制一段清晰自然的声音样本。" \
  --description "Tyr"
cargo run --release --bin voxcpm -- voice list
cargo run --release --bin voxcpm -- speak "用我自己的声音朗读！" --voice tyr -s 1.2 --play

# 4. 一次性快速克隆（无需保存、无需逐字稿）
cargo run --release --bin voxcpm -- speak "快速音色克隆测试。" --ref-audio sample.wav -o cloned.wav

# 5. 从文件或标准输入读取长文本
cargo run --release --bin voxcpm -- speak --file article.txt --voice tyr -s 1.2 -o article.wav
```

> 安装到全局 PATH 后可直接敲 `voxcpm ...`（同时包含 `voxcpm serve`）：
> ```bash
> cargo install --path apps/cli
> ```

### 方式三：第三方 Rust 项目引入 `voxcpm-rs-core`

在你的 `Cargo.toml` 中添加依赖（发布到 crates.io 后可直接写版本号；本地开发可用 `path` 或 `git`）：

```toml
[dependencies]
voxcpm-rs-core = "0.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

#### 示例 1：批量合成 + 预设 + 1.2x Apple 原生保调

完整可运行代码见 [`crates/core/examples/basic_tts.rs`](crates/core/examples/basic_tts.rs)：

```rust
use voxcpm_rs_core::{
    DEFAULT_QUEUE_CAPACITY, InferenceEngine, SynthesisRequest,
    audio::write_wav_pcm16,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. 启动独占 Metal 线程的推理引擎（支持 "8bit" / "4bit" / "bf16" / 本地路径 / HF repo）
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine(); // 可自由 Clone 分发给多个异步任务

    // 2. 构造请求（内置预设 + 1.2x Apple AUNewTimePitch 保调）
    let req = SynthesisRequest::builder()
        .text("你好！这是从第三方 Rust 程序直接调用的 VoxCPM2 原生 Metal 引擎。")
        .speed(1.2)
        .preserve_pitch(true)
        .seed(42)
        .build()
        .with_preset("podcast-male")?;

    // 3. 合成 48 kHz mono f32 PCM 并写为 WAV
    let (pcm, stats) = engine.synthesize(req).await?;
    write_wav_pcm16("output.wav", &pcm, stats.sample_rate)?;

    handle.shutdown().await;
    Ok(())
}
```

#### 示例 2：低延迟流式合成 + 复用克隆声音库

完整可运行代码见 [`crates/core/examples/streaming_and_clone.rs`](crates/core/examples/streaming_and_clone.rs)：

```rust
use voxcpm_rs_core::{
    DEFAULT_QUEUE_CAPACITY, InferenceEngine, StreamEvent,
    SynthesisRequest, VoiceName, VoiceStore,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine();

    // 直接复用 WebUI 或 CLI 保存的克隆声音（~/.voxcpm/voices）
    let store = VoiceStore::open(VoiceStore::default_dir())?;
    let voice = VoiceName::parse("tyr")?;

    let req = SynthesisRequest::builder()
        .text("低延迟流式合成，实时收到 48 kHz PCM 音频块。")
        .speed(1.2)
        .build()
        .with_saved_voice(&store, &voice)?;

    let mut rx = engine.synthesize_stream(req, 16).await?;
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::Chunk(chunk) => {
                // chunk.samples: Vec<f32> (48 kHz mono)，可直接送往播放设备、WebRTC 或 HTTP 流
                eprintln!("chunk #{}: {} samples", chunk.chunk_index, chunk.samples.len());
            }
            StreamEvent::Done(stats) => {
                eprintln!("done: {:.2}s, RTF={:.3}", stats.audio_duration_secs, stats.rtf);
            }
            StreamEvent::Error(e) => return Err(e.into()),
        }
    }

    handle.shutdown().await;
    Ok(())
}
```

#### 示例 3：一次性从文件或内存 WAV 克隆（不落盘）

```rust
use voxcpm_rs_core::{SynthesisRequest, VoicePrompt};

// 从本地参考 WAV 快速克隆（自动开启 200ms VAD 静音裁切）
let prompt = VoicePrompt::from_ref_wav("reference.wav", true)?;
// 或高保真逐字稿续写克隆：
// let prompt = VoicePrompt::from_continuation_wav("prompt.wav", "原音频逐字稿。", true)?;

let req = SynthesisRequest::builder()
    .text("你好，这是直接传入参考音频进行的克隆合成。")
    .voice_prompt(prompt)
    .speed(1.2)
    .build();
```

---

## HTTP API 速查

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 双语 Studio WebUI（文字转语音 + 三步声音克隆向导） |
| `GET` | `/docs` | 双语交互式 API / Rust Crate / CLI 文档 + 在线试调 |
| `GET` | `/health` | 当前模型、采样率（`48000`）、版本、语音库路径 |
| `GET` | `/v1/presets` | 全部内置双语声音设计预设 |
| `POST` | `/v1/chunk-preview` | 预览长文本中英标点自动分段结果 |
| `GET` / `POST` | `/v1/voices` | 列出或保存克隆声音到 `~/.voxcpm/voices` |
| `GET` / `DELETE` | `/v1/voices/{name}` | 查看或删除指定克隆声音 |
| `GET` | `/v1/voices/{name}/audio/{ref\|prompt}` | 试听/下载已保存声音的参考音频 |
| `POST` | `/v1/tts` | 返回完整 48 kHz mono 16-bit WAV（响应头附带 `X-VoxCPM-RTF` / `TTFA` / 显存） |
| `POST` | `/v1/tts/stream` | 流式返回 `audio/pcm; rate=48000; channels=1; format=s16le` |

---

## 共享语音库目录结构

所有通过 WebUI、CLI 或 `VoiceStore` 保存的克隆声音默认存放在 `~/.voxcpm/voices/<voice_id>/`：

```text
~/.voxcpm/voices/
└── tyr/
    ├── profile.json   # 名称、描述、逐字稿、VAD 开关、时长等元数据
    ├── ref.wav        # 快速克隆参考音频（可选）
    └── prompt.wav     # 高保真逐字稿克隆音频（可选）
```

---

## 开发与质量检查

```bash
make build-release  # 构建全工作区 release 二进制
make serve          # 前台启动 WebUI + HTTP 服务 (http://127.0.0.1:8080)
make daemon-start   # 后台启动常驻 daemon（默认空闲 30m 自动卸载模型，下次请求自动重载）
make daemon-status  # 查看 daemon 运行状态与模型驻留/卸载倒计时
make daemon-logs    # 跟踪查看 daemon 日志
make daemon-stop    # 优雅停止 daemon
make fmt            # cargo +nightly fmt
make lint           # fmt check + clippy -D warnings
make test           # nextest + doc tests
make audit          # cargo audit + cargo deny check
make ci             # lint + test + audit
```

## 发布到 crates.io（拓扑顺序）

本工作区按依赖顺序发布以下 4 个 crate（Rust 1.90+ 可直接一条 `cargo publish --workspace` 自动按拓扑顺序发布）：

```bash
cargo publish -p voxcpm-metal-runtime
cargo publish -p voxcpm-au-timepitch
cargo publish -p voxcpm-rs-core
cargo publish -p voxcpm-cli
```

## License

MIT — 详见 [LICENSE.md](LICENSE.md)。
