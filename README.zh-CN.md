# voxcpm-rs

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="https://tyrchen.github.io/voxcpm-rs/">项目官网与基准对比</a> ·
  <a href="https://github.com/tyrchen/voxcpm-rs/releases">macOS 预编译发行版</a>
</p>

纯 Rust 编写的 **Zero-MLX 原生 Apple Silicon Metal** 版 **VoxCPM2** 语音合成与声音克隆引擎。

整个程序编译为**单个 22 MB 原生 macOS 可执行文件**（发行压缩包仅 **8.1 MB**），编译期 AOT 生成并静态内嵌 **Metal 3 + Metal 4 NAX** 双着色器库（`240 KiB`）——**无需 Python、无需 PyTorch、无需 C++ MLX 运行时、零外部 `mlx.metallib` 文件**。开箱输出 **48 kHz 录音棚级高清人声**，流式首音延迟（TTFA）低至 **~196–220 ms**，吞吐达 **~2.0× 实时速度**（`RTF 0.48–0.52`），并直接集成 **macOS 原生 Apple `AUNewTimePitch`**（与 iMovie / Final Cut Pro 同源变速保调引擎）。

一体化包含：
- 可直接嵌入第三方 Rust 项目的核心库（`voxcpm-rs-core`，`#![forbid(unsafe_code)]`）
- 支持 CoreAudio 实时播放的统一 CLI（`voxcpm`）
- 自动路由、空闲自动卸载内存的后台守护进程（`voxcpm daemon`）
- 内置双语 Studio WebUI（`/`）、交互式 API 文档页（`/docs`）与流式 HTTP 服务（`voxcpm serve`）

---

## 为什么选择 `voxcpm-rs`？（对比 Python 版 VoxCPM2）

在 Apple Silicon Mac 上运行官方 Python 版 `openbmb/VoxCPM2` 需要配置 Python 3.10–3.12 环境与数 GB PyTorch 依赖，且因 PyTorch MPS 不支持 `torch.compile` 必须关闭优化（`optimize=False`），Python 逐算子调度带来显著延迟与高内存占用。`voxcpm-rs` 彻底去掉 Python/C++ 运行时栈，直连 Apple Metal GPU 与统一内存。

| 对比维度 | `voxcpm-rs`（Rust + 原生 Metal 3/4 NAX） | 官方 Python `voxcpm`（PyTorch MPS） | Python `mlx-audio`（`VoxCPM2-8bit`） | 旧版 `voxcpm-rs`（Rust + `mlx-rs`） |
| --- | --- | --- | --- | --- |
| **运行时依赖** | **零外部依赖**（仅链接 macOS 系统框架） | Python 3.10–3.12 + PyTorch + torchaudio（约 4+ GB 环境） | Python + MLX C++ 运行时 + `mlx.metallib` | `mlx-sys` CMake/C++ + 外部 `183–226 MB` `mlx.metallib` |
| **分发体积** | **8.1 MB** 压缩包（**22 MB** 单文件，内嵌 `240 KiB` `.metallib`） | 数 GB 虚拟环境 | 数百 MB Python/MLX 环境 | ~25 MB 二进制 + 外部 `183–226 MB` `.metallib` |
| **冷启动加载** | **~320–540 ms**（`pread` 零拷贝载入统一内存） | 数秒（Python 导入 + MPS JIT 预热） | ~1–3 秒（Python 导入 + 惰性建图） | ~85–140 ms（需配套外部 metallib） |
| **流式首音延迟 (TTFA)** | **~196–220 ms**（零样本）/ **~460–980 ms**（冷克隆） | 较高（Eager 逐算子 MPS 调度，无 `torch.compile`） | ~400–800 ms | ~220–400 ms |
| **实时率 RTF** *(越低越快)* | **0.48–0.52**（M5 Pro `8bit` 约 **2.0× 实时**） | Mac MPS 普遍慢于实时（`optimize=False`） | ~1.18（`8bit` 约 `0.85×` 实时，`bf16` 约 `0.48×`）\* | ~0.35–0.40（M5 Pro `8bit`） |
| **峰值统一内存** | **~3.1–3.3 GB**（`VoxCPM2-8bit`） | **6–8+ GB**（BF16 权重 + PyTorch 内存池） | ~3.5–4.5 GB（`8bit`） | 3.87–5.7 GB（`8bit`） |
| **全量编译耗时** | **~8–32 秒**（纯 Rust + `xcrun metal` AOT） | — | — | ~3 分 38 秒（C++ MLX 编译） |
| **变速不变调** | 内置 **Apple `AUNewTimePitch`**（`0.5x–2.0x`） | 无内置 | 无内置 | Apple `AUNewTimePitch` |
| **交互与集成** | Studio WebUI + `/docs` + 自动路由 Daemon + Rust Crate | CLI / Python API | CLI / Python API | Studio WebUI + Daemon |

*\*说明：官方 OpenBMB Python 基准在 NVIDIA RTX 4090（CUDA + `torch.compile`）可达 `RTF ~0.30`，而在 Apple Silicon MPS 上必须禁用 `torch.compile`；`mlx-community/VoxCPM2-8bit` 卡片给出 Python `mlx-audio` 速度为 `8bit ~0.85×` 实时（`RTF ~1.18`）、`bf16 ~0.48×` 实时。`voxcpm-rs` 数据均实测于 Apple M5 Pro（64 GB）+ `mlx-community/VoxCPM2-8bit`。*

---

## 核心特性

- **统一 safetensors 权重加载**：开箱支持 `mlx-community/VoxCPM2-8bit`（约 3.2 GB，默认推荐）、`4bit`（约 2.3 GB）、`bf16`（约 4.6 GB）以及自定义混合精度模型，通过直接 `pread` 零拷贝载入 `MTLStorageModeShared` 统一内存。
- **5 种语音合成与克隆模式**：
  1. **Zero-Shot 零样本多语种 TTS**（中 / 英 / 30+ 语种自然混读）
  2. **Voice Design 自然语言声音设计**（内置 8 组双语预设，支持 `(instruct)text` 风格控制）
  3. **Quick Reference Clone 快速音色克隆**（5–15 秒音频即可模仿音色，无需逐字稿，可自由调语速与语气）
  4. **Ultimate Clone 高保真逐字稿续写克隆**（音频 + 精确逐字稿，最高音色与韵律还原度）
  5. **共享语音库**（`~/.voxcpm/voices`，WebUI、CLI、Daemon 与第三方 Rust 程序即时共用）
- **Apple iMovie 同款原生变速保调（`AUNewTimePitch`）**：调用 macOS `AudioToolbox.framework` 原生频峰相位锁定 + 瞬态保护引擎，支持 `0.5x–2.0x` 变速保调与 `-6..+6` 半音微调。
- **极低延迟流式播放**：基于纯 Metal AudioVAE V2 有状态流式解码（与批量解码误差 `< 1e-4`），首音延迟低至 **~196–220 ms**，直通 CoreAudio、HTTP PCM 流与浏览器 `AudioWorklet`。
- **运行时 LoRA 热插拔**：支持在运行中加载、维度校验并卸载 OpenBMB VoxCPM2 LoRA 权重。

---

## 架构原理

### 系统总架构

![voxcpm-rs 系统总架构](docs/diagrams/architecture.svg)

<p align="center">
  <em>可编辑源文件：<a href="docs/diagrams/architecture.excalidraw">architecture.excalidraw</a></em>
</p>

### 6.25 Hz 推理循环与原生 Metal 内存布局

![VoxCPM2 6.25 Hz 推理循环与原生 Metal 内存布局](docs/diagrams/inference-memory.svg)

<p align="center">
  <em>可编辑源文件：<a href="docs/diagrams/inference-memory.excalidraw">inference-memory.excalidraw</a></em>
</p>

### 关键工程实践

1. **Zero-MLX 三档 AOT Metal 2.4 / 3.1 / 4 NAX 统一引擎（`voxcpm-metal-runtime`）**
   - `build.rs` 在编译期调用 Xcode `xcrun metal` 并显式指定 `-mmacos-version-min` 部署目标，将三档 `.metallib` 静态内嵌进**单个通用 Apple Silicon 二进制**：
     - **Metal 4.0 NAX**（`macOS 26.0+`，M5+）：`mpp::tensor_ops::matmul2d` 32×32×32 硬件张量加速。
     - **Metal 3.1**（`macOS 14.0+`，M1–M5）：原生硬件 `bfloat` + 32×32×32 分块 `simdgroup_float8x8` 硬件矩阵乘加速。
     - **Metal 2.4 兼容档**（`macOS 12.0+`，M1–M5）：IEEE-754 RNE 软件 BF16 + 32×32×32 分块 `simdgroup_float8x8` 硬件矩阵乘加速。
   - 运行时自动匹配当前机器与系统的最高性能档位，兼顾 M5 极致性能与 M1–M4 及旧版 macOS 兼容性，彻底杜绝外部 `mlx.metallib` 或部署目标不匹配问题。
2. **单 `CommandBatch` 热路径 + 零分配 `ScratchArena`**
   - 完整 Prefill 以及每步 6.25 Hz 自回归 Patch（`LocDiT/CFM` + `stop_head` + `LocEnc` + `base_lm` + `FSQ` + `residual_lm`）均编码进**单次 Metal `CommandBatch`**，配合预分配 `ScratchArena` 复用缓冲，避免频繁 GPU/CPU 同步抖动。
3. **严格安全边界（`#![forbid(unsafe_code)]`）**
   - 所有 Metal 与 AudioToolbox `unsafe` FFI 均隔离在 `voxcpm-metal-runtime` 与 `voxcpm-au-timepitch` 两个独立薄底层 crate 中，保证 `voxcpm-rs-core` 和 `voxcpm-cli` 全程 **100% 安全 Rust**。
4. **Pinned Metal Actor 线程模型**
   - `InferenceEngine` 将 `VoxCpm2Model` 固定在唯一专用 OS 线程中，对外通过有界 `tokio::sync::mpsc` 通道提供 `Send + Sync + Clone` 异步接口，支持高并发排队、优雅停机与空闲自动卸载模型（`--idle-timeout 30m`）。

### Workspace 模块划分

| Crate | 类型 | 职责 |
| --- | --- | --- |
| [`crates/metal-runtime`](crates/metal-runtime) (`voxcpm-metal-runtime`) | Library | 原生 Apple Metal 3 / Metal 4 NAX AOT 运行时、统一内存 `ScratchArena`、直接 `pread` safetensors 加载器与全部计算内核 |
| [`crates/core`](crates/core) (`voxcpm-rs-core`) | Library | 纯安全 Rust 的 VoxCPM2 模型编排、AudioVAE V2、Tokenizer、分段器、内置预设、共享 `VoiceStore`、`InferenceEngine` Actor（`#![forbid(unsafe_code)]`） |
| [`crates/au-timepitch`](crates/au-timepitch) (`voxcpm-au-timepitch`) | Library | macOS `AudioToolbox` `AUNewTimePitch`、`AUVarispeed` 与 `DefaultOutput` 实时播放的 RAII 安全封装 |
| [`apps/cli`](apps/cli) (`voxcpm-cli` → `voxcpm`) | Binary | 统一命令行工具（`speak` / `daemon` / `voice` / `presets` / `download` / `info`）+ 内嵌 Studio WebUI 与流式 HTTP API（`voxcpm serve`） |

---

## 实测性能（Apple M5 Pro 64 GB，`VoxCPM2-8bit`）

| 场景 | 模型加载 | 首音延迟 (TTFA) | RTF *(耗时 / 音频时长，`< 1.0` 快于实时)* | 峰值 Metal 内存 |
| --- | ---: | ---: | ---: | ---: |
| 批量合成（零样本，1.0x） | ~320–530 ms | — | **0.48–0.52**（~2.0× 实时） | **3.29 GB** |
| 流式合成（零样本，1.0x，chunk=2） | ~320 ms | **196–221 ms** | **0.50–0.52**（~2.0× 实时） | **3.30 GB** |
| 高保真续写克隆（`tyr_studio_podcast`，热缓存批量） | 已缓存 | — | **0.618** | **3.31 GB** |
| 高保真续写克隆（`tyr_studio_podcast`，冷编码流式） | 已缓存 | **~980 ms** | **0.707** | **3.31 GB** |

---

## 快速开始

> **运行要求**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5），**macOS 12.0+（Monterey 至 Tahoe/27+）**——单个通用二进制在运行时自动选择 Metal 4 NAX（M5 / macOS 26+）、Metal 3.1 `simdgroup_matrix`（macOS 14+）或 Metal 2.4 `simdgroup_matrix` 兼容档（macOS 12–13）。首次运行会自动从 HuggingFace Hub 下载并缓存默认模型 `mlx-community/VoxCPM2-8bit`（约 3.2 GB）。

### 方式一：一行命令安装（推荐）

自动拉取最新已签名的 macOS Apple Silicon 通用二进制，并自动校验 SHA-256 与 Apple Developer ID 签名（支持 M1–M5，macOS 12.0+）：

```bash
curl -fsSL https://tyrchen.github.io/voxcpm-rs/install.sh | sh

# 查看 Metal GPU 与当前自动启用的着色器档位
voxcpm info
```

支持环境变量：`VOXCPM_VERSION=v0.3.1`（指定版本）、`VOXCPM_INSTALL_DIR=~/.local/bin`（自定义安装目录）。也可前往 [GitHub Releases](https://github.com/tyrchen/voxcpm-rs/releases) 或 [项目官网 Releases 专区](https://tyrchen.github.io/voxcpm-rs/#releases) 手动下载。

### 方式二：通过 Cargo 安装

```bash
# 从 crates.io 安装（或本地源码 cargo install --path apps/cli --locked）
cargo install voxcpm-cli
```

### 启动后台 Daemon 或 Studio WebUI

```bash
# 推荐：后台常驻守护进程（默认空闲 30 分钟自动卸载模型释放内存，下次请求自动重载）
voxcpm daemon start                      # 等价于 --model 8bit --idle-timeout 30m
voxcpm daemon status                     # 查看 PID、Metal 驻留状态、空闲倒计时、请求计数
voxcpm daemon logs -f                    # 实时查看后台日志 (~/.voxcpm/daemon.log)
voxcpm daemon restart -m 4bit            # 切换模型并重启
voxcpm daemon stop                       # 优雅停机

# 或前台运行内置 Studio WebUI + 交互式文档 + HTTP 流式服务（http://127.0.0.1:8080）
voxcpm serve
```

浏览器访问：
- **语音工作台 & 声音克隆向导**：`http://127.0.0.1:8080/`
- **交互式 API / Rust Crate / CLI 文档**：`http://127.0.0.1:8080/docs`

### 命令行使用示例

```bash
# 1. 零样本中英混读 + 流式实时播放（检测到本地 daemon 时自动热复用）
voxcpm speak "你好！这是纯 Rust + 原生 Apple Metal 运行的 VoxCPM2 本地语音合成。" --stream --play -o out.wav

# 2. 使用内置预设 + 1.2 倍速保调（Apple AUNewTimePitch）
voxcpm presets
voxcpm speak "欢迎收听本期技术播客，1.2 倍速依然自然清晰。" --preset podcast-male -s 1.2 --stream --play

# 3. 克隆并保存专属声音到 ~/.voxcpm/voices（WebUI 与第三方 Rust 程序立即可用）
voxcpm voice save tyr \
  --prompt-audio sample.wav \
  --prompt-text "今天天气真不错，我正在录制一段清晰自然的声音样本。" \
  --description "Tyr"
voxcpm speak "用我自己的声音朗读！" --voice tyr -s 1.2 --stream --play

# 4. 一次性快速参考克隆（无需逐字稿）
voxcpm speak "快速音色克隆测试。" --ref-audio sample.wav -o cloned.wav
```

### 第三方 Rust 项目引入 `voxcpm-rs-core`

```toml
[dependencies]
voxcpm-rs-core = "0.3"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

```rust
use voxcpm_rs_core::{
    DEFAULT_QUEUE_CAPACITY, InferenceEngine, SynthesisRequest, audio::write_wav_pcm16,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. 启动独占 Metal 线程的推理引擎（支持 "8bit" / "4bit" / "bf16" / 本地路径 / HF repo）
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine();

    // 2. 构造请求（内置预设 + 1.2x Apple AUNewTimePitch 保调）
    let req = SynthesisRequest::builder()
        .text("你好！这是从第三方 Rust 程序直接调用的 VoxCPM2 原生 Metal 引擎。")
        .speed(1.2)
        .preserve_pitch(true)
        .seed(42)
        .build()
        .with_preset("podcast-male")?;

    // 3. 合成 48 kHz mono PCM 并写为 WAV
    let (pcm, stats) = engine.synthesize(req).await?;
    write_wav_pcm16("output.wav", &pcm, stats.sample_rate)?;

    handle.shutdown().await;
    Ok(())
}
```

更多完整示例见 [`crates/core/examples/basic_tts.rs`](crates/core/examples/basic_tts.rs) 与 [`crates/core/examples/streaming_and_clone.rs`](crates/core/examples/streaming_and_clone.rs)。

---

## HTTP API 速查

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 双语 Studio WebUI（文字转语音 + 三步声音克隆向导） |
| `GET` | `/docs` | 双语交互式 API / Rust Crate / CLI 文档 + 在线试调 |
| `GET` | `/health` | 当前模型、采样率（`48000`）、驻留状态、语音库路径 |
| `GET` | `/v1/presets` | 全部内置双语声音设计预设 |
| `POST` | `/v1/chunk-preview` | 预览长文本中英标点自动分段结果 |
| `GET` / `POST` | `/v1/voices` | 列出或保存克隆声音到 `~/.voxcpm/voices` |
| `GET` / `DELETE` | `/v1/voices/{name}` | 查看或删除指定克隆声音 |
| `GET` | `/v1/voices/{name}/audio/{ref\|prompt}` | 试听/下载已保存声音的参考音频 |
| `POST` | `/v1/tts` | 返回完整 48 kHz 16-bit WAV（响应头附带 `X-VoxCPM-RTF` / `TTFA` / 显存） |
| `POST` | `/v1/tts/stream` | 流式返回 `audio/pcm; rate=48000; channels=1; format=s16le` |

---

## 开发与发行自动化

```bash
make build-release    # 构建全工作区 release 二进制
make lint             # fmt check + clippy -D warnings
make test             # nextest + doc tests
make audit            # cargo audit + cargo deny check
make ci               # lint + test + audit
make package-macos    # 打包 dist/voxcpm-v<ver>-aarch64-apple-darwin.tar.gz + .sha256
make publish-release  # 打包 macOS 发行版、更新 CHANGELOG 与 releases.json、打 tag 并发布 GitHub Release
```

## 发布到 crates.io（拓扑顺序）

```bash
cargo publish -p voxcpm-metal-runtime
cargo publish -p voxcpm-au-timepitch
cargo publish -p voxcpm-rs-core
cargo publish -p voxcpm-cli
```

## License

MIT — 详见 [LICENSE.md](LICENSE.md)。
