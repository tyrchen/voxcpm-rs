# voxcpm-rs

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="https://tyrchen.github.io/voxcpm-rs/">Website & Benchmarks</a> ·
  <a href="https://github.com/tyrchen/voxcpm-rs/releases">macOS Releases</a>
</p>

A **Zero-MLX, native Apple Silicon Metal** implementation of **VoxCPM2** text-to-speech and voice cloning written in pure Rust.

`voxcpm-rs` ships as a **single 22 MB macOS executable** (`8.1 MB` compressed release archive) with AOT-compiled **Metal 3 + Metal 4 NAX** shaders statically embedded (`240 KiB`) — **no Python, no PyTorch, no C++ MLX runtime, and no external `mlx.metallib`**. It delivers **48 kHz studio-grade speech** with **~196–220 ms** streaming time-to-first-audio (TTFA), **~2× real-time throughput** (`RTF 0.48–0.52`), and native macOS **Apple `AUNewTimePitch`** (the same preserve-pitch engine used by iMovie and Final Cut Pro).

Included out of the box:
- Reusable Rust library crate (`voxcpm-rs-core`, `#![forbid(unsafe_code)]`)
- Unified CLI (`voxcpm`) with real-time CoreAudio playback
- Auto-routing background daemon (`voxcpm daemon`) with idle memory unloading
- Built-in bilingual Studio WebUI (`/`), interactive API docs (`/docs`), and streaming HTTP server (`voxcpm serve`)

---

## Why `voxcpm-rs` vs. Python VoxCPM2?

Running the official Python `openbmb/VoxCPM2` on Apple Silicon requires Python 3.10–3.12, multi-gigabyte PyTorch wheels, and `optimize=False` (because `torch.compile` is unsupported on MPS), leaving substantial GPU dispatch overhead and high memory consumption. `voxcpm-rs` eliminates the entire Python/C++ stack and speaks directly to Apple Metal.

| Dimension | `voxcpm-rs` (Rust + Native Metal 3/4 NAX) | Official Python `voxcpm` (PyTorch MPS) | Python `mlx-audio` (`VoxCPM2-8bit`) | Previous `voxcpm-rs` (Rust + `mlx-rs`) |
| --- | --- | --- | --- | --- |
| **Runtime Dependencies** | **None** (macOS system frameworks only) | Python 3.10–3.12 + PyTorch + torchaudio + scipy (~4+ GB env) | Python + MLX + C++ runtime + `mlx.metallib` | `mlx-sys` CMake/C++ + external `183–226 MB` `mlx.metallib` |
| **Distribution Size** | **8.1 MB** `.tar.gz` (**22 MB** binary, embedded `240 KiB` `.metallib`) | Multi-GB virtualenv | Multi-hundred-MB Python/MLX env | ~25 MB binary + external `183–226 MB` `.metallib` |
| **Cold Model Load** | **~320–540 ms** (direct `pread` into Unified Memory) | Several seconds (Python imports + MPS JIT warmup) | ~1–3 s (Python import + lazy graph) | ~85–140 ms (with external metallib) |
| **Streaming TTFA** | **~196–220 ms** (zero-shot) / **~460–980 ms** (cold clone) | High (eager Python per-op MPS dispatch, no `torch.compile`) | ~400–800 ms | ~220–400 ms |
| **Throughput / RTF** *(lower is faster)* | **0.48–0.52** (~2.0× faster than real-time on M5 Pro `8bit`) | Slower than real-time on Apple Silicon MPS (`optimize=False`) | ~1.18 (`~0.85×` real-time on `8bit`, `~0.48×` on `bf16`)\* | ~0.35–0.40 (M5 Pro `8bit`) |
| **Peak Unified Memory** | **~3.1–3.3 GB** (`VoxCPM2-8bit`) | **6–8+ GB** (BF16 weights + PyTorch allocator) | ~3.5–4.5 GB (`8bit`) | 3.87–5.7 GB (`8bit`) |
| **Clean Build Time** | **~8–32 s** (pure Rust + `xcrun metal` AOT) | N/A | N/A | ~3m 38s (C++ MLX build) |
| **Preserve-Pitch Speed** | Built-in **Apple `AUNewTimePitch`** (`0.5x–2.0x`) | None built-in | None built-in | Apple `AUNewTimePitch` |
| **Built-in WebUI & Daemon** | Studio WebUI + `/docs` + auto-routing daemon + Rust crate | CLI / Python API | CLI / Python API | Studio WebUI + daemon |

*\*Note: Official OpenBMB Python benchmarks achieve `RTF ~0.30` on an NVIDIA RTX 4090 (CUDA + `torch.compile`), while Apple Silicon MPS runs with `optimize=False`. `mlx-community/VoxCPM2-8bit` reports ~0.85× real-time (`RTF ~1.18`) for 8-bit and ~0.48× real-time for BF16 in Python `mlx-audio`. `voxcpm-rs` measurements were recorded locally on an Apple M5 Pro (64 GB) with `mlx-community/VoxCPM2-8bit`.*

---

## Core Features

- **Unified Safetensors Loader**: Out-of-the-box support for `mlx-community/VoxCPM2-8bit` (~3.2 GB, recommended), `4bit` (~2.3 GB), `bf16` (~4.6 GB), and custom mixed-precision checkpoints via direct `pread` into `MTLStorageModeShared` unified memory.
- **5 Synthesis & Cloning Modes**:
  1. **Zero-Shot Multilingual TTS** (Chinese, English, and 30+ languages seamlessly mixed)
  2. **Voice Design** (8 built-in bilingual presets + natural-language `(instruct)text` control)
  3. **Quick Reference Clone** (5–15 s reference audio without transcript; supports style & speed control)
  4. **Ultimate Clone** (reference audio + exact transcript continuation for maximum timbre & prosody fidelity)
  5. **Shared Voice Library** (`~/.voxcpm/voices` shared across WebUI, CLI, daemon, and third-party Rust apps)
- **Apple Native `AUNewTimePitch`**: Calls macOS `AudioToolbox.framework` with `OfflineRender`, `EnableSpectralCoherence`, and `EnableTransientPreservation` for artifact-free `0.5x–2.0x` time-stretching and `-6..+6` semitone pitch control.
- **Ultra-Low-Latency Streaming**: Stateful causal AudioVAE V2 decoder (exact `< 1e-4` parity with batch decode) delivering **~196–220 ms** TTFA to CoreAudio (`cpal`), HTTP PCM streams, and browser `AudioWorklet`.
- **Runtime LoRA Hot-Swap**: Load, validate, and detach OpenBMB VoxCPM2 LoRA checkpoints at runtime without restarting.

---

## Architecture

### System Architecture

![voxcpm-rs System Architecture](docs/diagrams/architecture.svg)

<p align="center">
  <em>Editable source: <a href="docs/diagrams/architecture.excalidraw">architecture.excalidraw</a></em>
</p>

### 6.25 Hz Inference Loop & Native Metal Memory Layout

![VoxCPM2 6.25 Hz Inference Loop & Native Metal Memory](docs/diagrams/inference-memory.svg)

<p align="center">
  <em>Editable source: <a href="docs/diagrams/inference-memory.excalidraw">inference-memory.excalidraw</a></em>
</p>

### Engineering Highlights

1. **Zero-MLX Multi-Tier AOT Metal 2.4 / 3.1 / 4 NAX Runtime (`voxcpm-metal-runtime`)**
   - `build.rs` compiles hand-written MSL shaders at build time via `xcrun metal` with explicit `-mmacos-version-min` deployment targets into **three** statically embedded `.metallib` tiers inside a single universal Apple Silicon binary:
     - **Metal 4.0 NAX** (`macOS 26.0+`, M5+): `mpp::tensor_ops::matmul2d` 32×32×32 hardware tensor tiles.
     - **Metal 3.1** (`macOS 14.0+`, M1–M5): native hardware `bfloat` + 32×32×32 tiled `simdgroup_float8x8` GEMM/QMM.
     - **Metal 2.4 Compat** (`macOS 12.0+`, M1–M5): IEEE-754 RNE software BF16 + 32×32×32 tiled `simdgroup_float8x8` GEMM/QMM.
   - Automatically selects the fastest compatible tier at startup and eliminates external `.metallib` mismatch bugs completely.
2. **Single-`CommandBatch` Hot Path + Zero-Allocation `ScratchArena`**
   - Entire prefill and every 6.25 Hz autoregressive patch (`LocDiT/CFM` + `stop_head` + `LocEnc` + `base_lm` + `FSQ` + `residual_lm`) execute inside a **single Metal `CommandBatch`** backed by a bump-reset `ScratchArena`, avoiding GPU/CPU sync stalls.
3. **Strict Safety Boundary (`#![forbid(unsafe_code)]`)**
   - All `unsafe` Metal and AudioToolbox FFI lives strictly inside two small audited crates (`voxcpm-metal-runtime` and `voxcpm-au-timepitch`), keeping `voxcpm-rs-core` and `voxcpm-cli` **100% safe Rust**.
4. **Pinned Metal Actor Thread Model**
   - `InferenceEngine` isolates `VoxCpm2Model` on one dedicated OS thread with bounded `tokio::sync::mpsc` backpressure, graceful shutdown, and optional idle weight unloading (`--idle-timeout 30m`).

### Workspace Crates

| Crate | Type | Responsibility |
| --- | --- | --- |
| [`crates/metal-runtime`](crates/metal-runtime) (`voxcpm-metal-runtime`) | Library | Native Apple Metal 3 / Metal 4 NAX AOT runtime, unified-memory `ScratchArena`, direct-`pread` safetensors loader, and compute kernels |
| [`crates/core`](crates/core) (`voxcpm-rs-core`) | Library | 100% safe Rust VoxCPM2 orchestration, AudioVAE V2, tokenizer, chunker, presets, `VoiceStore`, `InferenceEngine` actor (`#![forbid(unsafe_code)]`) |
| [`crates/au-timepitch`](crates/au-timepitch) (`voxcpm-au-timepitch`) | Library | Safe RAII wrapper over macOS `AudioToolbox` `AUNewTimePitch`, `AUVarispeed`, and `DefaultOutput` streaming playback |
| [`apps/cli`](apps/cli) (`voxcpm-cli` → `voxcpm`) | Binary | Unified CLI (`speak`, `daemon`, `voice`, `presets`, `download`, `info`) + embedded Studio WebUI & HTTP streaming server (`voxcpm serve`) |

---

## Measured Benchmarks (Apple M5 Pro 64 GB, `VoxCPM2-8bit`)

| Scenario | Model Load | TTFA | RTF *(elapsed / audio, `< 1.0` faster than real-time)* | Peak Metal Memory |
| --- | ---: | ---: | ---: | ---: |
| Batch synthesis (zero-shot, 1.0x) | ~320–530 ms | — | **0.48–0.52** (~2.0× real-time) | **3.29 GB** |
| Streaming synthesis (zero-shot, 1.0x, chunk=2) | ~320 ms | **196–221 ms** | **0.50–0.52** (~2.0× real-time) | **3.30 GB** |
| Ultimate Clone (`tyr_studio_podcast`, warm cache, batch) | cached | — | **0.618** | **3.31 GB** |
| Ultimate Clone (`tyr_studio_podcast`, cold encode, stream) | cached | **~980 ms** | **0.707** | **3.31 GB** |

---

## Quick Start

> **Requirements**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5), **macOS 12.0+ (Monterey through Tahoe/27+)** — one universal binary auto-selects Metal 4 NAX (M5 / macOS 26+), Metal 3.1 `simdgroup_matrix` (macOS 14+), or Metal 2.4 `simdgroup_matrix` compat (macOS 12–13). On first run, `voxcpm` automatically downloads and caches `mlx-community/VoxCPM2-8bit` (~3.2 GB) from HuggingFace Hub.

### Option 1: One-Line Installer (Recommended)

Installs the latest signed Apple Silicon binary (auto-verifies SHA-256 checksum & Apple Developer ID code signature; works on M1–M5, macOS 12.0+):

```bash
curl -fsSL https://tyrchen.github.io/voxcpm-rs/install.sh | sh

# Verify Metal GPU & active shader tier
voxcpm info
```

Optional environment variables: `VOXCPM_VERSION=v0.3.1` (pin a tag), `VOXCPM_INSTALL_DIR=~/.local/bin` (custom install path). You can also download archives directly from [GitHub Releases](https://github.com/tyrchen/voxcpm-rs/releases) or browse the [Release Showcase](https://tyrchen.github.io/voxcpm-rs/#releases).

### Option 2: Install via Cargo

```bash
# From crates.io (or locally: cargo install --path apps/cli --locked)
cargo install voxcpm-cli
```

### Start the Background Daemon or Studio WebUI

```bash
# Recommended: persistent background daemon (auto-unloads weights after 30m idle; reloads on demand)
voxcpm daemon start                      # equivalent to --model 8bit --idle-timeout 30m
voxcpm daemon status                     # inspect PID, Metal residency, idle timer, requests
voxcpm daemon logs -f                    # tail ~/.voxcpm/daemon.log
voxcpm daemon restart -m 4bit            # switch quantization and restart
voxcpm daemon stop                       # graceful shutdown

# Or run Studio WebUI + interactive docs + HTTP API in the foreground (http://127.0.0.1:8080)
voxcpm serve
```

Open in your browser:
- **Studio WebUI & Voice Cloning Wizard**: `http://127.0.0.1:8080/`
- **Interactive API / Rust SDK / CLI Docs**: `http://127.0.0.1:8080/docs`

### CLI Usage

```bash
# 1. Zero-shot bilingual TTS with real-time playback (auto-routes to running daemon if active)
voxcpm speak "Hello! Running VoxCPM2 locally on native Apple Metal in pure Rust." --stream --play -o out.wav

# 2. Built-in voice preset + 1.2x Apple AUNewTimePitch preserve-pitch
voxcpm presets
voxcpm speak "Welcome to today's tech podcast at 1.2x natural speed." --preset podcast-male -s 1.2 --stream --play

# 3. Clone & save a voice into ~/.voxcpm/voices (shared with WebUI & Rust apps)
voxcpm voice save tyr \
  --prompt-audio sample.wav \
  --prompt-text "Exact transcript of your sample audio." \
  --description "Tyr"
voxcpm speak "Speaking in my own cloned voice!" --voice tyr -s 1.2 --stream --play

# 4. One-shot quick reference clone (no transcript required)
voxcpm speak "Quick voice cloning test." --ref-audio sample.wav -o cloned.wav
```

### Rust Library (`voxcpm-rs-core`)

Add to `Cargo.toml`:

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
    // 1. Spawn the pinned native Metal worker thread ("8bit" | "4bit" | "bf16" | local path | HF repo)
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine(); // Send + Sync + Clone

    // 2. Build a request with a built-in preset and 1.2x Apple AUNewTimePitch preserve-pitch
    let req = SynthesisRequest::builder()
        .text("Hello from the Zero-MLX native Apple Metal VoxCPM2 engine!")
        .speed(1.2)
        .preserve_pitch(true)
        .seed(42)
        .build()
        .with_preset("podcast-male")?;

    // 3. Synthesize 48 kHz mono PCM and save as WAV
    let (pcm, stats) = engine.synthesize(req).await?;
    write_wav_pcm16("output.wav", &pcm, stats.sample_rate)?;

    handle.shutdown().await;
    Ok(())
}
```

See full runnable examples in [`crates/core/examples/basic_tts.rs`](crates/core/examples/basic_tts.rs) and [`crates/core/examples/streaming_and_clone.rs`](crates/core/examples/streaming_and_clone.rs).

---

## HTTP API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Bilingual Studio WebUI (TTS + 3-step Voice Cloning Wizard) |
| `GET` | `/docs` | Interactive API / Rust Crate / CLI docs + Try It Live |
| `GET` | `/health` | Active model, sample rate (`48000`), residency state, voice store path |
| `GET` | `/v1/presets` | Built-in bilingual Voice Design presets |
| `POST` | `/v1/chunk-preview` | Preview bilingual punctuation-aware text chunking |
| `GET` / `POST` | `/v1/voices` | List or save cloned voices in `~/.voxcpm/voices` |
| `GET` / `DELETE` | `/v1/voices/{name}` | Inspect or delete a saved voice profile |
| `GET` | `/v1/voices/{name}/audio/{ref\|prompt}` | Stream/download saved reference or prompt WAV |
| `POST` | `/v1/tts` | Batch 48 kHz 16-bit WAV (includes `X-VoxCPM-RTF`, `TTFA`, peak memory headers) |
| `POST` | `/v1/tts/stream` | Low-latency PCM stream (`audio/pcm; rate=48000; channels=1; format=s16le`) |

---

## Development & Release Automation

```bash
make build-release    # Build workspace release binaries
make lint             # cargo +nightly fmt --check + clippy -D warnings
make test             # cargo nextest + doc tests
make audit            # cargo audit + cargo deny check
make ci               # lint + test + audit
make package-macos    # Build & package dist/voxcpm-v<ver>-aarch64-apple-darwin.tar.gz + .sha256
make publish-release  # Package macOS release, update CHANGELOG/releases.json, tag & publish GitHub Release
```

## Publishing to crates.io (Topological Order)

```bash
cargo publish -p voxcpm-metal-runtime
cargo publish -p voxcpm-au-timepitch
cargo publish -p voxcpm-rs-core
cargo publish -p voxcpm-cli
```

## License

MIT — see [LICENSE.md](LICENSE.md).
