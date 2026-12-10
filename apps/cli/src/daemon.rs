//! Background daemon lifecycle management, runtime state persistence, and local discovery.
//!
//! Spawns `voxcpm serve --daemon-child` as a freshly exec'd detached process (never Unix `fork()`,
//! which is unsafe with Apple Metal / Objective-C runtimes), tracks state in
//! `~/.voxcpm/daemon.json` (`0600`), and exposes `start`, `stop`, `restart`, `status`, and `logs`.

use std::{
    fmt,
    io::{self, SeekFrom, Write as _},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use tokio::{
    fs::{self, OpenOptions},
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    process::Command,
};
use voxcpm_rs_core::{DEFAULT_MODEL_REPO, DEFAULT_QUEUE_CAPACITY, expand_model_shorthand};

use crate::client::{DISCOVERY_TIMEOUT, HealthResponse, SERVICE_IDENTIFIER, VoxCpmClient};

/// Default bind address used for both `voxcpm serve` and `voxcpm daemon start`.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8080";

/// Default idle auto-shutdown timeout for `voxcpm daemon start`.
pub const DEFAULT_DAEMON_IDLE_TIMEOUT: &str = "30m";

/// Maximum allowed idle timeout (30 days in seconds).
const MAX_IDLE_TIMEOUT_SECS: u64 = 30 * 24 * 60 * 60;

/// Subcommands under `voxcpm daemon`.
#[derive(Debug, Subcommand)]
pub enum DaemonAction {
    /// Start the background `voxcpm` daemon and wait until the model is ready.
    Start(DaemonStartArgs),

    /// Gracefully stop the running background `voxcpm` daemon.
    Stop(DaemonStopArgs),

    /// Stop the running daemon (if any) and start a fresh one with the given options.
    Restart(DaemonStartArgs),

    /// Show live status, loaded model, uptime, idle countdown, and request counters.
    Status,

    /// Print or follow (`-f`) the background daemon log file (`~/.voxcpm/daemon.log`).
    Logs(DaemonLogsArgs),
}

/// CLI arguments for `voxcpm daemon start` and `voxcpm daemon restart`.
#[derive(Debug, Args, Clone)]
pub struct DaemonStartArgs {
    /// Model shorthand (`8bit`, `4bit`, `bf16`), HF repo ID, or local directory path.
    #[arg(long, short = 'm', default_value = DEFAULT_MODEL_REPO, env = "VOXCPM_MODEL")]
    pub model: String,

    /// Optional OpenBMB VoxCPM2 LoRA checkpoint directory or `.safetensors` file.
    #[arg(long, env = "VOXCPM_LORA")]
    pub lora: Option<PathBuf>,

    /// Address to bind the local HTTP server & WebUI to.
    #[arg(
        long,
        short = 'b',
        default_value = DEFAULT_BIND_ADDR,
        env = "VOXCPM_BIND"
    )]
    pub bind: SocketAddr,

    /// Maximum queued inference requests before applying backpressure.
    #[arg(long, default_value_t = DEFAULT_QUEUE_CAPACITY)]
    pub queue_capacity: usize,

    /// Unload Metal model weights after being idle for this duration to free unified memory
    /// (e.g. `30m`, `1h`, `90s`; `0` or `off` to keep loaded forever). The daemon stays alive
    /// and automatically reloads the model on the next synthesis request.
    #[arg(
        long,
        default_value = DEFAULT_DAEMON_IDLE_TIMEOUT,
        env = "VOXCPM_IDLE_TIMEOUT"
    )]
    pub idle_timeout: String,

    /// Maximum seconds to wait for model loading and `/health` readiness before returning.
    #[arg(long, default_value_t = 120)]
    pub wait_secs: u64,
}

/// CLI arguments for `voxcpm daemon stop`.
#[derive(Debug, Args)]
pub struct DaemonStopArgs {
    /// Send `SIGKILL` if graceful shutdown does not exit within the timeout.
    #[arg(long)]
    pub force: bool,
}

/// CLI arguments for `voxcpm daemon logs`.
#[derive(Debug, Args)]
pub struct DaemonLogsArgs {
    /// Number of trailing log lines to print.
    #[arg(long, short = 'n', default_value_t = 50)]
    pub lines: usize,

    /// Follow appended log output until interrupted (Ctrl-C).
    #[arg(long, short = 'f')]
    pub follow: bool,
}

/// Persisted metadata for the currently running local `voxcpm` server (`~/.voxcpm/daemon.json`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DaemonState {
    /// Server OS process ID.
    pub pid: u32,
    /// Bound socket address string (e.g. `127.0.0.1:8080`).
    pub bind: String,
    /// Client-reachable base URL (e.g. `http://127.0.0.1:8080`).
    pub url: String,
    /// Loaded canonical model identifier.
    pub model: String,
    /// `"daemon"` or `"foreground"`.
    pub mode: String,
    /// Unix timestamp (seconds) when the server started.
    pub started_at_unix: u64,
    /// Idle auto-shutdown duration in seconds, if enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    /// Log file path when running in daemon mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_file: Option<String>,
    /// Per-instance random 256-bit hex token authorizing `POST /internal/shutdown`.
    pub shutdown_token: String,
}

impl fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaemonState")
            .field("pid", &self.pid)
            .field("bind", &self.bind)
            .field("url", &self.url)
            .field("model", &self.model)
            .field("mode", &self.mode)
            .field("started_at_unix", &self.started_at_unix)
            .field("idle_timeout_secs", &self.idle_timeout_secs)
            .field("log_file", &self.log_file)
            .field("shutdown_token", &"[REDACTED]")
            .finish()
    }
}

/// Resolve the `voxcpm` state root directory (`$VOXCPM_HOME` or `~/.voxcpm`).
#[must_use]
pub fn voxcpm_home() -> PathBuf {
    if let Some(custom) = std::env::var_os("VOXCPM_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(custom);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".voxcpm")
}

/// Path to the active local server state file (`~/.voxcpm/daemon.json`).
#[must_use]
pub fn state_path() -> PathBuf {
    voxcpm_home().join("daemon.json")
}

/// Path to the background daemon log file (`~/.voxcpm/daemon.log`).
#[must_use]
pub fn log_path() -> PathBuf {
    voxcpm_home().join("daemon.log")
}

/// Convert a bound `SocketAddr` into a client-connectable localhost URL.
///
/// Unspecified bind addresses (`0.0.0.0` / `::`) are rewritten to loopback (`127.0.0.1` / `[::1]`)
/// so local CLI invocations can always connect cleanly.
#[must_use]
pub fn connectable_url(addr: SocketAddr) -> String {
    let connect_ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    };
    let connect_addr = SocketAddr::new(connect_ip, addr.port());
    format!("http://{connect_addr}")
}

/// Parse a human-readable idle timeout duration such as `30m`, `1h30m`, `90s`, or `0`/`off`.
pub fn parse_idle_timeout(raw: &str) -> Result<Option<Duration>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("idle timeout cannot be empty");
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "0" | "0s" | "0m" | "0h" | "off" | "none" | "never" | "disable" | "disabled"
    ) {
        return Ok(None);
    }

    // Plain integer is interpreted as seconds.
    if lower.bytes().all(|b| b.is_ascii_digit()) {
        let secs: u64 = lower
            .parse()
            .with_context(|| format!("invalid idle timeout '{trimmed}'"))?;
        if secs == 0 {
            return Ok(None);
        }
        if secs > MAX_IDLE_TIMEOUT_SECS {
            bail!("idle timeout '{trimmed}' exceeds maximum of 30d");
        }
        return Ok(Some(Duration::from_secs(secs)));
    }

    let mut total_secs: u64 = 0;
    let mut num_start: Option<usize> = None;
    for (idx, &b) in lower.as_bytes().iter().enumerate() {
        if b.is_ascii_digit() {
            if num_start.is_none() {
                num_start = Some(idx);
            }
            continue;
        }
        let Some(start) = num_start.take() else {
            bail!("invalid idle timeout '{trimmed}' (expected e.g. 30m, 1h30m, 90s, or off)");
        };
        let value: u64 = lower
            .get(start..idx)
            .ok_or_else(|| anyhow::anyhow!("invalid idle timeout '{trimmed}'"))?
            .parse()
            .with_context(|| format!("invalid numeric value in idle timeout '{trimmed}'"))?;
        let unit_mult: u64 = match b {
            b's' => 1,
            b'm' => 60,
            b'h' => 3_600,
            b'd' => 86_400,
            _ => {
                bail!(
                    "unsupported unit '{}' in idle timeout '{trimmed}' (use s, m, h, or d)",
                    char::from(b)
                );
            }
        };
        let seg_secs = value
            .checked_mul(unit_mult)
            .ok_or_else(|| anyhow::anyhow!("idle timeout '{trimmed}' overflows"))?;
        total_secs = total_secs
            .checked_add(seg_secs)
            .ok_or_else(|| anyhow::anyhow!("idle timeout '{trimmed}' overflows"))?;
    }

    if num_start.is_some() {
        bail!("missing unit suffix at end of idle timeout '{trimmed}' (use s, m, h, or d)");
    }
    if total_secs == 0 {
        return Ok(None);
    }
    if total_secs > MAX_IDLE_TIMEOUT_SECS {
        bail!("idle timeout '{trimmed}' exceeds maximum of 30d");
    }
    Ok(Some(Duration::from_secs(total_secs)))
}

/// Format a duration in seconds as a concise human-readable string (e.g. `29m 15s`).
#[must_use]
pub fn format_duration_secs(total_secs: u64) -> String {
    let days = total_secs / 86_400;
    let hours = (total_secs % 86_400) / 3_600;
    let mins = (total_secs % 3_600) / 60;
    let secs = total_secs % 60;

    let mut parts = Vec::new();
    if days > 0 {
        parts.push(format!("{days}d"));
    }
    if hours > 0 {
        parts.push(format!("{hours}h"));
    }
    if mins > 0 {
        parts.push(format!("{mins}m"));
    }
    if secs > 0 || parts.is_empty() {
        parts.push(format!("{secs}s"));
    }
    parts.join(" ")
}

/// Generate a 256-bit cryptographically random hex token for authenticating local shutdown.
pub fn generate_shutdown_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|e| anyhow::anyhow!("failed to generate random shutdown token: {e}"))?;
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

/// Current Unix epoch timestamp in seconds.
#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Atomically persist `DaemonState` to `~/.voxcpm/daemon.json` with restrictive `0600` permissions.
pub async fn write_state(state: &DaemonState) -> Result<()> {
    let path = state_path();
    write_state_to_path(&path, state).await
}

async fn write_state_to_path(path: &Path, state: &DaemonState) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create state directory {}", parent.display()))?;
    }
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let payload = serde_json::to_vec_pretty(state).context("failed to serialize daemon state")?;

    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp_path)
        .await
        .with_context(|| format!("failed to create temp state file {}", tmp_path.display()))?;
    file.write_all(&payload)
        .await
        .with_context(|| format!("failed to write temp state file {}", tmp_path.display()))?;
    file.sync_all()
        .await
        .with_context(|| format!("failed to sync temp state file {}", tmp_path.display()))?;
    drop(file);

    fs::rename(&tmp_path, path)
        .await
        .with_context(|| format!("failed to commit daemon state file {}", path.display()))?;
    Ok(())
}

/// Read persisted `DaemonState` from `~/.voxcpm/daemon.json` if present and valid.
pub async fn read_state() -> Option<DaemonState> {
    read_state_from_path(&state_path()).await
}

async fn read_state_from_path(path: &Path) -> Option<DaemonState> {
    let bytes = fs::read(path).await.ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Remove `~/.voxcpm/daemon.json` only if it still records `expected_pid`.
pub async fn remove_state_if_pid(expected_pid: u32) {
    remove_state_from_path_if_pid(&state_path(), expected_pid).await;
}

async fn remove_state_from_path_if_pid(path: &Path, expected_pid: u32) {
    if let Some(state) = read_state_from_path(path).await
        && state.pid == expected_pid
    {
        let _ = fs::remove_file(path).await;
    }
}

/// Check whether an OS process with `pid` currently exists (safe, zero `unsafe`).
pub async fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        Command::new("/bin/kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

async fn send_unix_signal(pid: u32, signal: &str) -> Result<bool> {
    if pid == 0 {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        let status = Command::new("/bin/kill")
            .arg(signal)
            .arg(pid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .with_context(|| format!("failed to invoke /bin/kill {signal} {pid}"))?;
        Ok(status.success())
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, signal);
        Ok(false)
    }
}

/// Auto-discover a running local `voxcpm` server (either `voxcpm daemon start` or `voxcpm serve`).
///
/// Checks `~/.voxcpm/daemon.json` first; cleans up stale state files if the recorded PID is dead.
/// Falls back to probing `http://127.0.0.1:8080/health` and verifying `service == "voxcpm"`.
pub async fn discover_local_server() -> Option<(String, HealthResponse)> {
    if let Some(state) = read_state().await {
        if let Ok(client) = VoxCpmClient::new(&state.url)
            && let Ok(health) = client.health(DISCOVERY_TIMEOUT).await
        {
            return Some((state.url, health));
        }
        if !is_process_alive(state.pid).await {
            remove_state_if_pid(state.pid).await;
        }
    }

    let default_url = format!("http://{DEFAULT_BIND_ADDR}");
    let client = VoxCpmClient::new(&default_url).ok()?;
    let health = client.health(DISCOVERY_TIMEOUT).await.ok()?;
    if health.service == SERVICE_IDENTIFIER {
        return Some((default_url, health));
    }
    None
}

/// Dispatch a `voxcpm daemon <action>` command.
pub async fn run_daemon(voices_dir: Option<PathBuf>, action: DaemonAction) -> Result<()> {
    match action {
        DaemonAction::Start(args) => start_daemon(voices_dir, args).await,
        DaemonAction::Stop(args) => stop_daemon(args.force).await,
        DaemonAction::Restart(args) => {
            if read_state().await.is_some() {
                stop_daemon(false).await?;
            }
            start_daemon(voices_dir, args).await
        }
        DaemonAction::Status => show_status().await,
        DaemonAction::Logs(args) => show_logs(args).await,
    }
}

async fn start_daemon(voices_dir: Option<PathBuf>, args: DaemonStartArgs) -> Result<()> {
    let parsed_idle = parse_idle_timeout(&args.idle_timeout)?;
    let requested_model = expand_model_shorthand(&args.model);
    let target_url = connectable_url(args.bind);

    // Check if a daemon/server is already running.
    if let Some(existing) = read_state().await {
        if is_process_alive(existing.pid).await
            && let Ok(client) = VoxCpmClient::new(&existing.url)
            && let Ok(health) = client.health(Duration::from_millis(500)).await
        {
            if health.model == requested_model && existing.url == target_url {
                let mut out = io::stdout().lock();
                writeln!(
                    out,
                    "voxcpm daemon is already running (pid={}, url={}, model={})",
                    existing.pid, existing.url, health.model
                )?;
                return Ok(());
            }
            bail!(
                "another voxcpm server is already running (pid={}, url={}, model={}). Run `voxcpm \
                 daemon restart` or `voxcpm daemon stop` first.",
                existing.pid,
                existing.url,
                health.model
            );
        }
        if !is_process_alive(existing.pid).await {
            remove_state_if_pid(existing.pid).await;
        }
    }

    let home = voxcpm_home();
    fs::create_dir_all(&home)
        .await
        .with_context(|| format!("failed to create voxcpm home directory {}", home.display()))?;
    let log_file_path = log_path();

    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file_path)
        .await
        .with_context(|| format!("failed to open daemon log {}", log_file_path.display()))?;
    let banner = format!(
        "\n--- voxcpm daemon start (ts={}, model={}, bind={}, idle_timeout={}) ---\n",
        now_unix_secs(),
        requested_model,
        args.bind,
        parsed_idle.map_or_else(|| "off".into(), |d| format_duration_secs(d.as_secs()))
    );
    let _ = log_file.write_all(banner.as_bytes()).await;
    let _ = log_file.flush().await;
    let std_log_out = log_file.into_std().await;
    let std_log_err = std_log_out
        .try_clone()
        .context("failed to clone daemon log file handle")?;

    let exe = std::env::current_exe().context("failed to locate current voxcpm executable")?;
    let mut cmd = Command::new(&exe);
    if let Some(dir) = &voices_dir {
        cmd.arg("--voices-dir").arg(dir);
    }
    cmd.arg("serve")
        .arg("--daemon-child")
        .arg("--model")
        .arg(&args.model)
        .arg("--bind")
        .arg(args.bind.to_string())
        .arg("--queue-capacity")
        .arg(args.queue_capacity.to_string());
    if let Some(lora) = &args.lora {
        cmd.arg("--lora").arg(lora);
    }
    if let Some(dur) = parsed_idle {
        cmd.arg("--idle-timeout").arg(format!("{}s", dur.as_secs()));
    } else {
        cmd.arg("--idle-timeout").arg("off");
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(std_log_out))
        .stderr(Stdio::from(std_log_err));

    #[cfg(unix)]
    {
        // Put child in its own process group so terminal Ctrl-C / job control does not kill it.
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn background daemon from {}", exe.display()))?;
    let child_pid = child.id().unwrap_or(0);

    let mut err = io::stderr().lock();
    writeln!(
        err,
        "Starting voxcpm daemon (pid={child_pid}, model={requested_model})..."
    )?;
    drop(err);

    let client = VoxCpmClient::new(&target_url)?;
    let deadline = Instant::now() + Duration::from_secs(args.wait_secs.max(5));

    loop {
        if let Some(status) = child
            .try_wait()
            .context("failed to poll daemon child status")?
        {
            let tail = read_tail_lines(&log_file_path, 20)
                .await
                .unwrap_or_default();
            bail!(
                "voxcpm daemon exited prematurely ({status}). Recent log ({}):\n{tail}",
                log_file_path.display()
            );
        }

        if let Ok(health) = client.health(Duration::from_millis(300)).await {
            let idle_desc = health.idle_timeout_secs.map_or_else(
                || "disabled (keep model resident)".to_owned(),
                |s| {
                    format!(
                        "{} (unloads model when idle; auto-reloads on next request)",
                        format_duration_secs(s)
                    )
                },
            );
            let mut out = io::stdout().lock();
            writeln!(out, "voxcpm daemon ready")?;
            writeln!(out, "  PID          : {}", health.pid)?;
            writeln!(out, "  URL          : {target_url}")?;
            writeln!(out, "  Studio WebUI : {target_url}/")?;
            writeln!(out, "  API Docs     : {target_url}/docs")?;
            writeln!(out, "  Model        : {}", health.model)?;
            writeln!(out, "  Idle timeout : {idle_desc}")?;
            writeln!(out, "  Log file     : {}", log_file_path.display())?;
            return Ok(());
        }

        if Instant::now() >= deadline {
            let tail = read_tail_lines(&log_file_path, 20)
                .await
                .unwrap_or_default();
            bail!(
                "timed out after {}s waiting for voxcpm daemon (pid={child_pid}) at {target_url}. \
                 Check logs ({}):\n{tail}",
                args.wait_secs,
                log_file_path.display()
            );
        }

        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

async fn stop_daemon(force: bool) -> Result<()> {
    let Some(state) = read_state().await else {
        let mut out = io::stdout().lock();
        writeln!(out, "voxcpm daemon is not running.")?;
        return Ok(());
    };

    if !is_process_alive(state.pid).await {
        remove_state_if_pid(state.pid).await;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "voxcpm daemon (pid={}) was not running; cleaned up stale state file.",
            state.pid
        )?;
        return Ok(());
    }

    // 1. Prefer authenticated graceful HTTP shutdown.
    if let Ok(client) = VoxCpmClient::new(&state.url) {
        let _ = client.shutdown(&state.shutdown_token).await;
    }

    if wait_for_exit(state.pid, Duration::from_secs(5)).await {
        remove_state_if_pid(state.pid).await;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Stopped voxcpm daemon (pid={}, url={}).",
            state.pid, state.url
        )?;
        return Ok(());
    }

    // 2. Fall back to SIGTERM.
    let _ = send_unix_signal(state.pid, "-TERM").await?;
    if wait_for_exit(state.pid, Duration::from_secs(5)).await {
        remove_state_if_pid(state.pid).await;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Stopped voxcpm daemon via SIGTERM (pid={}).",
            state.pid
        )?;
        return Ok(());
    }

    // 3. Optionally escalate to SIGKILL when --force is specified.
    if force {
        let _ = send_unix_signal(state.pid, "-KILL").await?;
        if wait_for_exit(state.pid, Duration::from_secs(3)).await {
            remove_state_if_pid(state.pid).await;
            let mut out = io::stdout().lock();
            writeln!(out, "Killed voxcpm daemon via SIGKILL (pid={}).", state.pid)?;
            return Ok(());
        }
    }

    bail!(
        "voxcpm daemon (pid={}) did not stop within timeout; retry with `voxcpm daemon stop \
         --force`",
        state.pid
    );
}

async fn wait_for_exit(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_process_alive(pid).await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    !is_process_alive(pid).await
}

async fn show_status() -> Result<()> {
    let state = read_state().await;
    let log_file = log_path();

    if let Some(st) = state {
        let alive = is_process_alive(st.pid).await;
        if alive
            && let Ok(client) = VoxCpmClient::new(&st.url)
            && let Ok(health) = client.health(Duration::from_secs(2)).await
        {
            let mut out = io::stdout().lock();
            writeln!(out, "Status         : running ({})", health.mode)?;
            writeln!(out, "PID            : {}", health.pid)?;
            writeln!(out, "URL            : {}", st.url)?;
            writeln!(out, "Studio WebUI   : {}/", st.url)?;
            writeln!(out, "API Docs       : {}/docs", st.url)?;
            writeln!(out, "Model          : {}", health.model)?;
            writeln!(
                out,
                "Model state    : {}",
                if health.model_loaded {
                    "loaded (resident in Metal unified memory)"
                } else {
                    "unloaded (idle — auto-reloads on next request)"
                }
            )?;
            writeln!(out, "Sample rate    : {} Hz", health.sample_rate)?;
            writeln!(out, "Voices dir     : {}", health.voices_dir)?;
            writeln!(
                out,
                "Uptime         : {}",
                format_duration_secs(health.uptime_secs)
            )?;
            match (health.model_loaded, health.idle_timeout_secs) {
                (true, Some(limit)) => {
                    let remaining = limit.saturating_sub(health.idle_secs);
                    writeln!(
                        out,
                        "Idle unload    : {} / {} ({} until model unload)",
                        format_duration_secs(health.idle_secs),
                        format_duration_secs(limit),
                        format_duration_secs(remaining)
                    )?;
                }
                (false, Some(limit)) => {
                    writeln!(
                        out,
                        "Idle unload    : unloaded after {} idle (limit {})",
                        format_duration_secs(health.idle_secs),
                        format_duration_secs(limit)
                    )?;
                }
                (_, None) => {
                    writeln!(
                        out,
                        "Idle unload    : {} idle (keep-alive forever)",
                        format_duration_secs(health.idle_secs)
                    )?;
                }
            }
            writeln!(
                out,
                "Requests       : {} total, {} in-flight",
                health.total_requests, health.in_flight
            )?;
            if let Some(lf) = st.log_file {
                writeln!(out, "Log file       : {lf}")?;
            }
            return Ok(());
        }

        if alive {
            let mut out = io::stdout().lock();
            writeln!(out, "Status         : starting or unresponsive")?;
            writeln!(out, "PID            : {}", st.pid)?;
            writeln!(out, "URL            : {}", st.url)?;
            writeln!(out, "Model          : {}", st.model)?;
            writeln!(out, "Log file       : {}", log_file.display())?;
            return Ok(());
        }

        remove_state_if_pid(st.pid).await;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Status         : stopped (cleaned up stale state for pid={})",
            st.pid
        )?;
        writeln!(out, "Log file       : {}", log_file.display())?;
        return Ok(());
    }

    // Fallback: check if a server without a state file is listening on default port.
    let default_url = format!("http://{DEFAULT_BIND_ADDR}");
    if let Ok(client) = VoxCpmClient::new(&default_url)
        && let Ok(health) = client.health(DISCOVERY_TIMEOUT).await
        && health.service == SERVICE_IDENTIFIER
    {
        let mut out = io::stdout().lock();
        writeln!(out, "Status         : running ({})", health.mode)?;
        writeln!(out, "PID            : {}", health.pid)?;
        writeln!(out, "URL            : {default_url}")?;
        writeln!(out, "Model          : {}", health.model)?;
        writeln!(
            out,
            "Uptime         : {}",
            format_duration_secs(health.uptime_secs)
        )?;
        return Ok(());
    }

    let mut out = io::stdout().lock();
    writeln!(out, "Status         : stopped")?;
    writeln!(out, "State file     : {}", state_path().display())?;
    writeln!(out, "Log file       : {}", log_file.display())?;
    Ok(())
}

async fn show_logs(args: DaemonLogsArgs) -> Result<()> {
    let path = log_path();
    if !fs::try_exists(&path).await.unwrap_or(false) {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "No daemon log found at {}. Start the daemon with `voxcpm daemon start`.",
            path.display()
        )?;
        return Ok(());
    }

    let tail = read_tail_lines(&path, args.lines).await?;
    {
        let mut out = io::stdout().lock();
        out.write_all(tail.as_bytes())?;
        if !tail.is_empty() && !tail.ends_with('\n') {
            writeln!(out)?;
        }
        out.flush()?;
    }

    if !args.follow {
        return Ok(());
    }

    let mut file = fs::File::open(&path)
        .await
        .with_context(|| format!("failed to open log file {}", path.display()))?;
    let mut pos = file
        .seek(SeekFrom::End(0))
        .await
        .context("failed to seek to end of log file")?;

    let mut buf = Vec::new();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            () = tokio::time::sleep(Duration::from_millis(150)) => {
                let len = file.metadata().await.map(|m| m.len()).unwrap_or(pos);
                if len < pos {
                    // Log file was truncated or rotated.
                    pos = 0;
                    let _ = file.seek(SeekFrom::Start(0)).await;
                }
                buf.clear();
                let n = file.read_to_end(&mut buf).await?;
                if n > 0 {
                    pos = pos.saturating_add(n as u64);
                    let mut out = io::stdout().lock();
                    out.write_all(&buf)?;
                    out.flush()?;
                }
            }
        }
    }
    Ok(())
}

async fn read_tail_lines(path: &Path, max_lines: usize) -> Result<String> {
    if max_lines == 0 {
        return Ok(String::new());
    }
    let mut file = fs::File::open(path)
        .await
        .with_context(|| format!("failed to open {}", path.display()))?;
    let len = file.metadata().await?.len();
    // Read at most the last 1 MiB to keep memory bounded even on long-running daemons.
    const MAX_TAIL_BYTES: u64 = 1024 * 1024;
    if len > MAX_TAIL_BYTES {
        file.seek(SeekFrom::End(-(MAX_TAIL_BYTES as i64))).await?;
    }
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    let slice = lines.get(start..).unwrap_or(&[]);
    Ok(slice.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_idle_timeout_durations() {
        assert_eq!(parse_idle_timeout("off").expect("off"), None);
        assert_eq!(parse_idle_timeout("0").expect("zero"), None);
        assert_eq!(parse_idle_timeout("none").expect("none"), None);
        assert_eq!(
            parse_idle_timeout("30s").expect("30s"),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse_idle_timeout("30m").expect("30m"),
            Some(Duration::from_secs(1_800))
        );
        assert_eq!(
            parse_idle_timeout("1h30m15s").expect("composite"),
            Some(Duration::from_secs(5_415))
        );
        assert_eq!(
            parse_idle_timeout("90").expect("plain secs"),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            parse_idle_timeout("2d").expect("days"),
            Some(Duration::from_secs(172_800))
        );
    }

    #[test]
    fn test_should_reject_invalid_idle_timeouts() {
        assert!(parse_idle_timeout("").is_err());
        assert!(parse_idle_timeout("abc").is_err());
        assert!(parse_idle_timeout("10x").is_err());
        assert!(parse_idle_timeout("1h30").is_err());
        assert!(parse_idle_timeout("31d").is_err());
    }

    #[test]
    fn test_should_redact_shutdown_token_in_debug() {
        let state = DaemonState {
            pid: 42,
            bind: "127.0.0.1:8080".into(),
            url: "http://127.0.0.1:8080".into(),
            model: "mlx-community/VoxCPM2-8bit".into(),
            mode: "daemon".into(),
            started_at_unix: 1_700_000_000,
            idle_timeout_secs: Some(1800),
            log_file: None,
            shutdown_token: "super-secret-token-value".into(),
        };
        let rendered = format!("{state:?}");
        assert!(!rendered.contains("super-secret-token-value"));
        assert!(rendered.contains("[REDACTED]"));
    }

    #[test]
    fn test_should_rewrite_unspecified_bind_addr_to_loopback_url() {
        let v4: SocketAddr = "0.0.0.0:9090".parse().expect("v4 addr");
        assert_eq!(connectable_url(v4), "http://127.0.0.1:9090");

        let v6: SocketAddr = "[::]:9090".parse().expect("v6 addr");
        assert_eq!(connectable_url(v6), "http://[::1]:9090");

        let specific: SocketAddr = "127.0.0.1:8080".parse().expect("loopback");
        assert_eq!(connectable_url(specific), "http://127.0.0.1:8080");
    }

    #[tokio::test]
    async fn test_should_write_and_pid_guarded_remove_state_file() {
        let dir = std::env::temp_dir().join(format!(
            "voxcpm_daemon_test_{}",
            generate_shutdown_token().expect("token")
        ));
        let path = dir.join("daemon.json");
        let state = DaemonState {
            pid: 12_345,
            bind: "127.0.0.1:8080".into(),
            url: "http://127.0.0.1:8080".into(),
            model: "mlx-community/VoxCPM2-8bit".into(),
            mode: "daemon".into(),
            started_at_unix: 1_700_000_000,
            idle_timeout_secs: Some(1800),
            log_file: None,
            shutdown_token: generate_shutdown_token().expect("token"),
        };

        write_state_to_path(&path, &state)
            .await
            .expect("write state");
        let loaded = read_state_from_path(&path).await.expect("read state");
        assert_eq!(loaded.pid, 12_345);
        assert_eq!(loaded.shutdown_token, state.shutdown_token);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path)
                .await
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Wrong PID must not remove the state file.
        remove_state_from_path_if_pid(&path, 99_999).await;
        assert!(fs::try_exists(&path).await.expect("exists"));

        // Matching PID removes the state file.
        remove_state_from_path_if_pid(&path, 12_345).await;
        assert!(!fs::try_exists(&path).await.expect("removed"));

        let _ = fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn test_should_read_last_n_lines_from_log_file() {
        let dir = std::env::temp_dir().join(format!(
            "voxcpm_log_test_{}",
            generate_shutdown_token().expect("token")
        ));
        fs::create_dir_all(&dir).await.expect("mkdir");
        let path = dir.join("daemon.log");
        fs::write(&path, "line1\nline2\nline3\nline4\nline5\n")
            .await
            .expect("write");

        let tail = read_tail_lines(&path, 2).await.expect("tail");
        assert_eq!(tail, "line4\nline5");

        let _ = fs::remove_dir_all(&dir).await;
    }
}
