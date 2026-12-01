//! Entry point for the voxcpm-rs server.

mod telemetry;

use voxcpm_rs_core::VERSION;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    tracing::info!(version = VERSION, "server started");
    Ok(())
}
