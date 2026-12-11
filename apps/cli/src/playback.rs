//! Real-time streaming CoreAudio playback via macOS `AudioToolbox` `DefaultOutput`.

use std::time::Duration;

use anyhow::{Context, Result};
use voxcpm_au_timepitch::AuDefaultOutput;

/// Streaming audio player that accepts 48 kHz mono `f32` chunks and plays them
/// on the default system output device with native CoreAudio sample-rate & channel adaptation.
pub struct StreamingPlayer {
    output: AuDefaultOutput,
}

impl StreamingPlayer {
    /// Open the default audio output stream ready to play chunks arriving at `source_sr`.
    pub fn open(source_sr: u32) -> Result<Self> {
        let output =
            AuDefaultOutput::open(source_sr).context("failed to open macOS DefaultOutput audio")?;
        Ok(Self { output })
    }

    /// Enqueue a chunk of mono `f32` PCM samples at `source_sr` for immediate playback.
    pub fn push(&self, samples: &[f32]) -> Result<()> {
        self.output
            .push(samples)
            .context("failed to enqueue PCM samples for playback")
    }

    /// Block asynchronously until all queued audio has drained through the output hardware.
    pub async fn drain(&self) {
        loop {
            if self.output.queued_samples() == 0 {
                // Allow one final hardware buffer period (~60 ms) to finish playing out.
                tokio::time::sleep(Duration::from_millis(60)).await;
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }
}
