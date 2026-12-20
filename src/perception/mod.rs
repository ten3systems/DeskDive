//! Perception sidecar integration (feature `perception`).
//!
//! `ddperc` (perception/ in this repo) publishes NDJSON events on a local Unix
//! socket: face signals, the speak-intent mic gate, gaze fixations and dwell.
//! This module consumes them. It never injects input; anything a perception
//! event triggers still goes through `control` (Owner/Gate) like other input.
//!
//! Enabled at runtime with `DESKDIVE_PERCEPTION=1` (default socket) or
//! `DESKDIVE_PERCEPTION=/path/to.sock`. When enabled, the microphone is gated:
//! the Speech role only ever receives audio while ddperc's gate is open, and
//! receives silence otherwise. If ddperc is not running the gate stays closed
//! (fail closed), so enabling perception can never make the mic *more* open.
mod actions;
mod client;
mod events;
mod gated_audio;

pub use actions::spawn_menu_actions;
pub use client::{GazeContext, PerceptionClient, PerceptionHandle};
pub use events::{GateState, PerceptionEvent};
pub use gated_audio::GatedAudio;

use std::path::PathBuf;

pub const ENV: &str = "DESKDIVE_PERCEPTION";

/// ddperc's default socket: `$XDG_RUNTIME_DIR/deskdive-perception.sock`,
/// falling back to `/tmp/ddperc-<uid>/` like the sidecar does.
pub fn default_socket_path() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("/tmp/ddperc-{}", current_uid())));
    base.join("deskdive-perception.sock")
}

fn current_uid() -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata("/proc/self")
            .map(|m| m.uid())
            .unwrap_or(0)
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Socket path if perception is enabled via `DESKDIVE_PERCEPTION`.
pub fn enabled_socket() -> Option<PathBuf> {
    let v = std::env::var_os(ENV)?;
    let s = v.to_string_lossy();
    match s.as_ref() {
        "" | "0" | "false" | "off" => None,
        "1" | "true" | "on" => Some(default_socket_path()),
        _ => Some(PathBuf::from(v)),
    }
}

/// If perception is enabled, start the client and gate `audio` with it.
/// Pre-roll defaults to 2000 ms (`DESKDIVE_PERCEPTION_PREROLL_MS`), matching ddperc.
pub fn gate_microphone(
    audio: std::sync::Arc<dyn crate::audio::AudioBackend>,
) -> std::sync::Arc<dyn crate::audio::AudioBackend> {
    let Some(path) = enabled_socket() else {
        return audio;
    };
    let preroll_ms = std::env::var("DESKDIVE_PERCEPTION_PREROLL_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    tracing::info!(
        "Perception enabled: microphone gated by {} (pre-roll {preroll_ms} ms)",
        path.display()
    );
    let handle = shared_with(path);
    std::sync::Arc::new(GatedAudio::new(audio, handle.gate(), preroll_ms))
}

static SHARED: std::sync::OnceLock<PerceptionHandle> = std::sync::OnceLock::new();

fn shared_with(path: PathBuf) -> PerceptionHandle {
    SHARED.get_or_init(|| PerceptionClient::spawn(path)).clone()
}

/// The process-wide client, started on first use if perception is enabled.
/// Must be called from within the tokio runtime.
pub fn shared() -> Option<PerceptionHandle> {
    enabled_socket().map(shared_with)
}

/// Gaze context older than this is not reported (the user looked elsewhere
/// without a new fixation, or tracking was lost).
const GAZE_FRESH: std::time::Duration = std::time::Duration::from_secs(10);

/// JSON for observation results: the window under the user's latest fixation.
pub fn gaze_context_json() -> Option<serde_json::Value> {
    let g = shared()?.gaze()?;
    let age = g.at.elapsed();
    if age > GAZE_FRESH {
        return None;
    }
    Some(serde_json::json!({
        "window": g.window,
        "point": [g.x.round() as i64, g.y.round() as i64],
        "age_ms": age.as_millis() as u64,
        "source": g.source,
    }))
}
