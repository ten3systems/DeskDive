//! Reconnecting NDJSON client for the ddperc socket.
//!
//! Publishes every event on a broadcast channel and the mic gate on a watch
//! channel. While disconnected the gate reads `Closed` (fail closed).
use std::{path::PathBuf, time::Duration};

use tokio::time::Instant;

use tokio::{
    io::{AsyncBufReadExt, BufReader},
    net::UnixStream,
    sync::{broadcast, watch},
};
use tokio_util::sync::CancellationToken;

use super::events::{GateState, PerceptionEvent};

const BACKOFF_MIN: Duration = Duration::from_millis(500);
const BACKOFF_MAX: Duration = Duration::from_secs(5);
/// A single line longer than this is treated as a broken stream.
const MAX_LINE: usize = 64 * 1024;

/// The window under the user's latest fixation, as reported by ddperc.
#[derive(Clone, Debug)]
pub struct GazeContext {
    pub window: Option<serde_json::Value>,
    pub x: f64,
    pub y: f64,
    pub source: Option<String>,
    pub at: Instant,
}

#[derive(Clone)]
pub struct PerceptionHandle {
    events: broadcast::Sender<PerceptionEvent>,
    gate: watch::Receiver<GateState>,
    gaze: watch::Receiver<Option<GazeContext>>,
    connected: watch::Receiver<bool>,
    cancel: CancellationToken,
}

impl PerceptionHandle {
    pub fn subscribe(&self) -> broadcast::Receiver<PerceptionEvent> {
        self.events.subscribe()
    }
    pub fn gate(&self) -> watch::Receiver<GateState> {
        self.gate.clone()
    }
    /// Latest gaze/window context, if one arrived while connected.
    pub fn gaze(&self) -> Option<GazeContext> {
        self.gaze.borrow().clone()
    }
    pub fn connected(&self) -> watch::Receiver<bool> {
        self.connected.clone()
    }
    pub fn stop(&self) {
        self.cancel.cancel();
    }
}

pub struct PerceptionClient;

impl PerceptionClient {
    /// Spawn the client on the current tokio runtime.
    pub fn spawn(path: PathBuf) -> PerceptionHandle {
        let (events, _) = broadcast::channel(256);
        let (gate_tx, gate) = watch::channel(GateState::Closed);
        let (conn_tx, connected) = watch::channel(false);
        let (gaze_tx, gaze) = watch::channel(None);
        let cancel = CancellationToken::new();
        let handle = PerceptionHandle {
            events: events.clone(),
            gate,
            gaze,
            connected,
            cancel: cancel.clone(),
        };
        tokio::spawn(run(path, events, gate_tx, gaze_tx, conn_tx, cancel));
        handle
    }
}

async fn run(
    path: PathBuf,
    events: broadcast::Sender<PerceptionEvent>,
    gate: watch::Sender<GateState>,
    gaze: watch::Sender<Option<GazeContext>>,
    connected: watch::Sender<bool>,
    cancel: CancellationToken,
) {
    let mut backoff = BACKOFF_MIN;
    let mut warned = false;
    loop {
        let stream = tokio::select! {
            _ = cancel.cancelled() => return,
            s = UnixStream::connect(&path) => s,
        };
        match stream {
            Ok(stream) => {
                tracing::info!("Perception connected: {}", path.display());
                warned = false;
                backoff = BACKOFF_MIN;
                connected.send_replace(true);
                read_stream(stream, &events, &gate, &gaze, &cancel).await;
                connected.send_replace(false);
                gate.send_replace(GateState::Closed);
                gaze.send_replace(None);
                if cancel.is_cancelled() {
                    return;
                }
                tracing::warn!("Perception disconnected; microphone gate closed until it returns.");
            }
            Err(e) => {
                if !warned {
                    tracing::warn!(
                        "Perception sidecar not reachable at {} ({e}); microphone gate stays closed.",
                        path.display()
                    );
                    warned = true;
                }
            }
        }
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = tokio::time::sleep(backoff) => {}
        }
        backoff = (backoff * 2).min(BACKOFF_MAX);
    }
}

async fn read_stream(
    stream: UnixStream,
    events: &broadcast::Sender<PerceptionEvent>,
    gate: &watch::Sender<GateState>,
    gaze: &watch::Sender<Option<GazeContext>>,
    cancel: &CancellationToken,
) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        let n = tokio::select! {
            _ = cancel.cancelled() => return,
            r = reader.read_line(&mut line) => match r { Ok(n) => n, Err(_) => return },
        };
        if n == 0 || line.len() > MAX_LINE {
            return;
        }
        let Some(ev) = PerceptionEvent::parse(line.trim_end()) else {
            continue;
        };
        match &ev {
            PerceptionEvent::Gate { state, .. } => {
                gate.send_replace(*state);
            }
            PerceptionEvent::GazeWindow {
                window,
                x,
                y,
                source,
                ..
            } => {
                gaze.send_replace(Some(GazeContext {
                    window: window.clone(),
                    x: *x,
                    y: *y,
                    source: source.clone(),
                    at: Instant::now(),
                }));
            }
            _ => {}
        }
        let _ = events.send(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{io::AsyncWriteExt, net::UnixListener};

    #[tokio::test]
    async fn follows_gate_and_fails_closed_on_disconnect() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let h = PerceptionClient::spawn(path.clone());
        let mut gate = h.gate();
        let mut events = h.subscribe();

        let (mut conn, _) = listener.accept().await.unwrap();
        conn.write_all(b"{\"t\":1,\"type\":\"gate\",\"state\":\"open\",\"prev\":\"verify\"}\ngarbage\n{\"t\":2,\"type\":\"dwell\",\"target\":\"companion\"}\n")
            .await
            .unwrap();
        gate.wait_for(|g| *g == GateState::Open).await.unwrap();
        conn.write_all(
            b"{\"t\":2,\"type\":\"gaze_window\",\"window\":{\"app\":\"kitty\"},\"x\":5,\"y\":6}\n",
        )
        .await
        .unwrap();
        let first = events.recv().await.unwrap();
        assert!(matches!(
            first,
            PerceptionEvent::Gate {
                state: GateState::Open,
                ..
            }
        ));
        let second = events.recv().await.unwrap();
        assert!(matches!(second, PerceptionEvent::Dwell { .. }));
        let third = events.recv().await.unwrap();
        assert!(matches!(third, PerceptionEvent::GazeWindow { .. }));
        let g = h.gaze().expect("gaze context");
        assert_eq!(g.window.unwrap()["app"], "kitty");
        assert_eq!((g.x, g.y), (5.0, 6.0));

        drop(conn);
        gate.wait_for(|g| *g == GateState::Closed).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(h.gaze().is_none(), "gaze context cleared on disconnect");

        // reconnects when the sidecar comes back
        let (mut conn, _) = listener.accept().await.unwrap();
        conn.write_all(b"{\"t\":3,\"type\":\"gate\",\"state\":\"hold\",\"prev\":\"open\"}\n")
            .await
            .unwrap();
        gate.wait_for(|g| *g == GateState::Hold).await.unwrap();
        h.stop();
    }
}
