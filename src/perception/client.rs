//! Reconnecting NDJSON client for the ddperc socket.
//!
//! Publishes every event on a broadcast channel and the mic gate on a watch
//! channel. While disconnected the gate reads `Closed` (fail closed).
use std::{path::PathBuf, time::Duration};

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

#[derive(Clone)]
pub struct PerceptionHandle {
    events: broadcast::Sender<PerceptionEvent>,
    gate: watch::Receiver<GateState>,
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
        let cancel = CancellationToken::new();
        let handle = PerceptionHandle {
            events: events.clone(),
            gate,
            connected,
            cancel: cancel.clone(),
        };
        tokio::spawn(run(path, events, gate_tx, conn_tx, cancel));
        handle
    }
}

async fn run(
    path: PathBuf,
    events: broadcast::Sender<PerceptionEvent>,
    gate: watch::Sender<GateState>,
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
                read_stream(stream, &events, &gate, &cancel).await;
                connected.send_replace(false);
                gate.send_replace(GateState::Closed);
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
        if let PerceptionEvent::Gate { state, .. } = &ev {
            gate.send_replace(*state);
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

        drop(conn);
        gate.wait_for(|g| *g == GateState::Closed).await.unwrap();

        // reconnects when the sidecar comes back
        let (mut conn, _) = listener.accept().await.unwrap();
        conn.write_all(b"{\"t\":3,\"type\":\"gate\",\"state\":\"hold\",\"prev\":\"open\"}\n")
            .await
            .unwrap();
        gate.wait_for(|g| *g == GateState::Hold).await.unwrap();
        h.stop();
    }
}
