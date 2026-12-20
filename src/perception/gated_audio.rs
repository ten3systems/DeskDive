//! Microphone gated by ddperc's speak-intent gate.
//!
//! Wraps the platform `AudioBackend`. The capture stream keeps its cadence:
//! while the gate is closed every chunk is replaced by silence, so streaming
//! recognisers still see time pass and endpoint normally, but no speech
//! leaves this process. Real audio is kept only in a local pre-roll ring.
//!
//!   closed/armed  ring <- audio, emit silence
//!   verify        hold ring + audio, emit silence (ddperc is checking the jaw)
//!   open/hold     flush the held audio (or the ring), then pass audio through
//!   verify->closed  held audio is dropped, never emitted
use std::{collections::VecDeque, sync::Arc};

use futures::{StreamExt, future::BoxFuture, stream::BoxStream};
use tokio::sync::{mpsc, watch};

use super::events::GateState;
use crate::audio::{AudioBackend, AudioError, Pcm, PlaybackPosition};
use crate::models::PlaybackKey;

const RATE: usize = 16_000;
/// Upper bound on audio held while ddperc verifies (pre-roll + verify window).
const MAX_HELD_SECS: usize = 10;

pub struct GatedAudio {
    inner: Arc<dyn AudioBackend>,
    gate: watch::Receiver<GateState>,
    preroll_samples: usize,
}

impl GatedAudio {
    pub fn new(
        inner: Arc<dyn AudioBackend>,
        gate: watch::Receiver<GateState>,
        preroll_ms: u32,
    ) -> Self {
        Self {
            inner,
            gate,
            preroll_samples: RATE * preroll_ms as usize / 1000,
        }
    }
}

/// Pure gate logic, separated for tests.
pub(super) struct GateCore {
    preroll: usize,
    ring: VecDeque<i16>,
    held: Option<Vec<i16>>,
    prev: GateState,
}

impl GateCore {
    pub(super) fn new(preroll: usize) -> Self {
        Self {
            preroll,
            ring: VecDeque::with_capacity(preroll),
            held: None,
            prev: GateState::Closed,
        }
    }

    fn push_ring(&mut self, pcm: &[i16]) {
        self.ring.extend(pcm.iter().copied());
        let excess = self.ring.len().saturating_sub(self.preroll);
        self.ring.drain(..excess);
    }

    pub(super) fn process(&mut self, state: GateState, pcm: Pcm) -> Vec<Pcm> {
        let len = pcm.len();
        let out = match state {
            GateState::Closed | GateState::Armed => {
                self.held = None; // verify rejected: dropped unreleased
                self.push_ring(&pcm);
                vec![vec![0; len]]
            }
            GateState::Verify => {
                let ring = &mut self.ring;
                let held = self.held.get_or_insert_with(|| ring.drain(..).collect());
                held.extend_from_slice(&pcm);
                let excess = held.len().saturating_sub(RATE * MAX_HELD_SECS);
                held.drain(..excess);
                vec![vec![0; len]]
            }
            GateState::Open | GateState::Hold => {
                let mut outs = Vec::new();
                let backlog: Vec<i16> = match self.held.take() {
                    Some(h) => h,
                    None if !self.prev.releasing() => self.ring.drain(..).collect(),
                    None => Vec::new(),
                };
                self.ring.clear();
                let step = len.max(1);
                outs.extend(backlog.chunks(step).map(<[i16]>::to_vec));
                outs.push(pcm);
                outs
            }
        };
        self.prev = state;
        out
    }
}

impl AudioBackend for GatedAudio {
    fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>> {
        let mut inner = self.inner.capture_16k();
        let mut gate = self.gate.clone();
        let mut core = GateCore::new(self.preroll_samples);
        let (tx, mut rx) = mpsc::channel::<Result<Pcm, AudioError>>(64);
        tokio::spawn(async move {
            while let Some(chunk) = inner.next().await {
                match chunk {
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                    Ok(pcm) => {
                        let state = *gate.borrow_and_update();
                        for out in core.process(state, pcm) {
                            if tx.send(Ok(out)).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            }
        });
        Box::pin(futures::stream::poll_fn(move |cx| rx.poll_recv(cx)))
    }

    fn play_24k(&self, pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
        self.inner.play_24k(pcm)
    }
    fn play_keyed_24k(&self, key: PlaybackKey, pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
        self.inner.play_keyed_24k(key, pcm)
    }
    fn playback_position(&self) -> Option<PlaybackPosition> {
        self.inner.playback_position()
    }
    fn interrupted(&self, heard_prefix: PlaybackPosition) {
        self.inner.interrupted(heard_prefix)
    }
    fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>> {
        self.inner.flush_playback()
    }
    fn is_playing(&self) -> bool {
        self.inner.is_playing()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GateState::*;

    fn chunk(v: i16) -> Pcm {
        vec![v; 320]
    }
    fn speech(outs: &[Pcm]) -> Vec<i16> {
        outs.iter().flatten().copied().filter(|s| *s != 0).collect()
    }

    #[test]
    fn closed_emits_only_silence() {
        let mut g = GateCore::new(640);
        for i in 1..50 {
            let out = g.process(Closed, chunk(i));
            assert_eq!(out, vec![vec![0; 320]]);
        }
    }

    #[test]
    fn verify_then_open_releases_preroll_and_held_in_order() {
        let mut g = GateCore::new(640); // 2 chunks of pre-roll
        for i in 1..=5 {
            g.process(Closed, chunk(i));
        }
        assert_eq!(speech(&g.process(Verify, chunk(6))), Vec::<i16>::new());
        let out = g.process(Open, chunk(7));
        let firsts: Vec<i16> = out.iter().map(|c| c[0]).collect();
        assert_eq!(firsts, vec![4, 5, 6, 7]); // ring (4,5), held (6), live (7)
        assert_eq!(g.process(Hold, chunk(8)), vec![chunk(8)]);
    }

    #[test]
    fn rejected_verify_never_releases() {
        let mut g = GateCore::new(640);
        g.process(Closed, chunk(1));
        g.process(Verify, chunk(2));
        g.process(Verify, chunk(3));
        assert_eq!(speech(&g.process(Closed, chunk(4))), Vec::<i16>::new());
        // a later open only gets the fresh ring, not the rejected audio
        let out = g.process(Open, chunk(5));
        let firsts: Vec<i16> = out.iter().map(|c| c[0]).collect();
        assert_eq!(firsts, vec![4, 5]);
    }

    #[test]
    fn forced_open_from_closed_flushes_preroll() {
        let mut g = GateCore::new(320);
        g.process(Closed, chunk(1));
        g.process(Closed, chunk(2));
        let firsts: Vec<i16> = g.process(Open, chunk(3)).iter().map(|c| c[0]).collect();
        assert_eq!(firsts, vec![2, 3]);
    }

    #[tokio::test]
    async fn stream_is_silent_until_gate_opens() {
        let (gtx, grx) = watch::channel(Closed);
        let audio = GatedAudio::new(Arc::new(Scripted), grx, 0);
        let mut s = audio.capture_16k();
        assert_eq!(s.next().await.unwrap().unwrap(), vec![0; 320]);
        gtx.send_replace(Open);
        let mut got = s.next().await.unwrap().unwrap();
        while got.iter().all(|v| *v == 0) {
            got = s.next().await.unwrap().unwrap();
        }
        assert!(got.iter().all(|v| *v == 7));
    }

    struct Scripted;
    impl AudioBackend for Scripted {
        fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>> {
            futures::stream::repeat_with(|| Ok(vec![7i16; 320]))
                .then(|c| async move {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    c
                })
                .boxed()
        }
        fn play_24k(&self, _: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
            Box::pin(async { Ok(()) })
        }
        fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>> {
            Box::pin(async { Ok(()) })
        }
        fn is_playing(&self) -> bool {
            false
        }
    }
}
