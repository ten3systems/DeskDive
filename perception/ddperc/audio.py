"""Mic capture into a local pre-roll ring, WebRTC VAD, and utterance release.

Audio never leaves this process unless the gate is OPEN/HOLD. For the spike,
released utterances are written as WAV files so you can check that the first
syllable survives; the DeskDive integration will stream them to the Speech role.
"""
from __future__ import annotations

import queue
import time
import wave
from collections import deque
from pathlib import Path
from typing import Optional

RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = RATE * FRAME_MS // 1000


class Mic:
    def __init__(self, device: Optional[str | int] = None, preroll_ms: int = 2000, vad_mode: int = 2):
        import sounddevice as sd
        import webrtcvad

        self._vad = webrtcvad.Vad(vad_mode)
        self._q: "queue.Queue[tuple[int, bytes]]" = queue.Queue()
        self._ring: deque[bytes] = deque(maxlen=max(1, preroll_ms // FRAME_MS))
        self._utt: Optional[list[bytes]] = None
        self._stream = sd.RawInputStream(
            samplerate=RATE, blocksize=FRAME_SAMPLES, channels=1, dtype="int16", device=device, callback=self._cb
        )

    def _cb(self, indata, frames, time_info, status) -> None:  # audio thread
        self._q.put((int(time.monotonic() * 1000), bytes(indata)))

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()

    def poll(self) -> list[tuple[int, bool]]:
        """Drain captured frames; returns (t_ms, is_speech) per frame."""
        out = []
        while True:
            try:
                t, pcm = self._q.get_nowait()
            except queue.Empty:
                return out
            if len(pcm) != FRAME_SAMPLES * 2:
                continue
            speech = self._vad.is_speech(pcm, RATE)
            if self._utt is not None:
                self._utt.append(pcm)
            else:
                self._ring.append(pcm)
            out.append((t, speech))

    def begin_utterance(self) -> None:
        if self._utt is None:
            self._utt = list(self._ring)  # pre-roll
            self._ring.clear()

    def discard_utterance(self) -> None:
        """Drop held audio without writing or releasing it."""
        self._utt = None

    def end_utterance(self, out_dir: Path) -> Optional[Path]:
        if self._utt is None:
            return None
        frames, self._utt = self._utt, None
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"utt-{time.strftime('%Y%m%d-%H%M%S')}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(b"".join(frames))
        return path
