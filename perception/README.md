# ddperc: DeskDive perception sidecar (spike)

Webcam face signals, gaze dwell and a speak-intent mic gate, published as NDJSON
events on a local Unix socket for the DeskDive daemon to consume. Display-server
agnostic: the default gaze source is head pose from the webcam, so it behaves the
same on X11 and on any Wayland compositor. Plan:
https://claude.ai/artifact/VGcuUxBjrv6FLBquR9Y7Cb

## Run

Prerequisite: PortAudio for the mic (`sudo apt install libportaudio2`, or your distro's equivalent).

```sh
cd perception
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'
pytest -q                      # pure-logic tests, no camera needed
ddperc --preview --echo        # downloads the MediaPipe model on first run
```

In the preview: look at screen centre and press `c` to calibrate the head pointer,
`space` forces the mic gate open/closed, `q` quits. The orange box on the minimap is
the companion (activation) target; hold your gaze on it for 400 ms to fire `dwell`.

Watch events from another terminal:

```sh
socat - UNIX-CONNECT:$XDG_RUNTIME_DIR/deskdive-perception.sock
```

Useful flags: `--screen 3840x2160`, `--companion x,y,w,h`, `--gaze mouse-x11` (X11 only),
`--gaze talon` (Tobii via Talon, see below), `--camera /dev/video2`, `--mic <device>`, `--no-audio`,
`--feature-log feats.jsonl` (per-frame blendshapes for tuning the gate offline).

## What to check in the spike

1. **Mic gate**: say something after a pause. Each released utterance lands in
   `~/.cache/ddperc/utterances/`. Listen to the first word: the 1 s pre-roll should
   mean nothing is clipped. Count false opens (yawns, chewing, talking to someone off
   screen) and misses.
2. **Dwell**: does the head pointer land on the companion corner reliably, and does
   400 ms feel right?
3. **Latency/CPU**: the `fps` field in `face` events. MediaPipe runs on CPU; measured 24 to 28 fps
   with an MX Brio on TURBO.

## Events

| type | fields |
| --- | --- |
| `face` (10 Hz) | `present`, `yaw`, `pitch`, `intent`, `top` (strongest blendshapes), `fps` |
| `gate` | `state` (`closed`/`armed`/`open`/`hold`), `prev`, `reason`, `score` |
| `utterance` | `path` (WAV, 16 kHz mono) |
| `fixation`, `fixation_end` | `x`, `y`, `ms` |
| `dwell_progress`, `dwell`, `dwell_cancel` | `target`, `p` |

## Tobii 4C

`scripts/tobii-check.sh` checks USB enumeration, kernel messages, udev rules, any
Tobii engine, and Talon. The 4C's IR lights stay off until something subscribes to
gaze, so dark LEDs on Linux are expected until Talon (or an engine) is running.

**Via Talon.** Talon ships its own Linux driver for the 4C. Copy
`talon/ddperc_gaze.py` into `~/.talon/user/`, start Talon, then run
`ddperc --gaze talon --preview`. The script forwards normalised gaze over UDP to
127.0.0.1:47811 (`--talon-port` to change). The Talon side is untested; if
Talon's log shows an error from that script, send it over.
