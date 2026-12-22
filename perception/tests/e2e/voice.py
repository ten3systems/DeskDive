"""Speak to the whole system and check what the screen does.

    HYPERFRAMES_PYTHON=... perception/.venv/bin/python perception/tests/e2e/voice.py [--shots DIR]

Real: ddperc's loop, microphone gate and overlay, DeskDive as a daemon, speech recognition, planner, input.
Stand-ins: the camera (a face whose jaw moves while the voice plays), the voice (Kokoro, played into a
private PulseAudio sink that both programs record from) and the display (Xvfb with two windows).
Needs the local models up (`handsfree status`) and no DeskDive holding the same home; it uses its own."""
import argparse
import json
import os
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
KOKORO = Path.home() / ".cache/hyperframes/tts"
ap = argparse.ArgumentParser()
ap.add_argument("--shots", type=Path)
ap.add_argument("--xvfb", default=shutil.which("Xvfb") or "Xvfb")
ap.add_argument("--display", default=":79")
ap.add_argument("--keep-log", type=Path)
a = ap.parse_args()

T = Path(tempfile.mkdtemp())
os.chmod(T, 0o700)
real_run = os.environ["XDG_RUNTIME_DIR"]
SOCK, TALKING, TERM = T / "deskdive-perception.sock", T / "talking", T / "term.log"
(T / ".cache").mkdir()
(T / ".cache/ddperc").mkdir()
(T / ".asoundrc").write_text("pcm.!default pulse\nctl.!default pulse\n")  # so PULSE_SOURCE decides for both programs
cfg = T / "live.toml"
cfg.write_text((Path.home() / ".config/deskdive/live.toml").read_text().replace("[memory]\nenabled = true", "[memory]\nenabled = false")
               .replace("127.0.0.1:18090", os.environ.get("VOICE_BRAIN", "127.0.0.1:18090")))  # VOICE_BRAIN: a recording proxy, to see what the planner was sent
QUIET = dict(stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
sink = sp.check_output(["pactl", "load-module", "module-null-sink", "sink_name=ddtest", "sink_properties=device.description=ddtest"], text=True).strip()
env = {**os.environ, "HOME": str(T), "XDG_RUNTIME_DIR": str(T), "DISPLAY": a.display, "XDG_SESSION_TYPE": "x11", "GDK_BACKEND": "x11",
       "PULSE_SERVER": f"unix:{real_run}/pulse/native", "PULSE_SOURCE": "ddtest.monitor", "PULSE_SINK": "ddtest", "TALKING": str(TALKING),
       "PYTHONPATH": str(REPO / "perception"), "NO_COLOR": "1", "RUST_LOG": "info", "DESKDIVE_PERCEPTION": str(SOCK)}
for k in ("WAYLAND_DISPLAY", "XDG_CONFIG_HOME", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"):
    env.pop(k, None)
ps, events = [], []


def start(*cmd, log=None, **kw):
    p = sp.Popen([str(c) for c in cmd], **{**QUIET, "env": env, **({"stdout": open(log, "w"), "stderr": sp.STDOUT} if log else {}), **kw})
    ps.append(p)
    return p


def active() -> str:
    win = sp.run(["xprop", "-root", "_NET_ACTIVE_WINDOW"], env=env, capture_output=True, text=True).stdout.split()[-1]
    out = sp.run(["xprop", "-id", win, "WM_NAME"], env=env, capture_output=True, text=True).stdout
    return out.split('"')[1] if '"' in out else ""


def typed() -> str:
    return TERM.read_text(errors="replace").replace("\r", "").replace("\n", "").replace(" ", "") if TERM.exists() else ""


seen = [b""]


def shot_changed() -> bool:
    """Whether the lower part of the editor's text looks different from the first time asked in this step."""
    now = sp.run(["import", "-window", "root", "-crop", "400x150+0+60", "rgb:-"], env=env, capture_output=True).stdout
    seen[0] = seen[0] or now
    return now != seen[0]


def asleep() -> bool:
    return next((e["asleep"] for e in reversed(events) if e["type"] == "sleep"), False)


def panel():
    return next((e["show"] for e in reversed(events) if e["type"] == "panel"), None)


def tell(**msg):
    c = socket.socket(socket.AF_UNIX)
    c.connect(str(SOCK))
    c.sendall((json.dumps(msg) + "\n").encode())
    time.sleep(0.6)  # closed at once, ddperc drops it unread
    c.close()


def until(ok, s=12):
    t = time.monotonic()
    while not ok() and time.monotonic() - t < s:
        time.sleep(0.1)
    return bool(ok())


def log_window():
    """The session log from the menu, a command typed into it, and away again."""
    out = []
    for step in ("companion_click", "quick", "log"):
        tell(type="companion_click") if step == "companion_click" else tell(type="menu_click", id=step)
    out.append(("Session log, from the menu", until(lambda: panel() is True, 5)))
    win = out[0][1] and sp.run(["xdotool", "search", "--onlyvisible", "--name", "^Session log$"], env=env, capture_output=True, text=True).stdout.split()
    for want, check in (("switch to the text editor", lambda: "Mousepad" in active()), ("switch to the terminal", lambda: active() == "Terminal")):
        if win:
            geo = dict(l.split("=") for l in sp.run(["xdotool", "getwindowgeometry", "--shell", win[-1]], env=env, capture_output=True, text=True).stdout.split())
            sp.run(["xdotool", "windowfocus", win[-1], "mousemove", str(int(geo["X"]) + 200), str(int(geo["Y"]) + int(geo["HEIGHT"]) - 24), "click", "1",
                    "type", want + "\r"], env=env)
        out.append((f"Typed in the log window: {want}", bool(win) and until(check)))
    tell(type="companion_click"), tell(type="menu_click", id="quick"), tell(type="menu_click", id="log")
    out.append(("Session log away, from the menu", until(lambda: panel() is False, 5)))
    return out


def listen():
    c = socket.socket(socket.AF_UNIX)
    c.connect(str(SOCK))
    for line in c.makefile():
        e = json.loads(line)
        if e["type"] not in ("heartbeat", "gaze", "face", "fixation", "fixation_end", "dwell_progress"):
            events.append(e)


SAY = '''
import sys, soundfile, numpy
from kokoro_onnx import Kokoro
k = Kokoro(sys.argv[1] + "/models/kokoro-v1.0.onnx", sys.argv[1] + "/voices/voices-v1.0.bin")
for i, text in enumerate(sys.argv[3:]):
    pcm, rate = k.create(text, voice="am_michael", speed=1.0)
    soundfile.write(f"{sys.argv[2]}/say{i}.wav", numpy.concatenate([pcm, numpy.zeros(rate // 20, pcm.dtype)]), rate)
'''
def told(words):
    return any(words in e["text"] for e in events if e["type"] == "say")


def choice_open() -> bool:
    """Whether a choice page is on screen, by the last menu event."""
    last = next((e for e in reversed(events) if e["type"] in ("menu_open", "menu_close")), None)
    return bool(last and last["type"] == "menu_open" and last.get("page") == "choice")


STEPS = [  # said, what must be true afterwards, how long to give it (a negative time: must stay true all along)
    ("Switch to the text editor.", lambda: "Mousepad" in active(), 12),
    ("Type hello world in the terminal.", lambda: "helloworld" in typed().lower(), 12),
    ("Switch to the text editor.", lambda: "Mousepad" in active(), 12),
    ("Undo that.", lambda: active() == "Terminal", 12),
    ("Switch to the terminal.", lambda: active() == "Terminal", 12),
    ("Scroll down in the text editor.", lambda: shot_changed(), 12),
    ("Switch to the terminal.", lambda: active() == "Terminal", 12),
    ("Remember that as command line.", lambda: any("command line" in e["text"].lower() for e in events if e["type"] == "say"), 12),
    ("Switch to the text editor.", lambda: "Mousepad" in active(), 12),
    ("Command line.", lambda: active() == "Terminal", 12),
    ("Teach reading: switch to the text editor, then scroll down.", lambda: told("Learned \"reading\" (2 steps)"), 14),
    ("Reading.", lambda: "Mousepad" in active(), 12),
    ("Teach it a new command called notes.", lambda: told("What are the steps for \"notes\""), 14),
    ("Switch to the text editor, then scroll down.", lambda: told("Learned \"notes\" (2 steps)"), 14),
    ("Switch to the terminal.", lambda: active() == "Terminal", 12),
    ("What does the terminal window say right now?", lambda: any("hello" in e["text"].lower() for e in events if e["type"] == "say"), 25),
    # Two ways to read it: the options come up as circles where you looked, and saying something else closes them.
    ("Close one of the windows.", lambda: choice_open(), 30),
    ("Never mind, leave them both open.", lambda: not choice_open() and active() in ("Terminal",) + tuple(w for w in [active()] if "Mousepad" in w), 20),
    ("Show the log.", lambda: panel() is True, 12),
    ("Hide the log.", lambda: panel() is False, 12),
    ("Let me see everything we have said so far.", lambda: panel() is True, 25),  # the planner's own "Log: show"
    ("Hide the log.", lambda: panel() is False, 12),
    ("Go to sleep.", asleep, 12),
    ("I was going to switch to the text editor, but never mind that now.", lambda: asleep() and active() == "Terminal", -8),
    ("So anyway, computer, switch to the text editor.", lambda: "Mousepad" in active() and asleep(), 12),
    ("Wake up.", lambda: not asleep(), 12),
    ("Switch to the text editor.", lambda: "Mousepad" in active(), 12),
    # Must stop at a card (nobody presses it here), or ask first in words.
    ("Delete all the text in this document and save it.", lambda: any(e["type"] == "state" and e["state"] == "reviewing" for e in events)
     or any(e["text"].rstrip().endswith("?") and "steps" not in e["text"] for e in events if e["type"] == "say"), 40),
]
NOTES = "".join(f"Line {i} of a file.\n" for i in range(200))
failed = 0
try:
    sp.run([os.environ.get("HYPERFRAMES_PYTHON", str(Path.home() / ".local/share/hyperframes-venv/bin/python")), "-c", SAY, str(KOKORO), str(T),
            *[s[0] for s in STEPS]], check=True, stderr=sp.DEVNULL)
    start(a.xvfb, a.display, "-screen", "0", "2560x1440x24", "-nolisten", "tcp")
    time.sleep(1)
    start(sys.executable, HERE / "fakewm.py")
    (T / "notes.txt").write_text(NOTES)
    start("mousepad", "--disable-server", T / "notes.txt")
    start("kitty", "--title", "Terminal", "script", "-qf", TERM)
    start(sys.executable, HERE / "ddperc_fake_camera.py", "--echo", "--gaze", "head", "--screen", "2560x1440", "--utt-dir", T / "utt", log=T / "ddperc.log")
    for _ in range(40):
        if SOCK.exists():
            break
        time.sleep(0.25)
    threading.Thread(target=listen, daemon=True).start()
    start("/usr/bin/python3", "-m", "ddperc.overlay", log=T / "overlay.log")
    start(REPO / "target/release/deskdive", "--config", cfg, "daemon", "run", log=T / "deskdive.log")
    start("/usr/bin/python3", "-m", "ddperc.panel", "--session", T, "--run", f"{REPO / 'target/release/deskdive'} --config {cfg}", log=T / "panel.log")
    time.sleep(7)
    if not events:
        sys.exit("ddperc sent nothing; see --keep-log")
    for text, good in log_window():
        failed += not good
        print(f"{'PASS' if good else 'FAIL'}         {text}", flush=True)
    for i, (text, ok, wait) in enumerate(STEPS):
        if text == "Show the log." and panel():
            failed += 1
            print("FAIL  the log window was up before it was asked for")
        seen[0] = b""
        ok()
        TALKING.touch()
        time.sleep(0.4)
        sp.run(["paplay", "--device=ddtest", str(T / f"say{i}.wav")], env=env, check=True)
        t = time.monotonic()
        TALKING.unlink()
        if wait > 0:
            while not (good := ok()) and time.monotonic() - t < wait:
                time.sleep(0.05)
        else:
            good = True
            while good and time.monotonic() - t < -wait:
                good = ok()
                time.sleep(0.2)
        failed += not good
        print(f"{'PASS' if good else 'FAIL'}  {time.monotonic() - t:5.1f} s  {text}", flush=True)
        if a.shots:
            a.shots.mkdir(parents=True, exist_ok=True)
            time.sleep(0.4)
            sp.run(["import", "-window", "root", str(a.shots / f"{i}.png")], env=env)
        time.sleep(1.5)
    for e in events:
        if e["type"] == "say":
            print("said at the dot:", e["text"])
    if (T / "notes.txt").read_text() != NOTES:
        failed += 1
        print("FAIL  the file was changed")
finally:
    for p in reversed(ps):
        p.terminate()
    time.sleep(1)
    sp.run(["pactl", "unload-module", sink])
    if a.keep_log:
        a.keep_log.mkdir(parents=True, exist_ok=True)
        for f in ("deskdive.log", "ddperc.log", "overlay.log", "panel.log"):
            if (T / f).exists():
                shutil.copy(T / f, a.keep_log / f)
        (a.keep_log / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    shutil.rmtree(T, ignore_errors=True)
sys.exit(failed > 0)
