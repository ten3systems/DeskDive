"""ddperc: perception sidecar spike.

  ddperc --preview                 # webcam + mic, head-pointer gaze, debug window
  ddperc --gaze mouse-x11 --echo   # X11 dev fallback, print events to stdout
  socat - UNIX-CONNECT:$XDG_RUNTIME_DIR/deskdive-perception.sock   # watch events
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from .events import EventBus
from .calibrate import Recalibration
from .focus import TRIGGERS, ClickTrigger, FaceTriggers, input_idle
from .gaze import UdpGaze, DwellTarget, FixationDetector, HeadPointer, LearnedOffset, Rect, PolyCorrection, Smoother, TobiifreeGaze, X11Mouse, x11_available
from .intent import Gate, IntentConfig, MicGate
from .menu import MenuConfig, RadialMenu, Settings
from .reading import Line, Reader
from .sleep import Hotkey, ScreenLock, Sleeper
from .windows import CachedLocator, detect as detect_windows

TICK_S = 1 / 60
# DeskDive treats ~1 s without any event as a dead sidecar and closes the mic,
# so a frozen (SIGSTOP, hung) ddperc can't leave it open.
HEARTBEAT_MS = 250
FACE_EMIT_MS = 100
WAKE_MS = 1500  # look at the dot this long to wake it


_hinted = [-1e9]


def dropped_hint(reason: str, now_s: float, every_s: float = 10.0) -> bool:
    """Whether to say at the dot that speech was dropped: only when the jaw moved a little
    (likely you, quietly), never for a still face (a video or someone else), at most every 10 s."""
    try:
        jaw = float(reason.split("jaw_unconfirmed=")[1])
    except (IndexError, ValueError):
        return False
    if jaw < 0.04 or now_s - _hinted[0] < every_s:
        return False
    _hinted[0] = now_s
    return True


def parse_rect(s: str) -> Rect:
    x, y, w, h = (int(v) for v in s.split(","))
    return Rect(x, y, w, h)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ddperc")
    ap.add_argument("--camera", default="0", help="index or device path")
    ap.add_argument("--screen", default="5120x1440", help="WxH of the gaze coordinate space (default: Dave's ultrawide desktop)")
    ap.add_argument("--gaze", choices=["head", "tobiifree", "mouse-x11", "none"], default="head")
    ap.add_argument("--companion", type=parse_rect, help="x,y,w,h of the activation target (default: where you last dragged it, else bottom-right 96px)")
    ap.add_argument("--gaze-port", type=int, default=47811, help="UDP port the tobiifree bridge sends to")
    ap.add_argument("--gaze-correction", type=Path, help="JSON polynomial correction for tobiifree gaze (local, per rig/person)")
    ap.add_argument("--activation-px", type=int, default=240,
                    help="gaze activation zone around the companion; larger than the 96 px sprite to absorb tracker error")
    ap.add_argument("--menu", type=Path, help="radial menu items/layout JSON (default: dictate, mute, pause, stop, sleep)")
    ap.add_argument("--no-menu", action="store_true", help="companion dwell only emits `dwell`, no fly-out")
    ap.add_argument("--no-windows", action="store_true", help="don't look up the window under each fixation")
    ap.add_argument("--gaze-hz", type=int, default=30, help="rate of `gaze` events for the overlay's gaze dot (0 = off)")
    ap.add_argument("--dwell-ms", type=int, help="time to look at the companion before the menu opens (default: the time set in the menu, else 900)")
    ap.add_argument("--settings", type=Path, default=Path.home() / ".config/ddperc/settings.json", help="where the menu's Settings page saves")
    ap.add_argument("--arm-threshold", type=float, default=IntentConfig.arm_threshold, help="speak-intent score that arms the mic gate")
    ap.add_argument("--verify-jaw", type=float, default=IntentConfig.verify_jaw,
                    help="jawOpen that must be reached within --verify-ms of speech before audio is released")
    ap.add_argument("--verify-ms", type=int, default=IntentConfig.verify_ms, help="0 disables the jaw check")
    ap.add_argument("--preroll-ms", type=int, default=2000, help="local audio kept before the gate opens (released with the utterance)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--mic", default=None, help="sounddevice input device (default: the microphone set in the menu, else the system default)")
    ap.add_argument("--utt-dir", type=Path, default=Path.home() / ".cache/ddperc/utterances")
    ap.add_argument("--hands", action="store_true", help="hand gestures (swipe, flick, thumb up/down) via MediaPipe Gesture Recognizer")
    ap.add_argument("--no-head-gestures", action="store_true", help="don't detect nod / shake")
    ap.add_argument("--mirrored", action="store_true", help="the camera image is mirrored (flips swipe directions)")
    ap.add_argument("--gestures", type=Path, help='JSON {"gesture": "intent" or null} overriding the default gesture->intent map')
    ap.add_argument("--no-expression", action="store_true", help="don't publish the live expression state")
    ap.add_argument("--feature-log", type=Path, help="append per-frame features (jsonl) for offline tuning")
    ap.add_argument("--away-s", type=float, default=20, help="sleep after this long with no face and no eyes (0 = never)")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--echo", action="store_true", help="also print events to stdout")
    a = ap.parse_args(argv)
    os.umask(0o077)  # utterances and feature logs are personal

    sw, sh = (int(v) for v in a.screen.lower().split("x"))
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ddperc"

    from .face import GESTURE_URL, FaceTracker, ensure_model, share_device
    from .gestures import DEFAULT_INTENTS, AnswerGesture, HandConfig, HandGestures, HeadGestures

    camera: int | str = int(a.camera) if a.camera.isdigit() else a.camera
    share = share_device()
    if share:
        print(f"sharing the camera as {share} for video calls")
    face = FaceTracker(ensure_model(cache), camera, gesture_model=ensure_model(cache, GESTURE_URL) if a.hands else None,
                       share=share)
    intents = dict(DEFAULT_INTENTS)
    if a.gestures:
        intents.update(json.loads(a.gestures.read_text()))
    head_g = None if a.no_head_gestures else HeadGestures()
    hand_g = HandGestures(HandConfig(mirrored=a.mirrored)) if a.hands else None
    last_hand_t = -1
    face.start()

    head = HeadPointer(sw, sh)
    source = None
    if a.gaze == "head":
        source = head
    elif a.gaze == "tobiifree":
        corr = PolyCorrection.load(str(a.gaze_correction)) if a.gaze_correction and a.gaze_correction.exists() else None
        if a.gaze_correction and not corr:
            print(f"no gaze correction at {a.gaze_correction} yet; Settings > Recalibrate makes one")
        source = TobiifreeGaze(sw, sh, a.gaze_port, corr)
    elif a.gaze == "mouse-x11":
        if not x11_available():
            raise SystemExit("mouse-x11 needs an X11 session; use --gaze head on Wayland")
        source = X11Mouse()

    menu_cfg = MenuConfig.load(a.menu) if a.menu else MenuConfig()
    settings = Settings(pick_ms=menu_cfg.petal_dwell_ms, path=a.settings)
    settings.restore()
    companion = a.companion or Rect(*(settings.dot or (sw - 96 - 24, sh - 96 - 64)), 96, 96).kept_inside(sw, sh)

    bus = EventBus(echo=a.echo)
    bus.start()

    from .audio import Mic, open_source, sources

    mic = None

    def start_mic() -> None:
        nonlocal mic
        if a.mic is None and settings.mic in (known := dict(sources())):
            mic = open_source(settings.mic, a.preroll_ms)
            bus.emit("mic", sticky="mic", source=settings.mic, label=known[settings.mic])
        else:
            if a.mic is None and settings.mic:
                print(f"microphone {settings.mic} is not connected; using the system default")
            mic = Mic(a.mic, preroll_ms=a.preroll_ms)
            mic.start()
            bus.emit("mic", sticky="mic", source=None, label=a.mic)

    if not a.no_audio:
        start_mic()

    def use_mic(name: str) -> None:
        nonlocal mic
        if mic is None:
            return
        try:
            new = open_source(name, a.preroll_ms)
        except Exception as e:  # PortAudio raises its own types
            print(f"microphone {name} did not open: {e}")
            if settings.mic:
                os.environ["PULSE_SOURCE"] = settings.mic
            return
        mic.stop()
        mic = new
        settings.mic = name
        settings.save()
        bus.emit("mic", sticky="mic", source=name, label=dict(sources()).get(name))

    def new_gate() -> MicGate:
        return MicGate(IntentConfig(arm_threshold=a.arm_threshold, verify_jaw=a.verify_jaw, verify_ms=a.verify_ms))

    def new_smoother() -> Smoother:
        return Smoother(min_cutoff=0.8, beta=0.02)

    gate = new_gate()
    smooth = new_smoother()
    fix = FixationDetector()
    offset = LearnedOffset() if a.gaze == "tobiifree" else None
    activation = companion.grown_to(a.activation_px)
    if a.dwell_ms is not None:
        settings.open_ms = a.dwell_ms
    dwell = DwellTarget("companion", activation, dwell_ms=settings.open_ms)
    menu = None if a.no_menu else RadialMenu(menu_cfg, activation, (sw, sh), settings, mics=sources, on_mic=use_mic)
    answer_g = AnswerGesture()
    last_gaze_emit = 0
    win_src = None if a.no_windows else detect_windows()
    locator = CachedLocator(win_src) if win_src else None
    last_window_id = None
    looked_at = None  # window under the current fixation
    reader = Reader() if menu and locator else None  # it has to know which window the text is in
    if menu and reader:
        menu.reading = False
    face_t = FaceTriggers() if menu and locator else None
    idle = input_idle() if face_t and mic else None
    click_t = ClickTrigger(idle) if idle else None
    if menu:
        menu.can_recalibrate = a.gaze == "tobiifree"
    if face_t:
        menu.triggers = [f for f in TRIGGERS if f != "click" or click_t]
    looks: deque[tuple[int, float, float]] = deque(maxlen=50)  # recent fixations: start, x, y
    print(f"events: {bus.path}  windows={locator.name if locator else 'off'}  gaze={a.gaze}  companion={companion}  activation={a.activation_px}px")

    def emit_companion() -> None:
        bus.emit("companion", sticky="companion", sprite=[companion.x, companion.y, companion.w, companion.h],
                 zone=[activation.x, activation.y, activation.w, activation.h], screen=[sw, sh], hints=settings.hints, theme=settings.theme)

    def on_client(msg: dict) -> None:
        """The overlay says the dot is being dragged (`done` false) or was dropped; DeskDive
        heard "go to sleep"; or `ddperc-sleep` was run."""
        nonlocal companion, activation, dragging, last_progress
        kind = msg.get("type")
        if kind == "sleep":
            go_to_sleep("voice")
        elif kind == "mode" and menu:  # DeskDive says which execution mode it is in
            menu.mode = str(msg.get("mode", "standard"))
            menu.cfg.agents = [n for n in msg.get("agents") or [] if isinstance(n, str) and n]  # coding agents it can start
            bus.emit("mode", sticky="mode", mode=menu.mode, wake_word=msg.get("wake_word"))
        elif kind == "state":  # what DeskDive is doing, for the dot and the Pause and Mute labels
            state, muted = str(msg.get("state", "")), bool(msg.get("muted"))
            if menu:
                menu.paused, menu.muted = state in ("paused", "terminated"), muted
            bus.emit("state", sticky="state", state=state, muted=muted)
            if menu and menu.page == "choice" and menu.is_open and state == "running":  # answered some other way
                on_menu([menu.close("moved_on")])
        elif kind == "panel":  # DeskDive, the planner or the window itself: show or hide the session log
            if menu:
                menu.panel = bool(msg.get("show"))
            bus.emit("panel", sticky="panel", show=bool(msg.get("show")))
        elif kind == "say" and isinstance(msg.get("text"), str):
            long = {"all": msg["text"][:4000]} if len(msg["text"]) > 400 else {}  # the box is small; the log window isn't
            bus.emit("say", text=msg["text"][:400], **long)
        elif kind == "choices" and isinstance(msg.get("options"), list):  # DeskDive needs you to pick
            options = [str(o) for o in msg["options"] if str(o).strip()]
            at = msg.get("at")
            at = (int(at[0]), int(at[1])) if isinstance(at, list) and len(at) == 2 else None
            if not menu or sleeper.asleep or recal or not options or (menu.is_open and menu.page == "question"):
                bus.emit("say", text=f"{msg.get('question', '')} Say one: {', '.join(options)}"[:400])
            else:
                if menu.is_open:
                    on_menu([menu.close("choices")])
                on_menu([menu.choose(str(msg.get("question", "")), options, at, now)])
        elif kind == "targets" and isinstance(msg.get("targets"), list) and not recal and not sleeper.asleep:
            if menu and menu.is_open:
                on_menu([menu.close("targets")])
            on_menu(picker.open(msg["targets"], now))
        elif kind == "sleep_toggle":
            toggle_sleep()
        elif kind == "calibration_cancel" and recal:
            bus.emit("calibration", sticky="calibration", **recal.cancel())
        elif kind == "companion_click" and not recal:  # the mouse, for when the eyes can't
            if sleeper.asleep:
                wake_up("click")
            elif menu and not menu.is_open:
                on_menu([menu.open(now, mouse=True)])
        elif kind == "menu_click" and menu and not recal and not sleeper.asleep:
            on_menu(menu.click(str(msg.get("id", "")), now))
        if msg.get("type") != "companion_move":
            return
        try:
            x, y = int(msg["x"]), int(msg["y"])
        except (KeyError, ValueError, TypeError):
            return
        if menu and menu.is_open:
            return
        dragging = 0 if msg.get("done") else now
        companion = Rect(x, y, companion.w, companion.h).kept_inside(sw, sh)
        activation = companion.grown_to(a.activation_px)
        dwell.move_to(activation)
        wake_dwell.move_to(activation)
        last_progress = 1.0  # as after firing: nothing to show until gaze has left the dot
        if menu:
            menu.move_to(activation)
        if msg.get("done"):
            settings.dot = (companion.x, companion.y)
            settings.save()
            emit_companion()

    hints_shown = [(settings.hints, settings.theme)]
    from .confidence import QuestionWatch
    from .menu import MORE
    from .overlay_draw import OverlayState, title_rect
    from .prosody import Voice
    from .targets import TargetPicker

    voice = Voice(Path.home() / ".cache/ddperc/voice-average.json")
    watch: QuestionWatch | None = None
    watch_said = False
    brows = [False]

    def judge(kind: str, **fields) -> None:
        """Keep every guess with its outcome (numbers only, on this machine), to tune the thresholds later."""
        with (Path.home() / ".cache/ddperc/guesses.jsonl").open("a") as g:
            g.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **fields}) + "\n")

    def on_voice() -> None:
        """You stopped speaking: how did it sound? Only named cues leave, and only if you switched them on."""
        heard = voice.hear(mic.heard())
        if heard is None:
            return
        judge("voice", brows_down=brows[0], **heard)
        cues = [*heard["cues"], *(["brows down"] if brows[0] else [])]
        if settings.cues and cues:
            bus.emit("affect", cues=cues, unsure=heard["unsure"])

    def watch_question() -> None:
        nonlocal watch, watch_said
        q = menu.question
        if q is None:
            return
        shown = OverlayState(screen=(sw, sh), petals=[{"rect": (p.rect.x, p.rect.y, p.rect.w, p.rect.h)} for p in menu.petals])
        watch = QuestionWatch(title_rect(shown, 14.5 * len(q[1])), [p["rect"] for p in shown.petals], len(q[1].split()), now)
        watch_said = False


    picker = TargetPicker()
    dragging = 0  # when the dot was last reported moving; looking at it then must not open the menu
    emit_companion()
    flog = a.feature_log.open("a") if a.feature_log else None

    from .expression import ExpressionTracker

    expr = None if a.no_expression else ExpressionTracker()
    last_face_t = -1
    last_heartbeat = 0
    last_face_emit = 0
    last_progress = 0.0
    gaze_pt = None

    def on_menu(events) -> None:
        nonlocal watch
        for mev in events:
            if mev.type in ("menu_open", "menu_close"):
                bus.emit(mev.type, sticky="menu", **mev.fields)
                if mev.type == "menu_open":
                    on_menu(picker.close("menu"))
                    watch_question()
            else:
                bus.emit(mev.type, **mev.fields)
            if mev.type == "menu_select" and mev.fields["id"] == "dictate":
                on_gate(gate.dictate(now))
            if mev.type == "menu_select" and mev.fields["id"] == "log":
                menu.panel = not menu.panel
                bus.emit("panel", sticky="panel", show=menu.panel)
            if mev.type == "menu_select" and mev.fields["id"] == "reading" and reader:
                reading(not reader.on, "menu")
            if mev.type == "menu_select" and mev.fields["id"] == "sleep":
                go_to_sleep("menu")
            if mev.type == "menu_answer" and watch:
                score, why = watch.state(now, brows[0])
                judge("question", id=mev.fields["id"], yes=mev.fields["yes"], by=mev.fields["by"], sure=score, why=why, ms=now - watch.t0,
                      read=watch.coverage, lookbacks=watch.lookbacks, checks=watch.checks, more=watch_said)
                watch = None
            if mev.type == "menu_answer" and mev.fields["id"] == "mode:standard" and mev.fields["yes"]:
                bus.emit("menu_select", id="mode:standard", label="Standard")
            if mev.type == "menu_answer" and mev.fields["id"] == "recalibrate" and mev.fields["yes"]:
                start_recal()
            if mev.type == "menu_answer" and mev.fields["id"] == "reading" and reader:
                reader.offered(offered_in, mev.fields["yes"], mev.fields["by"], now)
                if reader.on:
                    reading(True, mev.fields["by"], offered_in)
        dwell.dwell_ms = settings.open_ms
        if (settings.hints, settings.theme) != hints_shown[0]:
            hints_shown[0] = (settings.hints, settings.theme)
            emit_companion()

    offered_in = ""  # id of the window reading mode was last offered for

    def reading(on: bool, by: str, window_id: str | None = None) -> None:
        reader.switch(on, now, window_id)
        menu.reading = on
        bus.emit("reading", sticky="reading", on=on, by=by)

    def on_read(what: str, line: Line) -> None:
        nonlocal offered_in
        w = line.window
        if what == "scroll":
            bus.emit("reading_scroll", ticks=-1, x=round((line.x0 + line.x1) / 2), y=round(line.y),
                     area=[round(line.x0), w.y, round(line.x1 - line.x0), w.h])
        elif not menu.question_covers(Rect(round(line.x0), round(line.y) - 100, round(line.x1 - line.x0), 400)):  # where you'll read meanwhile
            offered_in = w.id
            on_menu([menu.ask("reading", "Scroll for you while you read?", lambda yes: None, now, timeout_ms=8000)])

    def on_gesture(g) -> None:
        intent = intents.get(g.gesture)
        bus.emit("gesture", gesture=g.gesture, intent=intent, **g.detail)
        if intent == "sleep":
            go_to_sleep("gesture")

    def on_focus(by: str, since: int) -> None:
        """Ask for focus on the window you were looking at just before the wink (or other trigger) began."""
        at = next(((x, y) for t, x, y in reversed(looks) if t <= since - 80), None)
        w = locator.at(*at) if at and not menu.is_open else None
        if w and not w.focused:
            bus.emit("focus_window", id=w.id, app=w.app, title=w.title, by=by)

    sleeper = Sleeper(int(time.monotonic() * 1000), away_ms=int(a.away_s * 1000) or 1 << 60)
    lock = ScreenLock()
    hotkey = Hotkey()
    if not lock.service:
        print("can't tell when the screen locks here: lock it and ddperc stays awake until you're away")
    if not hotkey.works:
        print("Super+Escape is not available here; bind a key to ddperc-sleep instead")
    wake_dwell = DwellTarget("wake", activation, dwell_ms=WAKE_MS)
    face_ms = 0  # when a face was last there

    def say_sleep() -> None:
        bus.emit("sleep", sticky="sleep", asleep=sleeper.asleep, by=sleeper.by, locked=sleeper.locked)

    say_sleep()

    recal = None  # a recalibration in progress
    recal_end = 0  # when to take its last message off the screen

    def start_recal() -> None:
        nonlocal recal
        if recal or not isinstance(source, UdpGaze):
            return
        if gate.state != Gate.CLOSED:
            on_gate(gate.force(now, False))
        if reader and reader.on:
            reading(False, "calibration")
        recal = Recalibration(source, now)

    def while_recalibrating() -> None:
        """Show the dots; at the end, use and keep what it found."""
        nonlocal recal, recal_end, offset, fix, last_progress
        sleeper.seen_ms = now  # following the dots: someone is there
        ev = recal.step(now)
        if ev:
            bus.emit("calibration", sticky="calibration", **ev)
        if mic:
            mic.poll()  # nobody is talking to it now
        if not recal.finished:
            return
        if recal.changed:
            source.correction = recal.correction
            path = a.gaze_correction or Path.home() / ".config/ddperc/gaze-corr.json"
            if recal.correction:
                c = recal.correction
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"w_mm": c.w, "h_mm": c.h, "x": [round(v, 4) for v in c.cx], "y": [round(v, 4) for v in c.cy]}))
            elif path.exists():
                path.rename(path.with_suffix(".json.old"))  # it belonged to the calibration before
            offset = LearnedOffset() if offset else None
        fix = FixationDetector()
        dwell.move_to(activation)
        last_progress = 1.0
        recal, recal_end = None, now + 4000

    def go_to_sleep(by: str) -> None:
        nonlocal mic, last_progress, recal
        if not sleeper.sleep(by):
            return
        if recal:
            bus.emit("calibration", sticky="calibration", **recal.cancel())
            recal = None
        say_sleep()  # first, so nothing sent before it acts any more
        if mic:
            mic.discard_utterance()
        if gate.state != Gate.CLOSED:
            on_gate(gate.force(now, False))
        if mic:
            mic.stop()
            mic = None
        while menu and menu.is_open:  # the timing page asks first; that's a no
            on_menu(menu.cancel(now, "sleep"))
        on_menu(picker.close("sleep"))
        if reader and reader.on:
            reading(False, "sleep")
        bus.forget("expression", "gaze_window")
        face.slow = True
        wake_dwell.move_to(activation)
        last_progress = 1.0

    def wake_up(by: str) -> None:
        """Start afresh: whatever was half done before the sleep is gone, and the mic waits for you to speak."""
        nonlocal gate, smooth, fix, hand_g, head_g, answer_g, face_t, click_t, looked_at, last_window_id, gaze_pt, last_progress
        if not sleeper.wake(now):
            return
        gate, smooth, fix, answer_g = new_gate(), new_smoother(), FixationDetector(), AnswerGesture()
        hand_g = hand_g and HandGestures(hand_g.cfg)
        head_g = head_g and HeadGestures()
        face_t = face_t and FaceTriggers()
        click_t = click_t and ClickTrigger(idle)
        looks.clear()
        looked_at = last_window_id = gaze_pt = None
        bus.received()
        face.latest_hand = None
        face.slow = False
        if not a.no_audio:
            try:
                start_mic()
            except Exception as e:  # PortAudio raises its own types
                print(f"the microphone did not open: {e}")
        dwell.move_to(activation)
        last_progress = 1.0
        bus.emit("sleep", sticky="sleep", asleep=False, by=by, locked=False)

    def toggle_sleep() -> None:
        if sleeper.asleep:
            wake_up("hotkey")
        else:
            go_to_sleep("hotkey")

    def while_asleep() -> None:
        """Watch only for someone looking at the dot."""
        nonlocal face_ms, last_progress
        f = face.latest
        if f and f.present:
            face_ms = f.t_ms
        s = source.sample(now) if source else None
        if f:
            head.update(f.t_ms, f.yaw, f.pitch)
        if not s:
            return
        s = smooth(s)
        if offset:
            s = offset(s)
        if now - face_ms > 1500 or now - dragging < 2000 or sleeper.locked:
            s = replace(s, valid=False)
        progress, fired = wake_dwell.push(s)
        if fired:
            wake_up("look")
        elif progress > 0 and abs(progress - last_progress) >= 0.1:
            bus.emit("dwell_progress", target=wake_dwell.name, p=round(progress, 2))
            last_progress = progress
        elif progress == 0 and last_progress > 0:
            bus.emit("dwell_cancel", target=wake_dwell.name)
            last_progress = progress

    def on_gate(ev) -> None:
        if ev is None:
            return
        bus.emit("gate", sticky="gate", state=ev.state.value, prev=ev.prev.value, reason=ev.reason, score=round(gate.score, 3))
        if mic and ev.state in (Gate.VERIFY, Gate.OPEN) and ev.prev in (Gate.ARMED, Gate.CLOSED):
            mic.begin_utterance()  # VERIFY: captured with pre-roll, held back until jaw confirms
        if mic and ev.state == Gate.CLOSED and ev.prev == Gate.VERIFY:
            mic.discard_utterance()  # head turn / foreign speech: held audio is dropped unreleased
            bus.emit("utterance_discarded", reason=ev.reason)
            if dropped_hint(ev.reason, time.monotonic()):
                bus.emit("say", text="I heard talking but didn't see your mouth move, so I ignored it. Face the camera and try again.")
        if mic and ev.state == Gate.HOLD:
            on_voice()
        if mic and ev.state == Gate.CLOSED and ev.prev in (Gate.OPEN, Gate.HOLD):
            p = mic.end_utterance(a.utt_dir)
            if p:
                bus.emit("utterance", path=str(p), **mic.last)
                if menu and menu.paused:  # DeskDive isn't listening: without this it just looks broken
                    bus.emit("say", text="I'm paused, so I didn't take that. Look at the dot and pick Carry on.")
        if mic and ev.state == Gate.CLOSED and ev.prev == Gate.ARMED:
            pass  # false arm: nothing was ever released

    try:
        while True:
            t0 = time.monotonic()
            now = int(t0 * 1000)
            if now - last_heartbeat >= HEARTBEAT_MS:
                last_heartbeat = now
                bus.emit("heartbeat", gate=gate.state.value)
            for msg in bus.received():
                on_client(msg)
            if lock.locked != sleeper.locked:
                sleeper.locked = lock.locked
                if sleeper.locked:
                    if sleeper.asleep:
                        sleeper.sleep("lock")
                        say_sleep()
                    else:
                        go_to_sleep("lock")
                elif sleeper.by == "lock":
                    wake_up("unlock")
                else:
                    say_sleep()
            if hotkey.pressed():
                toggle_sleep()
            if sleeper.away(now):
                go_to_sleep("away")
            if recal_end and now > recal_end:
                recal_end = 0
                bus.emit("calibration", sticky="calibration", phase="end")
            if sleeper.asleep:
                while_asleep()
                time.sleep(TICK_S)
                continue
            if recal:
                while_recalibrating()
                time.sleep(TICK_S)
                continue
            f = face.latest
            if f and f.present and now - f.t_ms < 1000:
                sleeper.seen_ms = face_ms = now
            if f and f.t_ms != last_face_t:
                last_face_t = f.t_ms
                head.update(f.t_ms, f.yaw, f.pitch)
                on_gate(gate.on_face(f))
                if menu and menu.asking:
                    said = answer_g.push(f.t_ms, f.yaw, f.pitch, f.present and not gate.talking_recently(f.t_ms))
                    if said:
                        on_menu(menu.answer(said == "nod", said))
                else:
                    answer_g.reset()
                if face_t and settings.focus:
                    asked = face_t.push(f.t_ms, f.blend, f.pitch, f.present and not gate.talking_recently(f.t_ms),
                                        bool(gaze_pt and gaze_pt.valid), set(settings.focus))
                    if asked:
                        on_focus(*asked)
                if head_g:
                    gev = head_g.push(f.t_ms, f.yaw, f.pitch, f.present, suppressed=gate.talking_recently(f.t_ms))
                    if gev:
                        on_gesture(gev)
                if expr:
                    xev = expr.push(f, talking=gate.talking_recently(f.t_ms))
                    if xev:
                        brows[0] = "brow_down" in xev.groups
                        bus.emit("expression", sticky="expression", **xev.fields())
                if flog:
                    flog.write(json.dumps({"kind": "face", "t": f.t_ms, "present": f.present, "yaw": f.yaw, "pitch": f.pitch, "blend": f.blend, "gate": gate.state.value}) + "\n")
                if now - last_face_emit >= FACE_EMIT_MS:
                    last_face_emit = now
                    top = sorted(f.blend.items(), key=lambda kv: -kv[1])[:6] if f.present else []
                    bus.emit("face", present=f.present, yaw=round(f.yaw, 1), pitch=round(f.pitch, 1),
                             intent=round(gate.score, 3), top={k: round(v, 2) for k, v in top}, fps=round(face.fps, 1))
            hand = face.latest_hand
            if hand_g and hand and hand[0] != last_hand_t:
                last_hand_t = hand[0]
                if flog:
                    hs = hand[1]
                    flog.write(json.dumps({"kind": "hand", "t": hand[0], "hand": None if hs is None else {
                        "x": round(hs.x, 4), "y": round(hs.y, 4), "open": hs.open, "gesture": hs.gesture,
                        "score": round(hs.score, 3)}, "talking": gate.talking_recently(hand[0])}) + "\n")
                gev = hand_g.push(hand[0], hand[1], suppressed=gate.talking_recently(hand[0]))
                turned = menu.scroll(1 if gev.gesture == "flick_up" else -1, now) if menu and gev and gev.gesture.startswith("flick_") else []
                if menu and gev and gev.gesture == "swipe_left":
                    turned = menu.cancel(now) or picker.close("swipe_left")
                on_menu(turned)
                if gev and not turned and not (menu and menu.is_open):  # with the menu open a hand only works the menu
                    on_gesture(gev)
            if sleeper.asleep:
                continue
            if mic:
                for t, speech in mic.poll():
                    if flog:
                        flog.write(json.dumps({"kind": "vad", "t": t, "speech": speech}) + "\n")
                    on_gate(gate.on_vad(t, speech))
                if click_t and "click" in settings.focus:
                    for t, pcm in mic.frames:
                        asked = click_t.push(t, pcm, gate.talking_recently(t))
                        if asked:
                            on_focus(*asked)
            elif gate.state in (Gate.ARMED, Gate.VERIFY):
                on_gate(gate.on_vad(now, False))
            if source:
                s = source.sample(now)
                if s:
                    s = smooth(s)
                    if offset:
                        s = offset(s)
                    gaze_pt = s
                    if s.valid and a.gaze == "tobiifree":
                        sleeper.seen_ms = now
                    started, ended = fix.push(s)
                    if ended:
                        bus.emit("fixation_end", x=round(ended.x), y=round(ended.y), ms=ended.duration_ms)
                        in_dot = activation.contains(ended.x, ended.y)  # looking at the dot is not reading
                        read = reader.fixation(now, ended.x, ended.y, None if in_dot else looked_at) if reader else None
                        if read and not menu.is_open:
                            on_read(*read)
                    if watch and menu.asking and ended:
                        watch.fixation(now, ended.x, ended.y)
                    if watch and menu.asking and not watch_said and settings.hints:
                        why = watch.wants_more(now, brows[0])
                        if why and menu.question[0] in MORE:
                            watch_said = True
                            bus.emit("menu_more", text=MORE[menu.question[0]], why=why)
                    if reader and reader.expired(now):
                        reading(False, "idle")
                    if started:
                        looks.append((now, started.x, started.y))
                        looked_at = w = locator.at(started.x, started.y) if locator else None
                        wev = w.to_event() if w else None
                        bus.emit("fixation", x=round(started.x), y=round(started.y), window=wev)
                        wid = w.id if w else None
                        if wid != last_window_id:
                            last_window_id = wid
                            bus.emit("gaze_window", sticky="gaze_window", window=wev,
                                     x=round(started.x), y=round(started.y), source=locator.name if locator else None)
                    if a.gaze_hz and now - last_gaze_emit >= 1000 // a.gaze_hz:
                        last_gaze_emit = now
                        bus.emit("gaze", x=round(s.x), y=round(s.y), valid=s.valid)
                    if not (menu and menu.is_open):
                        on_menu(picker.push(s))
                    if menu and menu.is_open:
                        picks = menu.push(s)
                        if offset and menu.picked:
                            offset.learn(menu.picked)
                        on_menu(picks)
                        continue_dwell = False
                    elif now - dragging < 2000:
                        continue_dwell = False
                    else:
                        continue_dwell = True
                    if continue_dwell:
                        progress, fired = dwell.push(s)
                        if fired:
                            if offset:
                                offset.learn(companion)
                            bus.emit("dwell", target=dwell.name)
                            if menu:
                                on_menu([menu.open(now)])
                        elif progress > 0 and abs(progress - last_progress) >= 0.1:
                            bus.emit("dwell_progress", target=dwell.name, p=round(progress, 2))
                        elif progress == 0 and last_progress >= 1.0:
                            bus.emit("dwell_rearmed", target=dwell.name)
                        elif progress == 0 and last_progress > 0:
                            bus.emit("dwell_cancel", target=dwell.name)
                        last_progress = progress
            if a.preview:
                from .preview import draw

                key = draw(face, gate, gaze_pt, companion, (sw, sh), last_progress, activation)
                if key == ord("q"):
                    break
                if key == ord("c"):
                    head.calibrate_centre()
                    bus.emit("calibrated", yaw0=round(head.yaw0, 1), pitch0=round(head.pitch0, 1))
                if key == ord(" "):
                    on_gate(gate.force(now, not gate.releasing))
            time.sleep(max(0.0, TICK_S - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        face.stop()
        lock.stop()
        if mic:
            mic.stop()
            if gate.releasing:  # don't drop an utterance that was still open at exit
                p = mic.end_utterance(a.utt_dir)
                if p:
                    bus.emit("utterance", path=str(p), truncated=True, **mic.last)
        bus.close()
        if a.preview:
            import cv2

            cv2.destroyAllWindows()
        if flog:
            flog.close()


if __name__ == "__main__":
    main()
