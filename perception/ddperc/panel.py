"""ddperc-panel: the session log window.

A small ordinary window that lists what was heard, typed, answered and picked in
this hands-free session, with the trace details behind a switch. It can stay on
top of other windows (the pin), be moved, resized and closed like any window,
and takes typed commands. It starts hidden: "show the log" / "hide the log", the
menu, the planner, or `ddperc-panel --show` bring it up.

It only reads the session's own files (deskdive.log, events.jsonl), so it shows
the whole session whenever it is opened and keeps nothing itself.

  ddperc-panel --session DIR [--socket PATH] [--run "deskdive --config X"] [--show]
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

from .events import default_socket_path
from .overlay import _reader

LINE = re.compile(r"^(?:(\d\d:\d\d:\d\d)\s+)?\s*(INFO|WARN|ERROR|DEBUG)\s+(?:[\w:]+: )?(.*)$")
STAMP = re.compile(r"^(\d\d:\d\d:\d\d) (\{.*)$")


def unquote(s: str) -> str:
    """The text inside a Rust {:?} string, or a note that only its length was kept."""
    a, b = s.find('"'), s.rfind('"')
    if a < 0 or b <= a:
        return "(text not kept: TRACE=0)" if re.search(r"\d+ chars", s) else s.strip()
    t = s[a + 1:b].replace('\\"', '"').replace("\\n", " ").replace("\\'", "'")
    return re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m.group(1), 16)), t).strip()


def from_deskdive(line: str) -> tuple[str, str, str] | None:
    """One deskdive.log line as (time, kind, text); kind is you, typed, it, offer or detail."""
    m = LINE.match(line.rstrip("\n"))
    if not m or not m.group(3):
        return None
    t, level, msg = m.groups()
    t = t or time.strftime("%H:%M:%S")
    if msg.startswith("Heard "):
        said = unquote(msg[:msg.rfind(", accepted")] if ", accepted" in msg else msg)
        return (t, "you", said) if "accepted true" in msg else (t, "detail", f"Heard but not taken: {said}")
    if msg.startswith("Command "):
        origin = msg[8:].split(",", 1)[0]
        if origin == "CommittedSpeech":
            return None  # already shown as heard
        said = unquote(msg[:msg.rfind(", while")] if ", while" in msg else msg)
        return (t, "typed", said) if origin == "Cli" else (t, "detail", f"Command from {origin}: {said}")
    if msg.startswith("Shown at the dot:"):
        text = unquote(msg)
        return (t, "it", text) if text else None
    if msg.startswith("Offering choices:"):
        return t, "offer", unquote(msg)
    if msg.startswith("Answered without the planner"):
        return None  # the same words follow as "Shown at the dot"
    return t, "detail", ("! " if level in ("WARN", "ERROR") else "") + msg


def from_events(line: str) -> tuple[str, str, str] | None:
    """One events.jsonl line, for what DeskDive's own log doesn't say."""
    m = STAMP.match(line)
    if not m:
        return None
    try:
        e = json.loads(m.group(2))
    except ValueError:
        return None
    t, kind = m.group(1), e.get("type")
    if kind == "say":
        return t, "it", str(e.get("all") or e.get("text", "")).strip()
    if kind == "utterance":
        loud = f", loudness {e['loud']} (needs about 480)" if "loud" in e else ""
        return t, "detail", f"Voice clip sent: {e.get('ms', '?')} ms{loud}"
    if kind == "utterance_discarded":
        return t, "detail", f"Voice clip dropped: {e.get('reason', '')}"
    if kind == "menu_select":
        return t, "picked", str(e.get("label") or e.get("id"))
    if kind == "state" and e.get("state") in ("paused", "terminated"):
        return t, "it", "Paused. Pick Carry on in the menu." if e["state"] == "paused" else "Stopped. Pick Carry on in the menu."
    if kind in ("reading", "sleep", "mic"):
        return t, "detail", json.dumps({k: v for k, v in e.items() if k not in ("t", "type")})
    return None


class Tail:
    def __init__(self, path: Path, parse):
        self.path, self.parse, self.pos, self.rest = path, parse, 0, ""

    def read(self) -> list[tuple[str, str, str]]:
        try:
            with open(self.path, "r", errors="replace") as f:
                f.seek(self.pos)
                data, self.pos = self.rest + f.read(), f.tell()
        except OSError:
            return []
        *lines, self.rest = data.split("\n")
        return [x for x in map(self.parse, lines) if x]


WHO = {"you": "You said", "typed": "You typed", "picked": "You picked", "it": "It", "offer": "It offers"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ddperc-panel")
    ap.add_argument("--session", type=Path, required=True, help="folder with deskdive.log and events.jsonl")
    ap.add_argument("--socket", type=Path, default=default_socket_path())
    ap.add_argument("--run", default="", help='command that takes a typed line, e.g. "deskdive --config X"; "run --prompt LINE" is added')
    ap.add_argument("--show", action="store_true", help="start shown")
    a = ap.parse_args(argv)

    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango

    keep = Path.home() / ".config/ddperc/panel.json"
    try:
        saved = json.loads(keep.read_text())
    except (OSError, ValueError):
        saved = {}

    win = Gtk.Window(title="Session log")
    win.set_default_size(*saved.get("size", [460, 560]))
    win.set_type_hint(Gdk.WindowTypeHint.UTILITY)  # floats, no taskbar entry
    win.set_focus_on_map(False)  # showing it by voice must not take the keyboard from your work
    if "at" in saved:
        win.move(*saved["at"])

    pin = Gtk.ToggleButton(label="On top")
    pin.set_tooltip_text("Keep this window above the others")
    details = Gtk.ToggleButton(label="Details")
    details.set_tooltip_text("Show the trace: how each command was handled, voice clips, pauses, warnings")
    bar = Gtk.Box(spacing=6)
    bar.pack_start(pin, False, False, 0)
    bar.pack_start(details, False, False, 0)
    hint = Gtk.Label(label="Say “hide the log”, or press Escape")
    hint.get_style_context().add_class("dim-label")
    bar.pack_end(hint, False, False, 0)

    view = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR, left_margin=8, right_margin=8)
    buf = view.get_buffer()
    buf.create_tag("who", weight=Pango.Weight.BOLD)
    buf.create_tag("time", foreground="#888888", scale=0.85)
    tag_detail = buf.create_tag("detail", foreground="#888888", scale=0.85, family="monospace", invisible=True)
    buf.create_tag("it", left_margin=20)
    scroll = Gtk.ScrolledWindow()
    scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
    scroll.add(view)

    entry = Gtk.Entry(placeholder_text="Type a command and press Enter")
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, margin=6)
    box.pack_start(bar, False, False, 0)
    box.pack_start(scroll, True, True, 0)
    box.pack_start(entry, False, False, 0)
    win.add(box)
    box.show_all()

    conn: list = []
    shown = [False]
    recent: list[str] = []  # the last few things it said, to drop the same words from the other file

    def tell(show: bool) -> None:  # so the menu's label and DeskDive agree with the window
        try:
            if conn:
                conn[0].sendall((json.dumps({"type": "panel", "show": show}) + "\n").encode())
        except OSError:
            pass

    def add(t: str, kind: str, text: str) -> None:
        if kind in ("it", "offer"):
            key = " ".join(text.split())[:300]
            if key in recent:
                return
            recent.append(key)
            del recent[:-6]
        end = buf.get_end_iter()
        if kind == "detail":
            buf.insert_with_tags_by_name(end, f"{t}  {text}\n", "detail")
            return
        buf.insert_with_tags_by_name(end, f"{t}  ", "time")
        buf.insert_with_tags_by_name(buf.get_end_iter(), f"{WHO[kind]}: ", "who")
        buf.insert_with_tags_by_name(buf.get_end_iter(), f"{text}\n", *(("it",) if kind in ("it", "offer") else ()))

    tails = [Tail(a.session / "deskdive.log", from_deskdive), Tail(a.session / "events.jsonl", from_events)]

    def poll() -> bool:
        adj = scroll.get_vadjustment()
        at_end = adj.get_value() + adj.get_page_size() >= adj.get_upper() - 30
        new = sorted((x for tail in tails for x in tail.read()), key=lambda x: x[0])
        for x in new:
            add(*x)
        if new and at_end:
            GLib.idle_add(lambda: adj.set_value(adj.get_upper()) and False)
        return True

    def set_shown(show: bool, by_event: bool = False) -> bool:
        if show and not shown[0]:
            win.show()
            win.set_keep_above(pin.get_active())
            if "at" in saved:
                win.move(*saved["at"])
            adj = scroll.get_vadjustment()
            GLib.idle_add(lambda: adj.set_value(adj.get_upper()) and False)
        elif not show and shown[0]:
            saved["at"], saved["size"] = list(win.get_position()), list(win.get_size())
            save()
            win.hide()
        if shown[0] != show:
            shown[0] = show
            if not by_event:
                tell(show)
        return False

    def save() -> None:
        saved["pin"], saved["details"] = pin.get_active(), details.get_active()
        try:
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_text(json.dumps(saved))
        except OSError:
            pass

    def on_event(e: dict) -> None:  # reader thread
        if e.get("type") == "panel":
            GLib.idle_add(set_shown, bool(e.get("show")), True)

    def send(_entry) -> None:
        line = entry.get_text().strip()
        entry.set_text("")
        if not line or not a.run:
            return

        def work() -> None:
            try:
                r = subprocess.run([*shlex.split(a.run), "run", "--prompt", line], stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, timeout=600)
                err = r.stderr.strip().splitlines()[-1:] if r.returncode else []
            except (OSError, subprocess.SubprocessError) as e:
                err = [str(e)]
            if err:
                GLib.idle_add(lambda: add("", "detail", f"! {err[0]}") and False)

        threading.Thread(target=work, daemon=True).start()

    def on_key(_w, ev) -> bool:
        if ev.keyval == Gdk.KEY_Escape:
            set_shown(False)
            return True
        return False

    pin.connect("toggled", lambda b: (win.set_keep_above(b.get_active()), save()))
    details.connect("toggled", lambda b: (tag_detail.set_property("invisible", not b.get_active()), save()))
    pin.set_active(saved.get("pin", True))
    details.set_active(saved.get("details", False))
    entry.connect("activate", send)
    win.connect("key-press-event", on_key)
    win.connect("delete-event", lambda *_: set_shown(False) or True)  # closing hides; the session keeps it

    # On connect, say whether it is shown: that is also how the menu learns there is a log window.
    threading.Thread(target=_reader, args=(a.socket, on_event, lambda up: up and tell(shown[0]), conn), daemon=True).start()
    GLib.timeout_add(300, poll)
    if a.show:
        set_shown(True)
    Gtk.main()


if __name__ == "__main__":
    main()
