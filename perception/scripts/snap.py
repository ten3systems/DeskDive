#!/usr/bin/python3
"""Snap a gaze point to the nearest clickable thing, via the accessibility tree (AT-SPI).

    snap.py X Y [RADIUS] [WINDOW_TITLE] [PID]  ->  prints "X Y role name" or nothing
    snap.py --list [WORDS]  ->  JSON: what can be clicked in the focused window (names containing WORDS)
    snap.py --name NAME  ->  the clickable element called NAME in the focused window

PID (the window's _NET_WM_PID) picks the application without asking each one
its name: a busy app (gnome-shell) can take most of a second to answer.

Eye trackers are off by about a centimetre, so "click this" should land on the
button the person meant, not on the gap beside it. Looks only inside the
application window under the point (matched by title when given), and only at
elements that are showing, have a size, and can be pressed or focused. System
python: needs gi + Atspi (python3-gi, gir1.2-atspi-2.0).
"""
import json
import subprocess
import sys
import time

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi  # noqa: E402

CLICKABLE = {
    "push button", "toggle button", "check box", "radio button", "menu item", "menu",
    "check menu item", "radio menu item", "link", "page tab", "combo box", "list item",
    "tree item", "table cell", "entry", "text", "spin button", "slider", "icon",
    "tool bar button", "button", "password text", "editbar", "heading",
}
MAX_NODES = 4000


def rect(acc):
    try:
        e = acc.get_extents(Atspi.CoordType.SCREEN)
        return e.x, e.y, e.width, e.height
    except Exception:
        return None


def window_pid(x, y, title):
    """The pid of the window titled `title` (prefix match), else the smallest one
    containing the point, from `wmctrl -lpG`. 0 if unknown (then every app is asked)."""
    try:
        out = subprocess.run(["wmctrl", "-lpG"], capture_output=True, text=True, timeout=1).stdout
    except Exception:
        return 0
    best = None
    for line in out.splitlines():
        f = line.split(None, 8)
        if len(f) < 9 or not f[2].isdigit():
            continue
        pid, wx, wy, ww, wh, name = int(f[2]), *map(int, f[3:7]), f[8].lower()
        if pid <= 0:
            continue
        if title and name.startswith(title):
            return pid
        if wx <= x < wx + ww and wy <= y < wy + wh and (best is None or ww * wh < best[0]):
            best = (ww * wh, pid)
    return best[1] if best else 0


def showing(acc):
    try:
        s = acc.get_state_set()
        return s.contains(Atspi.StateType.SHOWING) and s.contains(Atspi.StateType.VISIBLE)
    except Exception:
        return False


def clean(name):
    return " ".join((name or "").replace("_", "").replace("…", "").replace("...", "").lower().split())


def focused():
    """(accessible, role) of everything showing in the focused window, biggest branches included."""
    try:
        pid = int(subprocess.run(["xdotool", "getactivewindow", "getwindowpid"],
                                 capture_output=True, text=True, timeout=1).stdout.strip())
    except Exception:
        return
    Atspi.set_timeout(300, 1000)
    desktop = Atspi.get_desktop(0)
    roots = []
    for i in range(desktop.get_child_count()):
        try:
            app = desktop.get_child_at_index(i)
            if app is not None and app.get_process_id() == pid:
                roots += [app.get_child_at_index(j) for j in range(app.get_child_count())]
        except Exception:
            continue
    # The active frame first.
    def active(w):
        try:
            return w.get_state_set().contains(Atspi.StateType.ACTIVE)
        except Exception:
            return False
    roots = sorted((r for r in roots if r is not None), key=lambda r: not active(r))[:1]
    seen, stack = 0, roots
    while stack and seen < MAX_NODES:
        acc = stack.pop()
        seen += 1
        try:
            n = acc.get_child_count()
            role = acc.get_role_name()
        except Exception:
            continue
        visible = showing(acc)
        if visible and role in CLICKABLE:
            yield acc, role
        if not visible and role not in ("frame", "window", "application"):
            continue
        for i in range(min(n, 500)):
            c = acc.get_child_at_index(i)
            if c is not None:
                stack.append(c)


def by_name(wanted):
    """Centre of the showing, clickable element named `wanted` in the focused window's
    application: an exact name beats a prefix, a smaller box beats a bigger one."""
    best = None
    for acc, role in focused():
        name = clean(acc.get_name())
        r = rect(acc)
        if name and r and r[2] > 0 and r[3] > 0 and (name == wanted or name.startswith(wanted + " ")):
            key = (name != wanted, r[2] * r[3])
            if best is None or key < best[0]:
                best = (key, r, role, name)
    if best:
        _, r, role, name = best
        print(f"{round(r[0] + r[2] / 2)} {round(r[1] + r[3] / 2)} {role} {name[:60]}")


def listing(words):
    """What can be clicked in the focused window, top to bottom. Prints what it has after
    1.1 s: a web page can hold thousands of elements."""
    end, out, seen = time.monotonic() + 1.1, [], set()
    for acc, role in focused():
        if time.monotonic() > end or len(out) >= 60:
            break
        if role in ("heading", "text", "table cell"):  # not things you press
            continue
        name, r = clean(acc.get_name()), rect(acc)
        if not r or r[2] < 6 or r[3] < 6 or r[2] * r[3] > 400 * 400 or r in seen:
            continue
        if (words in name) if words else (name or role == "entry"):
            seen.add(r)
            out.append({"name": name[:60] or role, "rect": r})
    out.sort(key=lambda o: (o["rect"][1], o["rect"][0]))
    print(json.dumps(out))


def main():
    if sys.argv[1] == "--list":
        return listing(clean(" ".join(sys.argv[2:])))
    if sys.argv[1] == "--name":
        return by_name(clean(sys.argv[2]))
    x, y = float(sys.argv[1]), float(sys.argv[2])
    radius = float(sys.argv[3]) if len(sys.argv) > 3 else 60
    title = sys.argv[4].lower() if len(sys.argv) > 4 else ""
    pid = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5].isdigit() else window_pid(x, y, title)
    # A hung application must not hang the click: 300 ms per call.
    Atspi.set_timeout(300, 1000)
    desktop = Atspi.get_desktop(0)
    frames = []
    for i in range(desktop.get_child_count()):
        try:
            app = desktop.get_child_at_index(i)
            if app is None or (pid and app.get_process_id() != pid):
                continue
        except Exception:
            continue
        try:
            wins = [app.get_child_at_index(j) for j in range(app.get_child_count())]
        except Exception:
            continue
        for win in wins:
            r = win and rect(win)
            if r and r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]:
                name = (win.get_name() or "").lower()
                frames.append((bool(title) and (name == title or name in title or title in name), r[2] * r[3], win))
    if not frames:
        return
    # Fast path: the element right under the point (one D-Bus call per level),
    # or its nearest clickable ancestor.
    acc = frames[0][2]
    for _ in range(40):
        try:
            child = acc.get_accessible_at_point(int(x), int(y), Atspi.CoordType.SCREEN)
        except Exception:
            child = None
        if child is None or child == acc:
            break
        acc = child
    chain = []
    while acc is not None and acc != frames[0][2] and len(chain) < 30:
        chain.append(acc)
        try:
            acc = acc.get_parent()
        except Exception:
            break
    for acc in chain:
        r = rect(acc)
        try:
            role = acc.get_role_name()
        except Exception:
            break
        if role in CLICKABLE and r and r[2] > 0 and r[3] > 0 and r[2] * r[3] < 400 * 400:
            print(f"{round(r[0] + r[2] / 2)} {round(r[1] + r[3] / 2)} {role} {(acc.get_name() or '')[:60]}")
            return
    # Near miss: search outward from the element under the point, a few levels up.
    for root in chain[:6]:
        hit = nearest(root, x, y, radius, 300)
        if hit:
            print(hit)
            return
    if chain:
        return
    hit = nearest(frames[0][2], x, y, radius, MAX_NODES)
    if hit:
        print(hit)


def nearest(root, x, y, radius, budget):
    """The clickable element nearest (x, y) within `radius`, under `root`."""
    best, seen, stack = None, 0, [root]
    while stack and seen < budget:
        acc = stack.pop()
        seen += 1
        try:
            n = acc.get_child_count()
        except Exception:
            continue
        r = rect(acc)
        if r and r[2] > 0 and r[3] > 0 and showing(acc):
            role = acc.get_role_name()
            if role in CLICKABLE:
                dx = max(r[0] - x, 0, x - (r[0] + r[2]))
                dy = max(r[1] - y, 0, y - (r[1] + r[3]))
                d = (dx * dx + dy * dy) ** 0.5
                # Inside beats near; among those inside, the smallest box wins.
                key = (d, r[2] * r[3])
                if d <= radius and r[2] * r[3] < 400 * 400 and (best is None or key < best[0]):
                    best = (key, r[0] + r[2] / 2, r[1] + r[3] / 2, role, acc.get_name() or "")
            if r[0] - radius > x or x > r[0] + r[2] + radius or r[1] - radius > y or y > r[1] + r[3] + radius:
                continue
        for i in range(min(n, 500)):
            c = acc.get_child_at_index(i)
            if c is not None:
                stack.append(c)
    if best:
        _, cx, cy, role, name = best
        return f"{round(cx)} {round(cy)} {role} {name[:60]}"
    return None


if __name__ == "__main__":
    main()
