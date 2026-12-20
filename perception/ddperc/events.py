"""NDJSON event bus over a local Unix socket.

Any number of clients (the DeskDive daemon, a debug `socat`) can connect and
receive one JSON object per line. The socket is created 0600 in
$XDG_RUNTIME_DIR, matching DeskDive's own local-only IPC posture. A client may
also send JSON lines back; `received` hands them over (the overlay reports where
the companion dot was dragged).
"""
from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from pathlib import Path


def runtime_dir() -> Path:
    """$XDG_RUNTIME_DIR, or /tmp/ddperc-<uid>. Either must be a real directory
    owned by us that nobody else can write: whoever controls it controls the
    socket DeskDive trusts with the mic gate and menu picks."""
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/ddperc-{os.getuid()}")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(base)
    import stat
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise SystemExit(f"{base} must be a directory owned by you and not group/other-writable")
    return base


def default_socket_path() -> Path:
    return runtime_dir() / "deskdive-perception.sock"


def now_ms() -> int:
    return int(time.monotonic() * 1000)


class EventBus:
    def __init__(self, path: Path | None = None, echo: bool = False):
        self.path = path or default_socket_path()
        self.echo = echo
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._srv: socket.socket | None = None
        self._inbox: queue.SimpleQueue[dict] = queue.SimpleQueue()
        # Latest event per sticky key, replayed to clients that connect later
        # (e.g. the overlay starting after ddperc): companion geometry, gate, open menu.
        self._sticky: dict[str, bytes] = {}

    def start(self) -> None:
        self.path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            srv.bind(str(self.path))
        finally:
            os.umask(old)
        srv.listen(4)
        self._srv = srv
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        assert self._srv is not None
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            with self._lock:
                try:
                    for line in self._sticky.values():
                        conn.sendall(line)
                except OSError:
                    conn.close()
                    continue
                self._clients.append(conn)
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn: socket.socket) -> None:
        buf = b""
        while True:
            try:
                chunk = conn.recv(4096)
            except OSError:
                return
            if not chunk or len(buf) > 65536:
                return
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    self._inbox.put(msg)

    def received(self) -> list[dict]:
        """Messages clients have sent since the last call."""
        out = []
        while not self._inbox.empty():
            out.append(self._inbox.get())
        return out

    def emit(self, type_: str, sticky: str | None = None, **fields) -> None:
        msg = {"t": now_ms(), "type": type_, **fields}
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        if sticky:
            with self._lock:
                self._sticky[sticky] = line
        if self.echo and type_ != "heartbeat":
            print(line.decode(), end="", flush=True)
        with self._lock:
            dead = []
            for c in self._clients:
                try:
                    c.sendall(line)
                except OSError:
                    dead.append(c)
            for c in dead:
                self._clients.remove(c)
                c.close()

    def forget(self, *sticky: str) -> None:
        """Stop replaying these to clients that connect later."""
        with self._lock:
            for name in sticky:
                self._sticky.pop(name, None)

    def close(self) -> None:
        if self._srv:
            self._srv.close()
        self.path.unlink(missing_ok=True)
