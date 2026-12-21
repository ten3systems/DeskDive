"""Wait for the small decider and make it answer twice: its first answer takes about 20 s, later ones don't.
Exit status 0 means it is up and quick."""
import json
import struct
import sys
import time
import urllib.request
import zlib
from base64 import b64encode

BASE = "http://127.0.0.1:18093"


def grey(w: int, h: int) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * w) * h)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + b64encode(png).decode()


def ask() -> float:
    image = grey(1280, 720)
    body = {"state": {"goal": "Scroll down"}, "before": image, "after": image, 
            "questions": {"effect": {"noul": "Did it scroll?"}, "stop": {"noul": "Is it done?"}}}
    t = time.monotonic()
    urllib.request.urlopen(urllib.request.Request(f"{BASE}/v1/systemone", json.dumps(body).encode(),
                                                  {"Content-Type": "application/json"}), timeout=90).read()
    return time.monotonic() - t


for _ in range(60):
    try:
        urllib.request.urlopen(f"{BASE}/healthz", timeout=2)
        break
    except OSError:
        time.sleep(1)
try:
    ask()
    sys.exit(ask() > 3)
except OSError as e:
    print(f"The risk checker did not answer: {e}", file=sys.stderr)
    sys.exit(1)
