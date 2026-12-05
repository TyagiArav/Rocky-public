"""Live camera page for a phone: every camera `rocky camera-feed` publishes, as MJPEG streams.

    uv run rocky stream                 serve on http://127.0.0.1:8765
    uv run rocky stream --demo          moving test pictures instead of the feed files (no cameras needed)

This server never opens a camera. It reads the feed files that `rocky camera-feed` writes
(see `rocky.io.real.feed_path`), so it needs no macOS camera permission and Claude can run
it. It only ever reads: there is no route that moves the arm.

It listens on 127.0.0.1 by default, so nothing outside this computer can reach it until a
tunnel (Tailscale Serve) forwards to it. If ROCKY_STREAM_PASSWORD is set (in .env), every
request needs HTTP basic auth with that password (any user name).

Routes:
    /                      the page
    /cam/<name>.mjpg       live stream (multipart JPEG); ?w=<width>&fps=<rate>
    /cam/<name>.jpg        one frame; ?w=<width>
    /status.json           each camera's age in seconds (null when it has no live frame)
"""

from __future__ import annotations

import base64
import hmac
import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from rocky.io.real import FEED_MAX_AGE_S, Hardware, HardwareError, feed_path

BOUNDARY = "rockyframe"
MAX_FPS = 15.0


# ---- frame sources ---------------------------------------------------------------
@dataclass
class FeedSource:
    """Frames from the feed files. A frame older than FEED_MAX_AGE_S counts as no frame."""

    names: list[str]
    max_age_s: float = FEED_MAX_AGE_S
    path_for: callable = feed_path

    def latest(self, name: str) -> tuple[bytes, float] | None:
        """(JPEG bytes, mtime) of the newest live frame, or None."""
        path = self.path_for(name)
        try:
            mtime = path.stat().st_mtime
            if time.time() - mtime > self.max_age_s:
                return None
            return path.read_bytes(), mtime
        except OSError:  # missing, or renamed away between stat and read
            return None


@dataclass
class DemoSource:
    """Moving test pictures, one per name, to check the page and the tunnel with no cameras."""

    names: list[str]
    hz: float = 5.0
    _colors: tuple = ((214, 96, 77), (77, 150, 214), (110, 190, 110), (200, 170, 70))

    def latest(self, name: str) -> tuple[bytes, float]:
        tick = int(time.time() * self.hz)
        color = self._colors[self.names.index(name) % len(self._colors)]
        img = Image.new("RGB", (640, 480), (24, 26, 30))
        d = ImageDraw.Draw(img)
        x = 40 + (tick * 12) % 520
        d.rectangle([x, 200, x + 80, 280], fill=color)
        d.text((20, 20), f"DEMO  {name}", fill=(230, 230, 230))
        d.text((20, 445), time.strftime("%H:%M:%S"), fill=(230, 230, 230))
        return _jpeg(img), tick / self.hz


def _jpeg(img: Image.Image, quality: int = 75) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def no_signal_frame(name: str, width: int = 640) -> bytes:
    img = Image.new("RGB", (640, 480), (18, 18, 20))
    d = ImageDraw.Draw(img)
    d.text((250, 225), f"{name}: no signal", fill=(160, 160, 160))
    d.text((190, 250), "is `rocky camera-feed` running?", fill=(100, 100, 100))
    return _scaled(_jpeg(img), width)


def _scaled(jpeg: bytes, width: int | None) -> bytes:
    """Shrink a JPEG to `width` pixels wide (never enlarges). Phones on cellular want small frames."""
    if not width:
        return jpeg
    img = Image.open(io.BytesIO(jpeg))
    if img.width <= width:
        return jpeg
    img = img.resize((width, round(img.height * width / img.width)), Image.BILINEAR)
    return _jpeg(img, quality=70)


@dataclass
class FrameCache:
    """Scaling once per (camera, frame, width), so several viewers do not each re-encode."""

    source: object
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _cache: dict = field(default_factory=dict)

    def get(self, name: str, width: int | None) -> tuple[bytes, float] | None:
        got = self.source.latest(name)
        if got is None:
            return None
        jpeg, stamp = got
        key = (name, width)
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[1] == stamp:
                return hit
        out = (_scaled(jpeg, width), stamp)
        with self._lock:
            self._cache[key] = out
        return out


# ---- HTTP ------------------------------------------------------------------------
def make_handler(cache: FrameCache, names: list[str], password: str | None):
    page = PAGE.replace("__CAMERAS__", json.dumps(names))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # one line per MJPEG frame would drown the terminal
            pass

        def _authorized(self) -> bool:
            if not password:
                return True
            header = self.headers.get("Authorization", "")
            if header.startswith("Basic "):
                try:
                    _, _, given = base64.b64decode(header[6:]).decode().partition(":")
                except Exception:
                    given = ""
                if hmac.compare_digest(given.encode(), password.encode()):
                    return True
            self.send_response(HTTPStatus.UNAUTHORIZED)
            self.send_header("WWW-Authenticate", 'Basic realm="Rocky cameras"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

        def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._authorized():
                return
            url = urlparse(self.path)
            q = parse_qs(url.query)
            width = _int(q.get("w", [None])[0])
            if url.path == "/":
                return self._send(page.encode(), "text/html; charset=utf-8")
            if url.path == "/status.json":
                now = time.time()
                ages = {}
                for n in names:
                    got = cache.source.latest(n)
                    ages[n] = None if got is None else round(max(0.0, now - got[1]), 2)
                return self._send(json.dumps(ages).encode(), "application/json")
            if url.path.startswith("/cam/"):
                name, _, ext = url.path[5:].rpartition(".")
                if name in names and ext == "jpg":
                    got = cache.get(name, width)
                    return self._send(got[0] if got else no_signal_frame(name, width or 640), "image/jpeg")
                if name in names and ext == "mjpg":
                    fps = min(MAX_FPS, max(0.5, float(_int(q.get("fps", ["5"])[0]) or 5)))
                    return self._stream(name, width, fps)
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def _stream(self, name: str, width: int | None, fps: float):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")  # ask proxies not to hold frames back
            self.end_headers()
            self.close_connection = True
            last_stamp, last_sent = None, 0.0
            try:
                while True:
                    got = cache.get(name, width)
                    now = time.time()
                    if got is not None and got[1] != last_stamp:
                        frame, last_stamp = got[0], got[1]
                    elif got is None and now - last_sent >= 1.0:  # keep the connection alive while dark
                        frame, last_stamp = no_signal_frame(name, width or 640), None
                    else:
                        frame = None
                    if frame is not None:
                        self.wfile.write(
                            f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n".encode()
                            + frame
                            + b"\r\n"
                        )
                        self.wfile.flush()
                        last_sent = now
                    time.sleep(1.0 / fps)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass  # the viewer left

    return Handler


def _int(v) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def camera_names(cameras: list[str] | None = None) -> list[str]:
    if cameras:
        return list(cameras)
    try:
        names = Hardware.load().camera_names()
    except HardwareError:
        names = []
    return names or ["wrist"]


def make_server(host: str, port: int, source, password: str | None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(FrameCache(source), source.names, password))
    server.daemon_threads = True
    return server


def serve(host: str = "127.0.0.1", port: int = 8765, cameras: list[str] | None = None, demo: bool = False) -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    names = camera_names(cameras)
    source = DemoSource(names) if demo else FeedSource(names)
    password = os.environ.get("ROCKY_STREAM_PASSWORD") or None
    server = make_server(host, port, source, password)
    print(
        f"Streaming {', '.join(names)}{' (demo pictures)' if demo else ''} on http://{host}:{port}"
        f"{' (password on)' if password else ''}. Ctrl-C to stop.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---- page ------------------------------------------------------------------------
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#0e0f11">
<title>Rocky cameras</title>
<style>
  :root { color-scheme: dark; --bg:#0e0f11; --card:#17191c; --line:#2a2d32; --text:#e8e8e6; --dim:#8b8f96;
          --live:#3fb950; --stale:#d29922; --dead:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font: 15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left); }
  header { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:10px 12px; }
  h1 { font-size:17px; font-weight:600; margin:0; }
  .quality { display:flex; border:1px solid var(--line); border-radius:8px; overflow:hidden; }
  .quality button { background:none; border:0; color:var(--dim); font:inherit; font-size:13px; padding:6px 11px; }
  .quality button.on { background:var(--line); color:var(--text); }
  main { display:grid; gap:8px; padding:0 8px 12px; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); }
  figure { margin:0; position:relative; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  figure img { display:block; width:100%; aspect-ratio:4/3; object-fit:contain; background:#000; }
  figcaption { position:absolute; left:0; right:0; bottom:0; display:flex; align-items:center; gap:8px;
               padding:18px 11px 8px; font-size:14px; background:linear-gradient(transparent, rgba(0,0,0,.75)); }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--dead); flex:none; }
  .dot.live { background:var(--live); } .dot.stale { background:var(--stale); }
  .age { margin-left:auto; color:var(--dim); font-variant-numeric:tabular-nums; font-size:13px; }
  body.solo main { grid-template-columns:1fr; }
  body.solo figure:not(.focus) { display:none; }
  body.solo figure.focus img { aspect-ratio:auto; max-height:calc(100vh - 110px); }
  .hint { color:var(--dim); font-size:12px; text-align:center; padding-bottom:16px; }
</style>
</head>
<body>
<header>
  <h1>Rocky cameras</h1>
  <div class="quality" role="group" aria-label="Stream quality">
    <button data-q="low">Low</button><button data-q="mid">Mid</button><button data-q="high">High</button>
  </div>
</header>
<main id="grid"></main>
<div class="hint">Tap a camera to enlarge it. Low quality saves cellular data.</div>
<script>
const CAMERAS = __CAMERAS__;
const QUALITY = { low: {w: 320, fps: 2}, mid: {w: 640, fps: 5}, high: {w: 0, fps: 10} };
let quality = localStorage.getItem("q") || "mid";
const grid = document.getElementById("grid");

const figs = CAMERAS.map(name => {
  const f = document.createElement("figure");
  f.innerHTML = `<img alt="${name} camera"><figcaption><span class="dot"></span>${name}<span class="age">…</span></figcaption>`;
  f.onclick = () => {
    const solo = !f.classList.contains("focus");
    figs.forEach(g => g.f.classList.remove("focus"));
    if (solo) f.classList.add("focus");
    document.body.classList.toggle("solo", solo);
  };
  grid.appendChild(f);
  return {name, f, img: f.querySelector("img"), dot: f.querySelector(".dot"), age: f.querySelector(".age")};
});

function connect() {
  const q = QUALITY[quality];
  document.querySelectorAll(".quality button").forEach(b => b.classList.toggle("on", b.dataset.q === quality));
  figs.forEach(c => { c.img.src = `/cam/${encodeURIComponent(c.name)}.mjpg?fps=${q.fps}${q.w ? "&w=" + q.w : ""}&t=${Date.now()}`; });
}
document.querySelectorAll(".quality button").forEach(b => b.onclick = () => {
  quality = b.dataset.q; localStorage.setItem("q", quality); connect();
});

// A phone drops long connections when it sleeps or changes network: reconnect on return,
// and when the status check succeeds after a failure.
let wasDown = false;
document.addEventListener("visibilitychange", () => { if (!document.hidden) connect(); });
async function poll() {
  try {
    const r = await fetch("/status.json", {cache: "no-store"});
    const ages = await r.json();
    if (wasDown) { wasDown = false; connect(); }
    figs.forEach(c => {
      const a = ages[c.name];
      c.dot.className = "dot " + (a === null ? "" : a < 1.5 ? "live" : "stale");
      c.age.textContent = a === null ? "no signal" : a < 1.5 ? "live" : a.toFixed(1) + " s old";
    });
  } catch (e) {
    wasDown = true;
    figs.forEach(c => { c.dot.className = "dot"; c.age.textContent = "server unreachable"; });
  }
}
connect(); poll(); setInterval(poll, 2000);
</script>
</body>
</html>
"""
