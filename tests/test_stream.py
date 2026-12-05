"""The phone camera page: serves live feed frames, says "no signal" for missing ones, honours the password."""

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from PIL import Image

from rocky.tools import stream


def _jpeg(color, size=(1280, 720)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def server(tmp_path, request):
    password = getattr(request, "param", None)
    paths = {"wrist": tmp_path / "feed.jpg", "top": tmp_path / "feed_top.jpg"}
    paths["wrist"].write_bytes(_jpeg((255, 0, 0)))  # top has no feed
    source = stream.FeedSource(["wrist", "top"], path_for=paths.__getitem__)
    srv = stream.make_server("127.0.0.1", 0, source, password)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", paths
    srv.shutdown()
    srv.server_close()


def _get(url, auth=None):
    req = urllib.request.Request(url)
    if auth:
        req.add_header("Authorization", "Basic " + base64.b64encode(auth.encode()).decode())
    return urllib.request.urlopen(req, timeout=5)


def test_page_lists_the_cameras(server):
    base, _ = server
    html = _get(base + "/").read().decode()
    assert '["wrist", "top"]' in html


def test_snapshot_is_the_live_frame_scaled_down(server):
    base, _ = server
    img = Image.open(io.BytesIO(_get(base + "/cam/wrist.jpg?w=320").read()))
    assert img.size == (320, 180) and img.getpixel((160, 90))[0] > 200


def test_missing_or_stale_feed_is_no_signal(server):
    import os

    base, paths = server
    assert json.loads(_get(base + "/status.json").read())["top"] is None
    dark = Image.open(io.BytesIO(_get(base + "/cam/top.jpg").read()))
    assert dark.getpixel((5, 5))[0] < 40
    old = time.time() - 10
    os.utime(paths["wrist"], (old, old))
    assert json.loads(_get(base + "/status.json").read())["wrist"] is None


def test_mjpeg_stream_sends_frames(server):
    base, _ = server
    r = _get(base + "/cam/wrist.mjpg?fps=10&w=160")
    assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    head = r.read(200)
    assert b"--rockyframe" in head and b"image/jpeg" in head
    r.close()


def test_unknown_camera_is_404(server):
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/cam/nope.jpg")
    assert e.value.code == 404


@pytest.mark.parametrize("server", ["s3cret"], indirect=True)
def test_password_is_required_when_set(server):
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/")
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError):
        _get(base + "/", auth="me:wrong")
    assert _get(base + "/cam/wrist.jpg", auth="me:s3cret").status == 200
