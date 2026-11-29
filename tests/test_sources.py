"""Unit tests for the sources/ package (Milestones 1-3a)."""
import os
import sys
import time
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("DEV", "").upper() != "CPU",
    reason="Baseline is defined for DEV=CPU on Pascal GPU; set DEV=CPU to run",
)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=5",
         "-pix_fmt", "yuv420p", str(p)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return p


def test_factory_returns_vod_for_mp4(clip):
    from sources.factory import make_source
    src = make_source("cam1", str(clip))
    assert src.kind == "vod"
    assert src.name == "cam1"


def test_vod_source_open_read_close(clip):
    from sources.factory import make_source
    src = make_source("cam1", str(clip))
    src.open()
    assert src.is_open
    frame, meta = src.read()
    assert frame is not None
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert meta == {}
    src.close()
    assert not src.is_open


def test_vod_source_exhausts_cleanly(clip):
    from sources.factory import make_source
    src = make_source("cam1", str(clip))
    src.open()
    # 1s @ 5fps = ~5 frames; read until None
    last = None
    for _ in range(50):
        frame, _meta = src.read()
        if frame is None:
            break
        last = frame
    assert last is not None
    # one more read after exhaustion should stay None
    frame, _ = src.read()
    assert frame is None
    src.close()


def test_vod_source_metadata_passthrough(clip):
    from sources.factory import make_source
    meta_in = {"altitude": 50, "heading": 90, "battery": 0.8}
    src = make_source("drone1", str(clip), metadata=meta_in)
    src.open()
    _, meta = src.read()
    assert meta["altitude"] == 50
    assert meta["heading"] == 90
    assert meta["battery"] == 0.8
    src.close()


def test_vod_source_timestamp_advances(clip):
    from sources.factory import make_source
    src = make_source("c1", str(clip))
    src.open()
    ts0 = src.timestamp()
    for _ in range(3):
        src.read()
    ts1 = src.timestamp()
    assert ts1 > ts0  # advanced by ~3 frames
    src.close()


def test_vod_source_fps_reported(clip):
    from sources.factory import make_source
    src = make_source("c1", str(clip))
    src.open()
    assert src.fps is not None and src.fps > 0
    src.close()


def test_factory_recognizes_all_vod_extensions(tmp_path):
    from sources.factory import VIDEO_EXTENSIONS, make_source
    for ext in VIDEO_EXTENSIONS:
        # Don't actually open; just confirm the factory classifies it as VOD.
        src = make_source("c", f"/tmp/x{ext}")
        assert src.kind == "vod"


def test_vod_source_raises_on_missing_file(tmp_path):
    from sources.factory import make_source
    src = make_source("bad", str(tmp_path / "nope.mp4"))
    with pytest.raises(RuntimeError):
        src.open()


# ---------------------------------------------------------------- live (M3a)

def test_factory_returns_live_for_streams():
    from sources.factory import make_source
    from sources.live import LiveSource
    for url in ("rtsp://example.com/stream", "http://example.com/x.m3u8", "udp://239.0.0.1:1234"):
        src = make_source("live1", url)
        assert isinstance(src, LiveSource)
        assert src.kind == "live"


def test_live_source_read_before_open_and_before_frame():
    from sources.live import LiveSource
    src = LiveSource("l", "rtsp://x")
    assert src.read()[0] is None          # not open
    src.open()
    assert src.is_open
    assert src.read()[0] is None          # open, no frame yet


def test_live_source_push_read_returns_copy():
    from sources.live import LiveSource
    src = LiveSource("l", "rtsp://x", metadata={"altitude": 50})
    src.open()
    f = np.full((4, 4, 3), 9, np.uint8)
    src.push(f)
    got, meta = src.read()
    assert meta == {"altitude": 50}
    assert got is not f and (got == f).all()
    got[:] = 0
    assert (f == 9).all()                 # mutating the copy leaves the slot intact


def test_live_source_close_is_idempotent_and_clears_frame():
    from sources.live import LiveSource
    src = LiveSource("l", "rtsp://x")
    src.open()
    src.push(np.zeros((2, 2, 3), np.uint8))
    src.close()
    src.close()
    assert not src.is_open
    assert src.read()[0] is None


def test_live_source_timestamp_uses_epoch():
    from sources.live import LiveSource
    src = LiveSource("l", "rtsp://x")
    assert src.timestamp() == 0.0         # no epoch yet
    src.set_epoch(time.time() - 100)
    assert 99 < src.timestamp() < 102
    assert src.fps is None