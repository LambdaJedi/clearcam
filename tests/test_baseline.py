"""
AeroSentinel baseline tests.

These assert ClearCam's *current* behavior on this machine, including known bugs
(see docs/ARCHITECTURE.md §4). Bugs are pinned as-is; fixing them is a separate,
isolated change after the baseline is green.

Run: DEV=CPU python -m pytest tests/test_baseline.py -v
Drives VideoCapture directly — never clearcam.__main__, because cam.start()
blocks forever.
"""
import os
import sys
import shutil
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


# ---------------------------------------------------------------- environment

def test_env_device_is_cpu():
    from tinygrad import Device
    assert Device.DEFAULT == "CPU"


def test_env_lockfile_pins_tinygrad_commit():
    raw = (REPO / "requirements.lock.txt").read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
    assert "ebe4623e93ec3814da5049c95d968de8bd3b28ea" in text


def test_env_ffmpeg_resolves():
    from utils.helpers import find_ffmpeg
    path = find_ffmpeg()
    assert shutil.which(path) or Path(path).exists()


def test_env_fetch_returns_path():
    """tinygrad fetch returns pathlib.Path at pinned commit (see ARCHITECTURE §6)."""
    from tinygrad.helpers import fetch
    p = fetch("https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names")
    assert isinstance(p, Path)
    assert p.read_text().startswith("person")


# ---------------------------------------------------------------- YOLO

def test_yolo_constructs_and_infers():
    from detection.yolov9 import YOLOv9
    from utils.helpers import jit_infer
    from tinygrad import Tensor
    model = YOLOv9("t", res=960)
    frame = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    preds = jit_infer(model, Tensor(frame), jit_cache={}).numpy()
    assert preds.ndim == 2
    assert preds.shape[1] == 6  # x1,y1,x2,y2,score,class_id (track_id added by OC-SORT)


# ---------------------------------------------------------------- VOD pipeline

@pytest.fixture
def vod_clip(tmp_path):
    """Generate a tiny .mp4 via ffmpeg so the test is self-contained."""
    clip = tmp_path / "baseline_clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "testsrc=duration=3:size=320x240:rate=10",
            "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return clip


def test_vod_end_to_end(vod_clip, tmp_path, monkeypatch):
    """Drive VideoCapture directly for a VOD clip; assert the pipeline runs.

    Uses VideoCapture's DI (Milestone 1) for database/settings/classes.
    Still monkeypatches BASE_DIR, object_queue, model, yolo_jit_cache since
    those remain module-level state the adapter does not yet own.
    """
    from utils.db import db
    from detection.yolov9 import YOLOv9
    import clearcam as cc

    monkeypatch.setattr(cc, "BASE_DIR", tmp_path / "data", raising=False)
    (tmp_path / "data" / "cameras").mkdir(parents=True)
    monkeypatch.setattr(cc, "object_queue", [], raising=False)
    monkeypatch.setattr(cc, "model", YOLOv9("t", res=960), raising=False)
    monkeypatch.setattr(cc, "yolo_jit_cache", {}, raising=False)
    monkeypatch.setattr(cc, "alerts_on", {}, raising=False)

    d = db()
    d.run_put("links", "baseline_cam", str(vod_clip))
    try:
        cam = cc.VideoCapture(database=d, settings=cc.GlobalSettings(), classes={"0", "1", "2", "7"})
        cam.init_cam(cam_name="baseline_cam", src=str(vod_clip))
        assert cam.proc["baseline_cam"] is None  # pinned VOD bug
        assert "baseline_cam" in cam.source
        assert cam.source["baseline_cam"].kind == "vod"
        assert cam.source["baseline_cam"].is_open

        for _ in range(10):
            cam.process_frame_vod(cam_name="baseline_cam")

        preds = cam.last_preds["baseline_cam"]
        assert preds is not None
        if isinstance(preds, list) and preds:
            assert preds[0].shape[-1] == 7
        elif hasattr(preds, "ndim") and getattr(preds, "size", 0) > 0:
            assert preds.ndim == 2

        streams_dir = tmp_path / "data" / "cameras" / "baseline_cam" / "streams" / "video"
        assert streams_dir.exists()
    finally:
        cam.source["baseline_cam"].close()
        d.run_delete("links", "baseline_cam")


def test_live_init_cam_and_process_frame_use_source(tmp_path, monkeypatch):
    """Live cameras get a LiveSource and process_frame pulls frames through it (no FFmpeg)."""
    from utils.db import db
    import clearcam as cc
    from sources.live import LiveSource

    monkeypatch.setattr(cc, "BASE_DIR", tmp_path / "data", raising=False)
    (tmp_path / "data" / "cameras").mkdir(parents=True)
    monkeypatch.setattr(cc, "alerts_on", {}, raising=False)
    monkeypatch.setattr(cc, "_get_stream_resolution", lambda src: (64, 48))
    monkeypatch.setattr(cc.VideoCapture, "_open_ffmpeg", lambda self, cam_name: (None, None))

    cam = cc.VideoCapture(database=db(), settings=cc.GlobalSettings(), classes={"0"})
    cam.init_cam(cam_name="live_cam", src="rtsp://example.invalid/stream")
    src = cam.source["live_cam"]
    assert isinstance(src, LiveSource) and src.is_open
    assert cam.vod["live_cam"] is False

    seen = []
    monkeypatch.setattr(cam, "run_inference",
                        lambda frame, cam_name: (seen.append(frame), np.zeros((0, 7)))[1])
    cam.process_frame("live_cam")                      # no frame yet: returns quietly
    assert seen == []

    src.push(np.zeros((48, 64, 3), np.uint8))
    cam.frame_num["live_cam"] = 0
    cam.process_frame("live_cam")
    assert len(seen) == 1 and seen[0].shape == (48, 64, 3)


def _live_cam_env(tmp_path, monkeypatch):
    """Shared setup: a VideoCapture whose FFmpeg + stream probing are mocked out."""
    from utils.db import db
    import clearcam as cc

    monkeypatch.setattr(cc, "BASE_DIR", tmp_path / "data", raising=False)
    (tmp_path / "data" / "cameras").mkdir(parents=True)
    monkeypatch.setattr(cc, "alerts_on", {}, raising=False)
    probed = []
    monkeypatch.setattr(cc, "_get_stream_resolution", lambda src: (probed.append(src), (64, 48))[1])
    monkeypatch.setattr(cc.VideoCapture, "_open_ffmpeg", lambda self, cam_name: (None, None))
    cam = cc.VideoCapture(database=db(), settings=cc.GlobalSettings(), classes={"0"})
    return cc, cam, probed


def test_drone_init_cam_and_telemetry_flow(tmp_path, monkeypatch):
    """A drone: camera is live, FFmpeg gets the bare URL, and process_frame keeps per-frame telemetry."""
    from sources.drone import DroneSource
    cc, cam, probed = _live_cam_env(tmp_path, monkeypatch)

    cam.init_cam(cam_name="drone_cam", src="drone:udp://127.0.0.1:5000")
    src = cam.source["drone_cam"]
    assert isinstance(src, DroneSource) and src.is_open
    assert cam.vod["drone_cam"] is False
    assert probed == ["udp://127.0.0.1:5000"]          # the drone: marker never reaches FFmpeg

    seen = []
    monkeypatch.setattr(cam, "run_inference",
                        lambda frame, cam_name: (seen.append(frame), np.zeros((0, 7)))[1])
    src.push(np.zeros((48, 64, 3), np.uint8))
    cam.frame_num["drone_cam"] = 0
    cam.process_frame("drone_cam")
    assert len(seen) == 1
    meta = cam.frame_meta["drone_cam"]
    assert "lat" in meta and "lon" in meta and "altitude_m" in meta


def test_event_sidecar_written_only_when_metadata_present(tmp_path, monkeypatch):
    import json
    cc, cam, _ = _live_cam_env(tmp_path, monkeypatch)
    img = tmp_path / "12_notif.jpg"
    cam.frame_meta["cctv"] = {}
    cam._write_event_sidecar("cctv", img, 12)
    assert not img.with_suffix(".json").exists()       # CCTV behaviour unchanged

    cam.frame_meta["drone"] = {"lat": -26.2, "lon": 28.0, "altitude_m": 40.0}
    cam._write_event_sidecar("drone", img, 12)
    data = json.loads(img.with_suffix(".json").read_text())
    assert data["cam"] == "drone" and data["ts"] == 12
    assert data["telemetry"]["lat"] == -26.2


def test_rules_flow_flags_and_writes_red_box_event(tmp_path, monkeypatch):
    """Flagged track -> red box on the saved image and flags in the sidecar JSON."""
    import json, cv2
    from rules import RuleEngine, RestrictedZoneRule
    cc, cam, _ = _live_cam_env(tmp_path, monkeypatch)
    cam.init_cam(cam_name="drone_cam", src="drone:udp://127.0.0.1:5000")
    lat, lon = -26.2045, 28.0478
    zone = [(lat + .001, lon - .001), (lat + .001, lon + .001), (lat - .001, lon + .001), (lat - .001, lon - .001)]
    cam.rules["drone_cam"] = RuleEngine([RestrictedZoneRule(zone, name="yard")])
    cam.frame_meta["drone_cam"] = {"lat": lat, "lon": lon, "altitude_m": 40.0, "heading_deg": 0.0}
    tracks = [(7, 0, 28.0, 20.0, 36.0, 40.0, 0.9)]
    cam.last_tracks["drone_cam"] = tracks
    cam.last_flags["drone_cam"] = cam.rules["drone_cam"].evaluate(tracks, cam.frame_meta["drone_cam"], (48, 64))
    assert cam.last_flags["drone_cam"] and cam.last_flags["drone_cam"][0].new
    frame = np.zeros((48, 64, 3), np.uint8)
    cam._handle_flags("drone_cam", frame)
    imgs = list((tmp_path / "data" / "cameras" / "drone_cam" / "event_images").rglob("*_flag.jpg"))
    assert len(imgs) == 1
    px = cv2.imread(str(imgs[0]))
    assert ((px[:, :, 2] > 150) & (px[:, :, 1] < 100)).any()      # something red was drawn
    side = json.loads(imgs[0].with_suffix(".json").read_text())
    assert side["flags"][0]["rule"] == "restricted_zone" and side["flags"][0]["track_id"] == 7


def test_no_rules_file_means_no_flags(tmp_path, monkeypatch):
    cc, cam, _ = _live_cam_env(tmp_path, monkeypatch)
    cam.init_cam(cam_name="drone_cam", src="drone:udp://127.0.0.1:5000")
    assert cam.rules["drone_cam"].rules == []
    cam._handle_flags("drone_cam", np.zeros((48, 64, 3), np.uint8))   # nothing flagged, nothing written
    assert not list((tmp_path / "data").rglob("*_flag.jpg"))


# ---------------------------------------------------------------- pinned bugs

def test_pinned_bug_last_preds_bare_assignment():
    """Bare self.last_preds = [] exists on the alerts_on=False branch."""
    src = (REPO / "clearcam.py").read_text()
    assert "self.last_preds = []" in src  # documents the bug; fix removes this


def test_pinned_bug_og_shape_dead_param():
    src = (REPO / "detection" / "yolov9.py").read_text()
    assert "def __call__(self, frame, og_shape=None)" in src


def test_pinned_bug_negative_vod_ts_offset():
    src = (REPO / "clearcam.py").read_text()
    # the "- 5" offset now lives in run_inference, applied to source.timestamp()
    assert "self.source[cam_name].timestamp() - 5" in src


def test_pinned_bug_vod_initial_loop_starts_frame_loop():
    src = (REPO / "clearcam.py").read_text()
    assert "todo non vod only" in src


def test_globalsettings_setstate_fills_new_fields():
    from clearcam import GlobalSettings
    old = GlobalSettings()
    state = dict(old.__dict__)
    state.pop("qwen_prompt", None)
    state.pop("server_url", None)
    new = GlobalSettings()
    new.__setstate__(state)
    assert hasattr(new, "qwen_prompt")
    assert hasattr(new, "server_url")


# ---------------------------------------------------------------- deferred

@pytest.mark.skip(reason="Deferred: CUDA unavailable on Pascal; measure on capable hardware")
def test_qwen_gate():
    """Placeholder: once GPU works, measure peak VRAM and tok/s for Qwen3-VL."""