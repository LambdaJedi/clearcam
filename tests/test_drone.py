"""Unit tests for telemetry and DroneSource (Milestone 4). No GPU or ffmpeg needed."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

NORTH_SOUTH = [(-26.0000, 28.0000), (-26.0009, 28.0000)]  # ~100 m, heading due south


def test_patrol_starts_at_first_waypoint():
    from sources.telemetry import SimulatedPatrol, DEFAULT_ROUTE
    t = SimulatedPatrol().sample(0)
    assert (t["lat"], t["lon"]) == DEFAULT_ROUTE[0]
    assert t["waypoint"] == 0 and t["patrol_loop"] == 0
    assert t["altitude_m"] == 40.0 and t["battery_pct"] == 100.0


def test_patrol_moves_along_route_with_correct_heading():
    from sources.telemetry import SimulatedPatrol
    p = SimulatedPatrol(waypoints=NORTH_SOUTH, speed_mps=10, loop=False)
    t = p.sample(5)  # 50 m south of the start
    assert t["lat"] < -26.0 and abs(t["lon"] - 28.0) < 1e-9
    assert t["heading_deg"] == 180.0
    end = p.sample(1000)  # not looping: stops at the last waypoint
    assert (end["lat"], end["lon"]) == NORTH_SOUTH[-1]


def test_patrol_loops_and_counts_laps():
    from sources.telemetry import SimulatedPatrol
    p = SimulatedPatrol(speed_mps=5)
    lap_s = p._total / 5
    assert p.sample(lap_s * 1.5)["patrol_loop"] == 1
    a, b = p.sample(3), p.sample(3 + lap_s)
    assert (a["lat"], a["lon"]) == (b["lat"], b["lon"])


def test_patrol_battery_drains_and_floors_at_zero():
    from sources.telemetry import SimulatedPatrol
    p = SimulatedPatrol(battery_start=10, battery_drain_per_min=6)
    assert p.sample(60)["battery_pct"] == 4.0
    assert p.sample(10_000)["battery_pct"] == 0.0


def test_patrol_validates_arguments():
    from sources.telemetry import SimulatedPatrol
    with pytest.raises(ValueError):
        SimulatedPatrol(waypoints=[(0, 0)])
    with pytest.raises(ValueError):
        SimulatedPatrol(speed_mps=0)
    with pytest.raises(ValueError):
        SimulatedPatrol(waypoints=[(1, 1), (1, 1)], loop=False)


def test_patrol_sample_is_json_serialisable():
    from sources.telemetry import SimulatedPatrol
    json.dumps(SimulatedPatrol().sample(12.3))


def test_factory_drone_prefix():
    from sources.factory import make_source, stream_url, is_vod_src
    from sources.drone import DroneSource
    src = make_source("d1", "drone:udp://127.0.0.1:5000")
    assert isinstance(src, DroneSource) and src.kind == "drone"
    assert stream_url("drone:udp://127.0.0.1:5000") == "udp://127.0.0.1:5000"
    assert stream_url("rtsp://x/y") == "rtsp://x/y"
    # a drone: marker always means live, even if the URL ends like a video file
    assert not is_vod_src("drone:something.mp4")
    assert make_source("d2", "drone:something.mp4").kind == "drone"
    assert is_vod_src("/tmp/clip.mp4")


def test_drone_source_attaches_telemetry_to_every_read():
    from sources.drone import DroneSource
    src = DroneSource("d1", "drone:udp://x", metadata={"mission": "patrol-1"})
    src.open()
    src.set_epoch(time.time() - 10)
    assert src.read()[0] is None                      # no frame yet, telemetry still reported
    src.push(np.zeros((4, 4, 3), np.uint8))
    frame, meta = src.read()
    assert frame is not None
    assert meta["mission"] == "patrol-1"              # static metadata kept
    for key in ("lat", "lon", "altitude_m", "heading_deg", "battery_pct", "waypoint"):
        assert key in meta
    assert src.metadata == {"mission": "patrol-1"}    # the static dict is not mutated


def test_drone_source_accepts_custom_provider():
    from sources.drone import DroneSource
    from sources.telemetry import TelemetryProvider

    class Fixed(TelemetryProvider):
        def sample(self, t):
            return {"lat": 1.0, "lon": 2.0}

    src = DroneSource("d1", "drone:udp://x", telemetry=Fixed())
    src.open()
    assert src.read()[1] == {"lat": 1.0, "lon": 2.0}