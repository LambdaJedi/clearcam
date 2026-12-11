import json
import math
from pathlib import Path

import pytest

from planner import plan_patrol
from sources.drone import DroneSource
from sources.factory import make_source
from sources.plan import provider_for_camera
from sources.telemetry import M_PER_DEG_LAT

REPO = Path(__file__).resolve().parents[1]
RECT = [[-26.2027, 28.0453], [-26.2027, 28.0503], [-26.2063, 28.0503], [-26.2063, 28.0453]]


@pytest.fixture()
def plan_file(tmp_path):
    plan = plan_patrol({"property": RECT, "drones": 2, "speed_mps": 6, "altitude_m": 50})
    f = tmp_path / "patrol_routes.json"
    f.write_text(json.dumps(plan))
    return f, plan


def metres(a, b):
    return math.hypot((b[0] - a[0]) * M_PER_DEG_LAT, (b[1] - a[1]) * M_PER_DEG_LAT * math.cos(math.radians(a[0])))


def test_planner_output_carries_flight_settings(plan_file):
    _, plan = plan_file
    assert plan["settings"] == {"speed_mps": 6, "altitude_m": 50}


@pytest.mark.parametrize("name", ["drone_1", "Drone-1", "drone1"])
def test_matching_camera_names_get_the_planned_route(plan_file, name):
    f, plan = plan_file
    prov = provider_for_camera(name, f)
    first = plan["drones"][0]["route"][0]
    s = prov.sample(0)
    assert (s["lat"], s["lon"]) == pytest.approx(tuple(first), abs=1e-5)
    assert s["speed_mps"] == 6 and s["altitude_m"] == 50


@pytest.mark.parametrize("name", ["drone_sim", "front_gate", "drone_", "drone_9"])
def test_other_names_or_unknown_drone_use_default_patrol(plan_file, name):
    f, _ = plan_file
    assert provider_for_camera(name, f) is None


def test_missing_or_broken_plan_falls_back(tmp_path, capsys):
    assert provider_for_camera("drone_1", tmp_path / "none.json") is None
    assert provider_for_camera("drone_1", None) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    assert provider_for_camera("drone_1", bad) is None
    assert "default patrol" in capsys.readouterr().out


def test_drone_flies_the_whole_first_lane_then_turns(plan_file):
    f, plan = plan_file
    route = plan["drones"][1]["route"]
    src = make_source("drone_2", "drone:udp://127.0.0.1:5001", plan_path=f)
    assert isinstance(src, DroneSource)
    lane = metres(route[0], route[1])
    t_end_of_lane = lane / 6
    s = src._telemetry.sample(t_end_of_lane)
    assert (s["lat"], s["lon"]) == pytest.approx(tuple(route[1]), abs=2e-5)
    assert s["waypoint"] in (0, 1)
    mid = src._telemetry.sample(t_end_of_lane / 2)
    assert metres((mid["lat"], mid["lon"]), route[0]) == pytest.approx(lane / 2, rel=0.02)


def test_make_source_without_plan_is_unchanged():
    src = make_source("drone_1", "drone:udp://127.0.0.1:5000")
    assert isinstance(src, DroneSource)
    assert src._telemetry.sample(0)["lat"] == pytest.approx(-26.2041)   # default patrol


def test_endpoints_and_tool_are_wired():
    assert 'parsed_path.path == "/get_drones"' in (REPO / "clearcam.py").read_text()
    assert "plan_path=BASE_DIR" in (REPO / "clearcam.py").read_text()
    assert "/get_drones" in (REPO / "flagmap.html").read_text(encoding="utf-8")
    assert "--drone" in (REPO / "tools" / "virtual_drone.py").read_text()
