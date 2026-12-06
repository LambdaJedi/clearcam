import json
import math
from pathlib import Path

import pytest

from planner import plan_patrol, footprint, split_equal_area, sweep_lanes
from planner.coverage import Frame, area, coverage_fraction, validate

REPO = Path(__file__).resolve().parents[1]
RECT = [[-26.2027, 28.0453], [-26.2027, 28.0503], [-26.2063, 28.0503], [-26.2063, 28.0453]]  # ~20 ha
# L-shaped (concave) property, about 14 ha
L_SHAPE = [[-26.2027, 28.0453], [-26.2027, 28.0480], [-26.2045, 28.0480], [-26.2045, 28.0503],
           [-26.2063, 28.0503], [-26.2063, 28.0453]]


def cfg(**kw):
    return {"property": RECT, **kw}


def test_footprint_geometry():
    fp = footprint(40, 80, [16, 9], 0.2)
    assert fp["width_m"] == pytest.approx(67.13, abs=0.05)
    assert fp["height_m"] == pytest.approx(37.76, abs=0.05)
    assert fp["lane_spacing_m"] == pytest.approx(fp["width_m"] * 0.8)


def test_frame_roundtrip():
    fr = Frame([tuple(p) for p in RECT])
    x, y = fr.to_local(-26.205, 28.048)
    assert fr.to_latlon(x, y) == pytest.approx((-26.205, 28.048))


def test_split_gives_equal_areas_that_add_up():
    fr = Frame([tuple(p) for p in RECT])
    poly = [fr.to_local(*p) for p in RECT]
    for n in (1, 2, 3, 5):
        zones = split_equal_area(poly, n)
        assert len(zones) == n
        areas = [area(z) for z in zones]
        assert sum(areas) == pytest.approx(area(poly), rel=1e-3)
        assert all(a == pytest.approx(area(poly) / n, rel=0.02) for a in areas)


def test_split_concave_polygon_keeps_total_area():
    fr = Frame([tuple(p) for p in L_SHAPE])
    poly = [fr.to_local(*p) for p in L_SHAPE]
    zones = split_equal_area(poly, 3)
    assert sum(area(z) for z in zones) == pytest.approx(area(poly), rel=1e-3)


def test_lanes_stay_inside_and_cover_the_width():
    zone = [(0, 0), (400, 0), (400, 100), (0, 100)]
    lanes = sweep_lanes(zone, 30)
    assert len(lanes) == 4                                   # ceil(100 / 30)
    for segs in lanes:
        (a, b), = segs
        assert abs(a[0] - b[0]) == pytest.approx(400) and 0 < a[1] < 100


def test_single_drone_full_coverage_of_rectangle():
    plan = plan_patrol(cfg(drones=1))
    assert plan["coverage"]["fraction"] >= 0.99 and plan["warnings"] == []
    assert plan["property_area_ha"] == pytest.approx(20.0, abs=0.1)


def test_more_drones_means_shorter_laps_and_still_full_coverage():
    one, three = plan_patrol(cfg(drones=1)), plan_patrol(cfg(drones=3))
    assert len(three["drones"]) == 3
    assert max(d["est_minutes"] for d in three["drones"]) < one["drones"][0]["est_minutes"] / 2
    assert three["coverage"]["fraction"] >= 0.99
    assert sum(d["area_m2"] for d in three["drones"]) == pytest.approx(sum(d["area_m2"] for d in one["drones"]), rel=1e-3)


def test_concave_property_is_covered():
    plan = plan_patrol({"property": L_SHAPE, "drones": 2})
    assert plan["coverage"]["fraction"] >= 0.97


def test_routes_are_lat_lon_pairs_near_the_property():
    plan = plan_patrol(cfg(drones=2))
    for d in plan["drones"]:
        assert len(d["route"]) >= 4 and len(d["zone"]) >= 3
        for lat, lon in d["route"]:
            assert -26.2065 < lat < -26.2025 and 28.0450 < lon < 28.0505


def test_endurance_warning_and_flag():
    big = [[-26.20, 28.04], [-26.20, 28.07], [-26.23, 28.07], [-26.23, 28.04]]    # ~1000 ha
    plan = plan_patrol({"property": big, "drones": 1})
    assert plan["drones"][0]["within_endurance"] is False
    assert any("battery" in w for w in plan["warnings"])


def test_coverage_check_detects_gaps():
    poly = [(0, 0), (200, 0), (200, 200), (0, 200)]
    frac, gaps, n = coverage_fraction(poly, [((0, 20), (200, 20))], half_width=30)   # one lane near the bottom only
    assert frac < 0.5 and gaps and n > 0


def test_higher_overlap_means_more_lanes():
    a = plan_patrol(cfg(overlap=0.0))["drones"][0]["length_m"]
    b = plan_patrol(cfg(overlap=0.6))["drones"][0]["length_m"]
    assert b > a


@pytest.mark.parametrize("bad", [
    {"property": RECT[:2]}, {"property": RECT, "drones": 0}, {"property": RECT, "altitude_m": 0},
    {"property": RECT, "hfov_deg": 200}, {"property": RECT, "overlap": 0.95}, {"property": RECT, "aspect": [16]},
])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_shipped_example_plan_is_valid_and_json_serialisable():
    plan = plan_patrol(json.loads((REPO / "patrol_plan.example.json").read_text()))
    assert len(plan["drones"]) == 2 and plan["coverage"]["fraction"] >= 0.99
    json.dumps(plan)


def test_plan_endpoint_and_map_layer_are_wired():
    assert 'parsed_path.path == "/get_plan"' in (REPO / "clearcam.py").read_text()
    assert "/get_plan" in (REPO / "flagmap.html").read_text(encoding="utf-8")