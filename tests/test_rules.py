import json
from datetime import datetime

import numpy as np
import pytest

from rules import (AfterHoursRule, LoiteringRule, RestrictedZoneRule, RuleEngine, build_engine, draw_flagged,
                   load_rules, meters_between, pixel_to_gps, point_in_polygon)

LAT, LON = -26.2045, 28.0478
TEL = {"lat": LAT, "lon": LON, "altitude_m": 40.0, "heading_deg": 0.0}
HW = (480, 640)
CENTER_BOX = (310, 230, 330, 250)  # person right under the drone
SQUARE = [(LAT + 0.0005, LON - 0.0005), (LAT + 0.0005, LON + 0.0005), (LAT - 0.0005, LON + 0.0005), (LAT - 0.0005, LON - 0.0005)]


def trk(tid=1, box=CENTER_BOX, cls=0):
    return (tid, cls, *box, 0.9)


def at(h, m=0):
    return datetime(2026, 5, 4, h, m).timestamp()


def test_geometry():
    assert point_in_polygon(LAT, LON, SQUARE) and not point_in_polygon(LAT + 0.01, LON, SQUARE)
    assert meters_between(LAT, LON, LAT + 0.001, LON) == pytest.approx(111.3, abs=0.5)
    lat, lon = pixel_to_gps(320, 240, 640, 480, LAT, LON, 40, 0)
    assert (lat, lon) == pytest.approx((LAT, LON))
    lat2, _ = pixel_to_gps(320, 0, 640, 480, LAT, LON, 40, 0)      # top of image = ahead = north
    assert lat2 > LAT
    _, lon2 = pixel_to_gps(320, 0, 640, 480, LAT, LON, 40, 90)     # heading east: ahead = east
    assert lon2 > LON


def test_restricted_zone_flags_inside_only():
    eng = RuleEngine([RestrictedZoneRule(SQUARE, name="yard")])
    flags = eng.evaluate([trk()], TEL, HW, now=1000)
    assert [f.rule for f in flags] == ["restricted_zone"] and "yard" in flags[0].reason
    far = {**TEL, "lat": LAT + 0.01}
    assert RuleEngine([RestrictedZoneRule(SQUARE)]).evaluate([trk()], far, HW, now=1000) == []


def test_no_telemetry_means_no_zone_flags_and_no_crash():
    eng = RuleEngine([RestrictedZoneRule(SQUARE)])
    assert eng.evaluate([trk()], {}, HW, now=1000) == []
    assert eng.evaluate([trk()], None, HW, now=1001) == []


def test_class_filter_ignores_non_people():
    eng = RuleEngine([RestrictedZoneRule(SQUARE)])
    assert eng.evaluate([trk(cls=2)], TEL, HW, now=1000) == []


def test_after_hours_window_including_midnight_wrap():
    day = RuleEngine([AfterHoursRule("06:00-20:00")])
    assert day.evaluate([trk()], {}, HW, now=at(12)) == []
    assert len(day.evaluate([trk()], {}, HW, now=at(23))) == 1
    night = RuleEngine([AfterHoursRule("22:00-05:00")])     # allowed overnight
    assert night.evaluate([trk()], {}, HW, now=at(23)) == []
    assert len(night.evaluate([trk()], {}, HW, now=at(12))) == 1


def test_after_hours_rejects_bad_window():
    for bad in ("nonsense", "06:00-06:00", "25:00-26:00"):
        with pytest.raises(ValueError):
            AfterHoursRule(bad)


def test_loitering_needs_time_and_stillness():
    eng = RuleEngine([LoiteringRule(radius_m=3, seconds=20)])
    flags = []
    for t in range(0, 31, 5):
        flags = eng.evaluate([trk()], TEL, HW, now=1000 + t)
    assert [f.rule for f in flags] == ["loitering"]
    eng2 = RuleEngine([LoiteringRule(radius_m=3, seconds=20)])
    out = []
    for i, t in enumerate(range(0, 31, 5)):                 # walking: moves ~10 px (~metres) per step
        out = eng2.evaluate([trk(box=(10 + i * 100, 230, 30 + i * 100, 250))], TEL, HW, now=1000 + t)
    assert out == []
    eng3 = RuleEngine([LoiteringRule(radius_m=3, seconds=20)])
    assert eng3.evaluate([trk()], TEL, HW, now=1000) == []  # just arrived


def test_min_seconds_gates_all_rules():
    eng = RuleEngine([RestrictedZoneRule(SQUARE, min_seconds=10)])
    assert eng.evaluate([trk()], TEL, HW, now=1000) == []
    assert len(eng.evaluate([trk()], TEL, HW, now=1011)) == 1


def test_cooldown_marks_new_only_once():
    eng = RuleEngine([RestrictedZoneRule(SQUARE)], cooldown_s=60)
    assert eng.evaluate([trk()], TEL, HW, now=1000)[0].new is True
    assert eng.evaluate([trk()], TEL, HW, now=1010)[0].new is False   # still flagged (stays red), not a new event
    assert eng.evaluate([trk()], TEL, HW, now=1061)[0].new is True
    assert eng.evaluate([trk(tid=2)], TEL, HW, now=1062)[0].new is True  # different person


def test_stale_tracks_are_forgotten():
    eng = RuleEngine([LoiteringRule(radius_m=3, seconds=20)])
    eng.evaluate([trk()], TEL, HW, now=1000)
    eng.evaluate([], TEL, HW, now=1100)
    assert 1 not in eng._book.positions and 1 not in eng._book.first_seen


def test_config_loading(tmp_path):
    assert load_rules(None).rules == [] and load_rules(tmp_path / "missing.json").rules == []
    cfg = {"cooldown_s": 5, "rules": [{"type": "after_hours", "allowed": "06:00-20:00"},
                                      {"type": "loitering", "radius_m": 2, "seconds": 10},
                                      {"type": "restricted_zone", "polygon": [list(p) for p in SQUARE], "classes": [0]}]}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(cfg))
    eng = load_rules(f)
    assert [r.type for r in eng.rules] == ["after_hours", "loitering", "restricted_zone"] and eng.cooldown_s == 5
    with pytest.raises(ValueError, match="unknown type"):
        build_engine({"rules": [{"type": "nope"}]})
    with pytest.raises(ValueError, match="at least 3"):
        build_engine({"rules": [{"type": "restricted_zone", "polygon": [[0, 0]]}]})
    with pytest.raises(ValueError):
        build_engine({"rules": [{"type": "loitering", "bogus": 1}]})


def test_shipped_example_config_is_valid():
    from pathlib import Path
    eng = load_rules(Path(__file__).resolve().parents[1] / "patrol_rules.example.json")
    assert len(eng.rules) == 3


def test_overlay_draws_red_only_for_flagged():
    eng = RuleEngine([RestrictedZoneRule(SQUARE)])
    flags = eng.evaluate([trk(1), trk(2, box=(100, 100, 140, 160))], {**TEL}, HW, now=1000)
    flagged_ids = {f.track_id for f in flags}
    img = np.zeros((480, 640, 3), np.uint8)
    out = draw_flagged(img, [trk(1), trk(9, box=(500, 300, 540, 360))], flags)
    assert (out[230:250, 310, :] == (0, 0, 255)).all() or (out[240, 308:313] == (0, 0, 255)).any()
    assert tuple(out[300, 500]) == (80, 200, 80) or tuple(out[300:302, 500][0]) == (80, 200, 80)
    assert 1 in flagged_ids


def test_overlay_label_stays_inside_frame_for_box_at_right_edge():
    eng = RuleEngine([RestrictedZoneRule(SQUARE, name="north yard")])
    box = (600, 100, 630, 180)
    flags = eng.evaluate([trk(1, box=box)], {**TEL, "lon": LON}, HW, now=1000)
    tr = trk(1, box=box)
    flags = [f.__class__(**{**f.__dict__, "track_id": 1}) for f in (flags or [])] or []
    from rules.engine import Flag
    flags = [Flag(1, 0, "restricted_zone", "restricted zone: north yard", box)]
    out = draw_flagged(np.zeros((480, 640, 3), np.uint8), [tr], flags)
    label = out[85:100, :, 2] > 200                      # red label strip above the box
    xs = np.where(label.any(axis=0))[0]
    assert xs.max() <= 639 and xs.min() < 500            # label slid left instead of running off the right edge