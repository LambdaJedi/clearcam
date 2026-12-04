import json
from pathlib import Path

from rules.flaglog import list_flags, load_zones

REPO = Path(__file__).resolve().parents[1]


def _event(base, cam, date, ts, wall, flags=True, gps=(-26.2048, 28.0474), image=True):
    d = base / "cameras" / cam / "event_images" / date
    d.mkdir(parents=True, exist_ok=True)
    side = {"cam": cam, "ts": ts, "wallclock": wall, "telemetry": {"lat": -26.2045, "lon": 28.0478}}
    if flags:
        side["flags"] = [{"track_id": 1, "class_id": 0, "rule": "restricted_zone",
                          "reason": "restricted zone: north yard", "box": [1, 2, 3, 4], "gps": list(gps), "new": True}]
    (d / f"{ts}_flag.json").write_text(json.dumps(side))
    if image:
        (d / f"{ts}_flag.jpg").write_bytes(b"\xff\xd8")


def test_missing_data_dir_gives_empty_list(tmp_path):
    assert list_flags(tmp_path) == []


def test_lists_newest_first_with_urls_and_gps(tmp_path):
    _event(tmp_path, "drone_sim", "2026-12-01", 10, 100.0)
    _event(tmp_path, "drone_sim", "2026-12-01", 20, 200.0)
    out = list_flags(tmp_path)
    assert [e["ts"] for e in out] == [20, 10]
    e = out[0]
    assert e["image"] == "/cameras/drone_sim/event_images/2026-12-01/20_flag.jpg"
    assert e["drone"] == [-26.2045, 28.0478]
    assert e["flags"][0]["gps"] == [-26.2048, 28.0474] and e["flags"][0]["rule"] == "restricted_zone"


def test_skips_sidecars_without_flags_and_bad_json(tmp_path):
    _event(tmp_path, "cam", "2026-12-01", 1, 1.0, flags=False)       # plain telemetry sidecar from a normal alert
    bad = tmp_path / "cameras" / "cam" / "event_images" / "2026-12-01" / "2_flag.json"
    bad.write_text("{not json")
    _event(tmp_path, "cam", "2026-12-01", 3, 3.0)
    assert [e["ts"] for e in list_flags(tmp_path)] == [3]


def test_filters_and_limit(tmp_path):
    _event(tmp_path, "a", "2026-12-01", 1, 1.0)
    _event(tmp_path, "b", "2026-12-02", 2, 2.0)
    _event(tmp_path, "b", "2026-12-02", 3, 3.0)
    assert {e["cam"] for e in list_flags(tmp_path, cam="b")} == {"b"}
    assert [e["ts"] for e in list_flags(tmp_path, date="2026-12-01")] == [1]
    assert len(list_flags(tmp_path, limit=2)) == 2 and list_flags(tmp_path, limit=0) == []


def test_missing_image_gives_null_url(tmp_path):
    _event(tmp_path, "a", "2026-12-01", 1, 1.0, image=False)
    assert list_flags(tmp_path)[0]["image"] is None


def test_load_zones(tmp_path):
    assert load_zones(tmp_path / "none.json") == []
    f = tmp_path / "r.json"
    f.write_text("oops")
    assert load_zones(f) == []
    zones = load_zones(REPO / "patrol_rules.example.json")
    assert len(zones) == 1 and zones[0]["name"] == "north yard" and len(zones[0]["polygon"]) == 4


def test_map_page_and_endpoints_are_wired():
    html = (REPO / "flagmap.html").read_text(encoding="utf-8")
    assert "/get_flags" in html and "/get_zones" in html
    src = (REPO / "clearcam.py").read_text()
    for path in ('"/map"', '"/get_flags"', '"/get_zones"'):
        assert f"parsed_path.path == {path}" in src