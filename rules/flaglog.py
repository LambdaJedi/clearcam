"""Read saved flag events back from disk, for the map view.

Every flag event is an image plus a sidecar .json written by ClearCam
(cameras/<cam>/event_images/<date>/<ts>_flag.json). This module only reads those files.
"""
import json
from pathlib import Path


def list_flags(base_dir, cam: str | None = None, date: str | None = None, limit: int = 200) -> list[dict]:
    """Newest-first list of flag events. One entry per sidecar; unreadable or flag-less sidecars are skipped."""
    base = Path(base_dir)
    cams = base / "cameras"
    if not cams.exists():
        return []
    out = []
    for side in cams.glob("*/event_images/*/*.json"):
        cam_name, folder = side.parts[-4], side.parts[-2]
        if (cam and cam_name != cam) or (date and folder != date):
            continue
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        flags = data.get("flags") or []
        if not flags:
            continue
        image = side.with_suffix(".jpg")
        tel = data.get("telemetry") or {}
        out.append({
            "cam": cam_name, "date": folder, "ts": data.get("ts"), "wallclock": data.get("wallclock", 0),
            "image": f"/{image.relative_to(base)}".replace("\\", "/") if image.exists() else None,
            "drone": [tel["lat"], tel["lon"]] if "lat" in tel and "lon" in tel else None,
            "flags": [{"track_id": f.get("track_id"), "rule": f.get("rule"), "reason": f.get("reason"),
                       "gps": f.get("gps")} for f in flags],
        })
    out.sort(key=lambda e: e["wallclock"], reverse=True)
    return out[:max(0, int(limit))]


def load_zones(config_path) -> list[dict]:
    """Restricted-zone polygons from patrol_rules.json, for drawing on the map. Missing/invalid file -> []."""
    p = Path(config_path)
    if not p.exists():
        return []
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [{"name": r.get("name", "restricted zone"), "polygon": r["polygon"]}
            for r in cfg.get("rules", []) if r.get("type") == "restricted_zone" and r.get("polygon")]