"""Telemetry from a patrol plan: a camera named drone_<n> flies drone n's planned route."""
import json
import re
from pathlib import Path

from sources.telemetry import SimulatedPatrol

CAMERA_NAME = re.compile(r"^drone[_-]?(\d+)$", re.IGNORECASE)


def provider_for_camera(name: str, plan_path) -> SimulatedPatrol | None:
    """SimulatedPatrol flying this camera's planned route, or None (-> default patrol) if there is none."""
    m = CAMERA_NAME.match(name or "")
    if not m or plan_path is None or not Path(plan_path).exists():
        return None
    try:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        drone = next(d for d in plan["drones"] if int(d["id"]) == int(m.group(1)))
        settings = plan.get("settings", {})
        return SimulatedPatrol(waypoints=drone["route"], speed_mps=settings.get("speed_mps", 5.0),
                               altitude_m=settings.get("altitude_m", 40.0))
    except (OSError, ValueError, KeyError, StopIteration, TypeError) as e:
        print(f"{name}: could not load a planned route from {plan_path} ({e}); using the default patrol")
        return None
