"""Plan patrol routes for one or more drones over a property.

    python tools/plan_patrol.py data/patrol_plan.json            # writes data/patrol_routes.json
    python tools/plan_patrol.py data/patrol_plan.json --drones 3 # try a different drone count

The map (http://localhost:8080/map) draws the zones and routes from patrol_routes.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import plan_patrol, load_plan_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="patrol_plan.json")
    ap.add_argument("--out", default=None, help="output file (default: patrol_routes.json next to the config)")
    ap.add_argument("--drones", type=int, default=None, help="override the number of drones")
    args = ap.parse_args()
    cfg = load_plan_config(args.config)
    if args.drones:
        cfg["drones"] = args.drones
    try:
        plan = plan_patrol(cfg)
    except ValueError as e:
        print(f"Invalid plan: {e}")
        return 2
    out = Path(args.out) if args.out else Path(args.config).with_name("patrol_routes.json")
    out.write_text(json.dumps(plan))
    fp = plan["footprint"]
    print(f"Property {plan['property_area_ha']} ha | camera sees {fp['width_m']} m wide | lane spacing {fp['lane_spacing_m']} m")
    for d in plan["drones"]:
        flag = "ok" if d["within_endurance"] else "TOO LONG"
        print(f"  drone {d['id']}: {d['area_m2'] / 10000:.1f} ha, {len(d['route'])} waypoints, "
              f"{d['length_m'] / 1000:.2f} km, ~{d['est_minutes']} min per lap [{flag}]")
    print(f"Coverage: {plan['coverage']['fraction']:.1%} of {plan['coverage']['sampled_points']} sample points")
    for w in plan["warnings"]:
        print(f"WARNING: {w}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())