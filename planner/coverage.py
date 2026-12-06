"""Coverage planner: split a property between N drones and give each a lawn-mower sweep.

Everything runs in a local metric frame (x east, y north, metres) around the property centroid.
Lane spacing comes from the camera footprint, so neighbouring lanes overlap a little and leave no gaps.
The result is checked: sample points over the property and measure how many fall inside some drone's camera
footprint (conservative: only the survey lanes count, not the transit legs between them).
"""
import json
import math
from pathlib import Path

from rules.geo import M_PER_DEG_LAT

DEFAULTS = {"drones": 1, "altitude_m": 40.0, "hfov_deg": 80.0, "aspect": [16, 9], "overlap": 0.2,
            "speed_mps": 5.0, "endurance_min": 25.0}
RESERVE = 0.8  # plan to use at most 80% of battery endurance


# ---------------------------------------------------------------- frames
class Frame:
    def __init__(self, polygon_latlon):
        self.lat0 = sum(p[0] for p in polygon_latlon) / len(polygon_latlon)
        self.lon0 = sum(p[1] for p in polygon_latlon) / len(polygon_latlon)
        self._kx = M_PER_DEG_LAT * math.cos(math.radians(self.lat0))

    def to_local(self, lat, lon):
        return ((lon - self.lon0) * self._kx, (lat - self.lat0) * M_PER_DEG_LAT)

    def to_latlon(self, x, y):
        return (self.lat0 + y / M_PER_DEG_LAT, self.lon0 + x / self._kx)


def area(poly) -> float:
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def point_in_poly(x, y, poly) -> bool:
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


# ---------------------------------------------------------------- camera
def footprint(altitude_m, hfov_deg, aspect, overlap):
    """Ground size seen by a straight-down camera, and the lane spacing that gives the requested side overlap."""
    width = 2.0 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)
    height = width * aspect[1] / aspect[0]
    return {"width_m": width, "height_m": height, "lane_spacing_m": width * (1.0 - overlap)}


# ---------------------------------------------------------------- splitting
def _clip(poly, axis, value, keep_below):
    """Sutherland-Hodgman clip against the half-plane coord[axis] <= value (or >= value)."""
    def inside(p):
        return p[axis] <= value if keep_below else p[axis] >= value

    def cross(a, b):
        t = (value - a[axis]) / (b[axis] - a[axis])
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if inside(a):
            out.append(a)
            if not inside(b):
                out.append(cross(a, b))
        elif inside(b):
            out.append(cross(a, b))
    return out


def split_equal_area(poly, n):
    """Cut the polygon into n strips of equal area along its longer bounding-box side."""
    if n == 1:
        return [list(poly)]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    axis = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
    lo, hi = (min(xs), max(xs)) if axis == 0 else (min(ys), max(ys))
    total = area(poly)
    cuts = [lo]
    for k in range(1, n):
        target = total * k / n
        a, b = lo, hi
        for _ in range(60):
            mid = (a + b) / 2
            piece = _clip(poly, axis, mid, True)
            if (area(piece) if len(piece) >= 3 else 0.0) < target:
                a = mid
            else:
                b = mid
        cuts.append((a + b) / 2)
    cuts.append(hi)
    zones = []
    for k in range(n):
        z = _clip(poly, axis, cuts[k + 1], True) if k < n - 1 else list(poly)
        if k > 0:
            z = _clip(z, axis, cuts[k], False)
        zones.append(z)
    return zones


# ---------------------------------------------------------------- lanes
def sweep_lanes(zone, spacing):
    """Parallel survey lines across a zone, as a list of lanes; each lane is a list of ((x,y),(x,y)) segments."""
    xs, ys = [p[0] for p in zone], [p[1] for p in zone]
    swap = (max(xs) - min(xs)) < (max(ys) - min(ys))      # lanes run along the longer side
    uv = [(p[1], p[0]) if swap else p for p in zone]
    vmin, vmax = min(p[1] for p in uv), max(p[1] for p in uv)
    n = max(1, math.ceil((vmax - vmin) / spacing))
    step = (vmax - vmin) / n
    lanes = []
    for i in range(n):
        c = vmin + (i + 0.5) * step
        us = []
        for j in range(len(uv)):
            (u1, v1), (u2, v2) = uv[j], uv[(j + 1) % len(uv)]
            if (v1 <= c < v2) or (v2 <= c < v1):
                us.append(u1 + (c - v1) * (u2 - u1) / (v2 - v1))
        us.sort()
        segs = []
        for k in range(0, len(us) - 1, 2):
            if us[k + 1] - us[k] > 1e-6:
                a, b = (us[k], c), (us[k + 1], c)
                segs.append(tuple((q[1], q[0]) for q in (a, b)) if swap else (a, b))
        lanes.append(segs)
    return lanes


def _route_from_lanes(lanes):
    """Boustrophedon order: every other lane is flown in reverse. Returns (waypoints, survey_segments)."""
    pts, survey = [], []
    for i, segs in enumerate(lanes):
        ordered = segs if i % 2 == 0 else [(b, a) for a, b in reversed(segs)]
        for a, b in ordered:
            pts += [a, b]
            survey.append((a, b))
    return pts, survey


def _length(pts, closed=True):
    n = len(pts)
    return sum(math.dist(pts[i], pts[(i + 1) % n]) for i in range(n if closed else n - 1)) if n > 1 else 0.0


# ---------------------------------------------------------------- coverage check
def _dist_point_segment(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def coverage_fraction(poly, survey_segments, half_width, max_gaps=50):
    """Share of the property within half_width (metres) of a survey lane. Returns (fraction, gap points, n)."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    step = max(5.0, math.sqrt(area(poly) / 5000.0))
    pts = []
    y = min(ys) + step / 2
    while y < max(ys):
        x = min(xs) + step / 2
        while x < max(xs):
            if point_in_poly(x, y, poly):
                pts.append((x, y))
            x += step
        y += step
    if not pts:
        return 1.0, [], 0
    gaps = [p for p in pts if all(_dist_point_segment(p[0], p[1], a, b) > half_width for a, b in survey_segments)]
    return 1.0 - len(gaps) / len(pts), gaps[:max_gaps], len(pts)


# ---------------------------------------------------------------- plan
def validate(config: dict) -> dict:
    cfg = {**DEFAULTS, **config}
    prop = cfg.get("property")
    if not prop or len(prop) < 3:
        raise ValueError("'property' needs at least 3 [lat, lon] corner points")
    cfg["drones"] = int(cfg["drones"])
    if cfg["drones"] < 1:
        raise ValueError("'drones' must be at least 1")
    for key in ("altitude_m", "speed_mps", "endurance_min"):
        if not cfg[key] > 0:
            raise ValueError(f"'{key}' must be positive")
    if not 0 < cfg["hfov_deg"] < 180:
        raise ValueError("'hfov_deg' must be between 0 and 180")
    if not 0 <= cfg["overlap"] < 0.9:
        raise ValueError("'overlap' must be between 0 and 0.9")
    if len(cfg["aspect"]) != 2 or min(cfg["aspect"]) <= 0:
        raise ValueError("'aspect' must be two positive numbers, e.g. [16, 9]")
    return cfg


def plan_patrol(config: dict) -> dict:
    cfg = validate(config)
    prop = [(float(a), float(b)) for a, b in cfg["property"]]
    fr = Frame(prop)
    poly = [fr.to_local(*p) for p in prop]
    fp = footprint(cfg["altitude_m"], cfg["hfov_deg"], cfg["aspect"], cfg["overlap"])
    zones = split_equal_area(poly, cfg["drones"])

    drones, all_survey, warnings = [], [], []
    for i, z in enumerate(zones, start=1):
        lanes = sweep_lanes(z, fp["lane_spacing_m"])
        route, survey = _route_from_lanes(lanes)
        all_survey += survey
        length = _length(route)
        minutes = length / cfg["speed_mps"] / 60.0
        ok = minutes <= cfg["endurance_min"] * RESERVE
        if not ok:
            warnings.append(f"drone {i}: one lap takes ~{minutes:.0f} min, over the {RESERVE:.0%} battery limit "
                            f"({cfg['endurance_min'] * RESERVE:.0f} min); use more drones or a larger spacing")
        drones.append({"id": i, "area_m2": round(area(z), 1), "length_m": round(length, 1),
                       "est_minutes": round(minutes, 1), "within_endurance": ok,
                       "zone": [list(fr.to_latlon(*p)) for p in z],
                       "route": [list(fr.to_latlon(*p)) for p in route]})
    frac, gaps, sampled = coverage_fraction(poly, all_survey, fp["width_m"] / 2.0)
    if frac < 0.98:
        warnings.append(f"only {frac:.1%} of the property is covered (concave shape or narrow corners)")
    return {"drones": drones, "footprint": {k: round(v, 2) for k, v in fp.items()},
            "coverage": {"fraction": round(frac, 4), "sampled_points": sampled,
                         "gaps": [list(fr.to_latlon(*p)) for p in gaps]},
            "property_area_ha": round(area(poly) / 10000.0, 2), "warnings": warnings}


def load_plan_config(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))