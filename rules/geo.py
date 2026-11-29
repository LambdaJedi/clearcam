"""Small geometry helpers for patrol rules (no third-party deps)."""
import math

M_PER_DEG_LAT = 111_320.0


def pixel_to_gps(cx: float, cy: float, frame_w: int, frame_h: int,
                 lat: float, lon: float, altitude_m: float, heading_deg: float,
                 hfov_deg: float = 80.0) -> tuple[float, float]:
    """Approximate ground position (lat, lon) of an image pixel.

    Assumes a nadir (straight-down) camera whose image 'up' points along the
    drone's heading and whose horizontal field of view is hfov_deg. Good enough
    for a rule engine; replace with a real camera model if you add gimbal pitch.
    """
    if altitude_m <= 0:
        return lat, lon
    ground_w = 2.0 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)
    mpp = ground_w / frame_w
    right = (cx - frame_w / 2.0) * mpp
    up = (frame_h / 2.0 - cy) * mpp
    th = math.radians(heading_deg)
    east = right * math.cos(th) + up * math.sin(th)
    north = -right * math.sin(th) + up * math.cos(th)
    return (lat + north / M_PER_DEG_LAT,
            lon + east / (M_PER_DEG_LAT * math.cos(math.radians(lat))))


def point_in_polygon(lat: float, lon: float, polygon) -> bool:
    """Ray casting. polygon is a sequence of (lat, lon) vertices."""
    inside = False
    n = len(polygon)
    for i in range(n):
        y1, x1 = polygon[i]
        y2, x2 = polygon[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            x_cross = (x2 - x1) * (lat - y1) / (y2 - y1) + x1
            if lon < x_cross:
                inside = not inside
    return inside


def meters_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dy = (lat2 - lat1) * M_PER_DEG_LAT
    dx = (lon2 - lon1) * M_PER_DEG_LAT * math.cos(math.radians((lat1 + lat2) / 2.0))
    return math.hypot(dx, dy)