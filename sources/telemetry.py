"""Telemetry providers: where the drone is, as a function of time.

A real drone sends video and telemetry over separate links (e.g. RTSP + MAVLink),
so telemetry is modelled separately from frames. Swap SimulatedPatrol for a
MAVLink-backed provider later without touching the pipeline.
"""
import math
from abc import ABC, abstractmethod

M_PER_DEG_LAT = 111_320.0

# ~90 x 100 m square near Johannesburg; one lap is ~76 s at 5 m/s.
DEFAULT_ROUTE = [
    (-26.2041, 28.0473),
    (-26.2041, 28.0482),
    (-26.2050, 28.0482),
    (-26.2050, 28.0473),
]


class TelemetryProvider(ABC):
    @abstractmethod
    def sample(self, t: float) -> dict:
        """Telemetry at t seconds after the stream started. Plain JSON-able values."""


class SimulatedPatrol(TelemetryProvider):
    """Flies a polyline of (lat, lon) waypoints at constant speed, optionally looping."""

    def __init__(self, waypoints=None, speed_mps: float = 5.0, altitude_m: float = 40.0,
                 battery_start: float = 100.0, battery_drain_per_min: float = 1.0, loop: bool = True):
        pts = [tuple(p) for p in (waypoints if waypoints is not None else DEFAULT_ROUTE)]
        if len(pts) < 2:
            raise ValueError("a patrol route needs at least two waypoints")
        if speed_mps <= 0:
            raise ValueError("speed_mps must be positive")
        self.speed_mps = float(speed_mps)
        self.altitude_m = float(altitude_m)
        self.battery_start = float(battery_start)
        self.battery_drain_per_min = float(battery_drain_per_min)
        self.loop = loop
        self._pts = pts + ([pts[0]] if loop else [])
        self._legs = []  # (length_m, bearing_deg)
        for (la1, lo1), (la2, lo2) in zip(self._pts, self._pts[1:]):
            dy = (la2 - la1) * M_PER_DEG_LAT
            dx = (lo2 - lo1) * M_PER_DEG_LAT * math.cos(math.radians((la1 + la2) / 2))
            self._legs.append((math.hypot(dx, dy), (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0))
        self._total = sum(length for length, _ in self._legs)
        if self._total <= 0:
            raise ValueError("route has zero length")

    def sample(self, t: float) -> dict:
        t = max(0.0, float(t))
        dist = self.speed_mps * t
        if self.loop:
            laps, d = int(dist // self._total), dist % self._total
        else:
            laps, d = 0, min(dist, self._total)
        acc = 0.0
        idx, frac = 0, 0.0
        for i, (length, _) in enumerate(self._legs):
            idx = i
            if d <= acc + length or i == len(self._legs) - 1:
                frac = (d - acc) / length if length > 0 else 0.0
                break
            acc += length
        (la1, lo1), (la2, lo2) = self._pts[idx], self._pts[idx + 1]
        frac = min(max(frac, 0.0), 1.0)
        return {
            "lat": round(la1 + (la2 - la1) * frac, 6),
            "lon": round(lo1 + (lo2 - lo1) * frac, 6),
            "altitude_m": self.altitude_m,
            "heading_deg": round(self._legs[idx][1], 1),
            "speed_mps": self.speed_mps,
            "battery_pct": round(max(0.0, self.battery_start - self.battery_drain_per_min * t / 60.0), 1),
            "waypoint": idx,
            "patrol_loop": laps,
        }