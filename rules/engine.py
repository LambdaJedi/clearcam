"""Suspicious-activity rules for patrols.

Pipeline: tracked detections + frame telemetry + wall-clock time  ->  Flags.
A Flag says which tracked object tripped which rule and why. The caller draws
flagged boxes red and saves an event when a flag is *new* (first time, or again
after the cooldown), so one person does not produce an event every frame.
"""
import json
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from rules.geo import meters_between, pixel_to_gps, point_in_polygon

HISTORY_S = 300.0      # how long per-track history is kept
STALE_S = 30.0         # drop a track not seen for this long
PERSON = 0             # COCO class id


@dataclass(frozen=True)
class Track:
    track_id: int
    class_id: int
    box: tuple          # x1, y1, x2, y2 in pixels
    score: float = 0.0


@dataclass(frozen=True)
class Flag:
    track_id: int
    class_id: int
    rule: str           # rule type, e.g. "restricted_zone"
    reason: str         # human readable, drawn on the image
    box: tuple
    gps: tuple | None = None
    new: bool = False

    def to_dict(self) -> dict:
        return {"track_id": int(self.track_id), "class_id": int(self.class_id), "rule": self.rule,
                "reason": self.reason, "box": [float(v) for v in self.box],
                "gps": None if self.gps is None else [self.gps[0], self.gps[1]], "new": self.new}


class TrackBook:
    """Per-track first/last seen times and ground-position history."""

    def __init__(self):
        self.first_seen: dict[int, float] = {}
        self.last_seen: dict[int, float] = {}
        self.positions: dict[int, deque] = {}   # track_id -> deque[(t, lat, lon)]

    def update(self, tracks, gps_by_id: dict, now: float) -> None:
        for tr in tracks:
            self.first_seen.setdefault(tr.track_id, now)
            self.last_seen[tr.track_id] = now
            if tr.track_id in gps_by_id:
                self.positions.setdefault(tr.track_id, deque(maxlen=2000)).append((now, *gps_by_id[tr.track_id]))
        for tid in [t for t, seen in self.last_seen.items() if now - seen > STALE_S]:
            self.first_seen.pop(tid, None)
            self.last_seen.pop(tid, None)
            self.positions.pop(tid, None)
        for hist in self.positions.values():
            while hist and now - hist[0][0] > HISTORY_S:
                hist.popleft()

    def age(self, track_id: int, now: float) -> float:
        return max(0.0, now - self.first_seen.get(track_id, now))  # clamp: survives clock steps


@dataclass
class Context:
    now: float
    tracks: list
    gps: dict            # track_id -> (lat, lon), only when telemetry is available
    book: TrackBook


class Rule(ABC):
    type: str = "rule"

    def __init__(self, name: str | None = None, classes=(PERSON,), min_seconds: float = 0.0):
        self.name = name or self.type
        self.classes = set(int(c) for c in classes)
        self.min_seconds = float(min_seconds)

    def _candidates(self, ctx: Context):
        for tr in ctx.tracks:
            if tr.class_id in self.classes and ctx.book.age(tr.track_id, ctx.now) >= self.min_seconds:
                yield tr

    @abstractmethod
    def evaluate(self, ctx: Context) -> list[Flag]: ...


class RestrictedZoneRule(Rule):
    """Flag a tracked object whose ground position is inside a GPS polygon."""
    type = "restricted_zone"

    def __init__(self, polygon, name: str | None = None, **kw):
        super().__init__(name=name, **kw)
        if len(polygon) < 3:
            raise ValueError("restricted_zone needs a polygon of at least 3 [lat, lon] points")
        self.polygon = [(float(a), float(b)) for a, b in polygon]

    def evaluate(self, ctx):
        flags = []
        for tr in self._candidates(ctx):
            pos = ctx.gps.get(tr.track_id)
            if pos and point_in_polygon(pos[0], pos[1], self.polygon):
                flags.append(Flag(tr.track_id, tr.class_id, self.type,
                                  f"restricted zone: {self.name}", tr.box, pos))
        return flags


class AfterHoursRule(Rule):
    """Flag presence outside an allowed local-time window, e.g. "06:00-20:00"."""
    type = "after_hours"

    def __init__(self, allowed: str, name: str | None = None, **kw):
        super().__init__(name=name, **kw)
        self.start, self.end = self._parse(allowed)
        self.allowed = allowed

    @staticmethod
    def _parse(text: str) -> tuple[int, int]:
        try:
            a, b = text.split("-")
            (h1, m1), (h2, m2) = (a.split(":"), b.split(":"))
            start, end = int(h1) * 60 + int(m1), int(h2) * 60 + int(m2)
        except Exception as e:
            raise ValueError(f"after_hours 'allowed' must look like 06:00-20:00, got {text!r}") from e
        if not (0 <= start < 1440 and 0 <= end < 1440) or start == end:
            raise ValueError(f"after_hours window {text!r} is empty or out of range")
        return start, end

    def _allowed_now(self, now: float) -> bool:
        t = datetime.fromtimestamp(now)
        m = t.hour * 60 + t.minute
        return (self.start <= m < self.end) if self.start < self.end else (m >= self.start or m < self.end)

    def evaluate(self, ctx):
        if self._allowed_now(ctx.now):
            return []
        return [Flag(tr.track_id, tr.class_id, self.type,
                     f"after hours (allowed {self.allowed})", tr.box, ctx.gps.get(tr.track_id))
                for tr in self._candidates(ctx)]


class LoiteringRule(Rule):
    """Flag an object that stays within radius_m for `seconds` (needs telemetry for ground positions)."""
    type = "loitering"

    def __init__(self, radius_m: float = 3.0, seconds: float = 20.0, name: str | None = None, **kw):
        super().__init__(name=name, **kw)
        if radius_m <= 0 or seconds <= 0:
            raise ValueError("loitering needs positive radius_m and seconds")
        self.radius_m, self.seconds = float(radius_m), float(seconds)

    def evaluate(self, ctx):
        flags = []
        for tr in self._candidates(ctx):
            pts = [p for p in ctx.book.positions.get(tr.track_id, ()) if p[0] >= ctx.now - self.seconds]
            if len(pts) < 2 or pts[-1][0] - pts[0][0] < self.seconds * 0.8:
                continue
            clat = sum(p[1] for p in pts) / len(pts)
            clon = sum(p[2] for p in pts) / len(pts)
            if max(meters_between(clat, clon, p[1], p[2]) for p in pts) <= self.radius_m:
                flags.append(Flag(tr.track_id, tr.class_id, self.type,
                                  f"loitering > {self.seconds:g}s", tr.box, (clat, clon)))
        return flags


class RuleEngine:
    def __init__(self, rules=(), cooldown_s: float = 60.0, hfov_deg: float = 80.0):
        self.rules = list(rules)
        self.cooldown_s = float(cooldown_s)
        self.hfov_deg = float(hfov_deg)
        self._book = TrackBook()
        self._reported: dict[tuple, float] = {}

    def _gps_for(self, tracks, telemetry: dict, frame_hw) -> dict:
        try:
            lat, lon = float(telemetry["lat"]), float(telemetry["lon"])
            alt, head = float(telemetry["altitude_m"]), float(telemetry["heading_deg"])
        except (KeyError, TypeError, ValueError):
            return {}
        h, w = frame_hw
        return {tr.track_id: pixel_to_gps((tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2,
                                          w, h, lat, lon, alt, head, self.hfov_deg) for tr in tracks}

    def evaluate(self, tracks, telemetry: dict, frame_hw, now: float | None = None) -> list[Flag]:
        """tracks: iterable of Track or (track_id, class_id, x1, y1, x2, y2, score) tuples."""
        if not self.rules:
            return []
        now = time.time() if now is None else now
        tracks = [t if isinstance(t, Track) else Track(int(t[0]), int(t[1]), tuple(float(v) for v in t[2:6]),
                                                       float(t[6]) if len(t) > 6 else 0.0) for t in tracks]
        gps = self._gps_for(tracks, telemetry or {}, frame_hw)
        self._book.update(tracks, gps, now)
        ctx = Context(now, tracks, gps, self._book)
        out = []
        for rule in self.rules:
            for f in rule.evaluate(ctx):
                key = (rule.name, f.track_id)
                is_new = now - self._reported.get(key, -1e18) >= self.cooldown_s
                if is_new:
                    self._reported[key] = now
                out.append(replace(f, new=is_new))
        return out


RULE_TYPES = {"restricted_zone": RestrictedZoneRule, "after_hours": AfterHoursRule, "loitering": LoiteringRule}


def build_engine(config: dict) -> RuleEngine:
    rules = []
    for i, spec in enumerate(config.get("rules", [])):
        spec = dict(spec)
        rtype = spec.pop("type", None)
        if rtype not in RULE_TYPES:
            raise ValueError(f"rule #{i}: unknown type {rtype!r} (expected one of {sorted(RULE_TYPES)})")
        spec.pop("hfov_deg", None)  # engine-wide, see below
        try:
            rules.append(RULE_TYPES[rtype](**spec))
        except TypeError as e:
            raise ValueError(f"rule #{i} ({rtype}): {e}") from e
    return RuleEngine(rules, cooldown_s=config.get("cooldown_s", 60.0), hfov_deg=config.get("hfov_deg", 80.0))


def load_rules(path) -> RuleEngine:
    """Load a patrol_rules.json. A missing file (or None) gives an engine with no rules."""
    if path is None or not Path(path).exists():
        return RuleEngine()
    return build_engine(json.loads(Path(path).read_text(encoding="utf-8")))