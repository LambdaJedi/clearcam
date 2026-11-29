"""Drone source: a live video feed plus a telemetry provider.

Frames arrive exactly like any live stream (VideoCapture's FFmpeg pipe pushes them
in); every read() additionally attaches telemetry for the current stream time.
"""
from sources.live import LiveSource
from sources.telemetry import SimulatedPatrol, TelemetryProvider


class DroneSource(LiveSource):
    def __init__(self, name: str, src: str, metadata: dict | None = None,
                 telemetry: TelemetryProvider | None = None):
        super().__init__(name, src, metadata=metadata, kind="drone")
        self._telemetry = telemetry if telemetry is not None else SimulatedPatrol()

    def read(self):
        frame, base = super().read()
        meta = dict(base)
        meta.update(self._telemetry.sample(self.timestamp()))
        return frame, meta