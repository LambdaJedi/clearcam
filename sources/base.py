"""Abstract video source interface for AeroSentinel.

A VideoSource wraps a frame producer (recorded file, live stream, virtual drone)
and presents a uniform read() interface to the detection pipeline. Metadata is
a dict sidecar; empty for CCTV/VOD, populated for drones in M4.

Timestamp contract:
  - timestamp() : source-relative seconds. VOD: pos_frames/fps. Live: now - epoch.
  - wallclock() : unix wall-clock seconds for the frame.
  - fps         : nominal fps, or None for live sources.

read() contract:
  - VOD:  (frame, meta); frame is None at end-of-stream.
  - Live: (frame, meta); frame is None when no frame has arrived yet (non-blocking).
"""
from abc import ABC, abstractmethod
import time

import numpy as np


class VideoSource(ABC):
    def __init__(self, name: str, src: str, kind: str = "vod", metadata: dict | None = None):
        self.name = name
        self.src = src
        self.kind = kind
        self.metadata = metadata or {}

    @abstractmethod
    def open(self) -> None:
        """Open the underlying capture. Raises on failure."""

    @abstractmethod
    def read(self) -> tuple[np.ndarray | None, dict]:
        """Return (frame, metadata). See module docstring for None semantics."""

    @abstractmethod
    def close(self) -> None:
        """Release resources. Idempotent."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """True if the source can currently yield frames."""

    @abstractmethod
    def timestamp(self) -> float:
        """Source-relative seconds for the most recent frame."""

    def wallclock(self) -> float:
        """Unix wall-clock seconds for the most recent frame. Default: now."""
        return time.time()

    @property
    def fps(self) -> float | None:
        """Nominal fps, or None for sources without a fixed frame rate."""
        return None

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r} kind={self.kind!r}>"