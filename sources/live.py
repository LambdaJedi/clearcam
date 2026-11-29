"""Live source: a thread-safe latest-frame slot.

M3a-lite: VideoCapture still owns the FFmpeg subprocess and its frame_loop
thread; that thread calls push() for every decoded frame, and the detection
pipeline pulls through the same read() interface as every other source.
A later milestone can move FFmpeg ownership inside this class without
changing any caller.
"""
import threading
import time

import numpy as np

from sources.base import VideoSource


class LiveSource(VideoSource):
    def __init__(self, name: str, src: str, metadata: dict | None = None, kind: str = "live"):
        super().__init__(name, src, kind=kind, metadata=metadata)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._open = False
        self._epoch: float | None = None

    def open(self) -> None:
        self._open = True

    def push(self, frame: np.ndarray) -> None:
        """Called by the producer thread with the newest decoded frame."""
        with self._lock:
            self._frame = frame

    def read(self) -> tuple[np.ndarray | None, dict]:
        """Non-blocking. Returns a copy of the latest frame, or None if none yet."""
        if not self._open:
            return None, self.metadata
        with self._lock:
            frame = self._frame
        return (None if frame is None else frame.copy()), self.metadata

    def close(self) -> None:
        self._open = False
        with self._lock:
            self._frame = None

    @property
    def is_open(self) -> bool:
        return self._open

    def set_epoch(self, t: float | None) -> None:
        """Stream start (unix seconds); timestamp() is measured from here."""
        self._epoch = t

    def timestamp(self) -> float:
        return 0.0 if self._epoch is None else time.time() - self._epoch