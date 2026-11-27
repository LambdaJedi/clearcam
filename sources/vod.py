"""VOD (recorded video file) source backed by OpenCV."""
import cv2
import numpy as np

from sources.base import VideoSource


class VODSource(VideoSource):
    def __init__(self, name: str, src: str, metadata: dict | None = None):
        super().__init__(name, src, kind="vod", metadata=metadata)
        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 30.0
        self._frame_count: float = 0.0

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.src)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"VODSource could not open {self.src!r}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._frame_count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0

    def read(self) -> tuple[np.ndarray | None, dict]:
        if self._cap is None:
            return None, self.metadata
        self._cap.grab()  # preserve ClearCam's skip-frame behavior
        ret, frame = self._cap.read()
        if not ret:
            return None, self.metadata
        return frame, self.metadata

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def timestamp(self) -> float:
        """Source-relative seconds from frame position."""
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_POS_FRAMES) / self._fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> float:
        return self._frame_count