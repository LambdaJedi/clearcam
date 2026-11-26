import cv2
import numpy as np
from sources.base import VideoSource

class VODSource(VideoSource):
    def __init__(self, name: str, src: str, metadata: dict | None = None):
        super().__init__(name, src, kind="vod", metadata=metadata)
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.src)
        if not self._cap.isOpened():
            raise RuntimeError(f"VODSource could not open {self.src}")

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