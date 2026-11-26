from abc import ABC, abstractmethod
import numpy as np

class VideoSource(ABC):
    def __init__(self, name: str, src: str, kind: str = "vod", metadata: dict | None = None):
        self.name = name
        self.src = src
        self.kind = kind
        self.metadata = metadata or {}

    @abstractmethod
    def open(self) -> None: ...
    @abstractmethod
    def read(self) -> tuple[np.ndarray | None, dict]: ...
    @abstractmethod
    def close(self) -> None: ...
    @property
    @abstractmethod
    def is_open(self) -> bool: ...