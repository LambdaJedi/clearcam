"""Placeholder source for kinds not yet implemented (live, drone).

Fixes the M1 regression where make_source() raised in init_cam for rtsp://,
crashing camera startup. DeferredSource constructs cleanly and raises only
on open()/read(), so VideoCapture always has a populated self.source[cam].
"""
from sources.base import VideoSource


class DeferredSource(VideoSource):
    def __init__(self, name: str, src: str, kind: str = "unknown", metadata: dict | None = None):
        super().__init__(name, src, kind=kind, metadata=metadata)

    def open(self) -> None:
        raise NotImplementedError(
            f"Source kind {self.kind!r} not yet implemented ({self.src!r}). "
            "Live streams are Milestone 3; virtual drone is Milestone 4."
        )

    def read(self):
        raise NotImplementedError(
            f"DeferredSource.read called for {self.kind!r} ({self.src!r}); not implemented."
        )

    def close(self) -> None:
        pass

    @property
    def is_open(self) -> bool:
        return False

    def timestamp(self) -> float:
        return 0.0