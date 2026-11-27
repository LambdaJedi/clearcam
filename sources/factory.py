"""Source factory: maps a src string to the right VideoSource subclass."""
from sources.base import VideoSource
from sources.deferred import DeferredSource
from sources.vod import VODSource

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')


def make_source(name: str, src: str, metadata: dict | None = None) -> VideoSource:
    """Construct a VideoSource for the given src.

    - Recorded files (VIDEO_EXTENSIONS) -> VODSource
    - rtsp:// / http:// -> DeferredSource (live, M3)
    - anything else -> DeferredSource with kind="unknown"
    """
    if not isinstance(src, str):
        raise TypeError(f"src must be a string, got {type(src).__name__}")
    if src.endswith(VIDEO_EXTENSIONS):
        return VODSource(name, src, metadata)
    if src.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return DeferredSource(name, src, kind="live", metadata=metadata)
    return DeferredSource(name, src, kind="unknown", metadata=metadata)