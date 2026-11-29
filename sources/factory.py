"""Source factory: maps a src string to the right VideoSource subclass."""
from sources.base import VideoSource
from sources.live import LiveSource
from sources.vod import VODSource

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')


def make_source(name: str, src: str, metadata: dict | None = None) -> VideoSource:
    """Construct a VideoSource for the given src.

    Mirrors VideoCapture's own rule: a recorded-file extension is VOD, anything
    else is treated as a live stream (rtsp://, http://, udp://, a device, ...).
    """
    if not isinstance(src, str):
        raise TypeError(f"src must be a string, got {type(src).__name__}")
    if src.endswith(VIDEO_EXTENSIONS):
        return VODSource(name, src, metadata)
    return LiveSource(name, src, metadata)