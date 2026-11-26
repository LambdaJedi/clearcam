from sources.base import VideoSource
from sources.vod import VODSource

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

def make_source(name: str, src: str, metadata: dict | None = None) -> VideoSource:
    if src.endswith(VIDEO_EXTENSIONS):
        return VODSource(name, src, metadata)
    raise NotImplementedError(f"Live source not yet implemented: {src}")