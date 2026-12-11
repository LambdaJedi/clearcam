"""Source factory: maps a src string to the right VideoSource subclass."""
from sources.base import VideoSource
from sources.drone import DroneSource
from sources.live import LiveSource
from sources.plan import provider_for_camera
from sources.vod import VODSource

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
DRONE_PREFIX = "drone:"  # e.g. "drone:udp://127.0.0.1:5000" or "drone:rtsp://..."


def stream_url(src: str) -> str:
    """The URL FFmpeg should open (strips the drone: marker if present)."""
    return src[len(DRONE_PREFIX):] if src.startswith(DRONE_PREFIX) else src


def is_vod_src(src: str) -> bool:
    """True for recorded files. A drone: source is always live, whatever its URL ends with."""
    return not src.startswith(DRONE_PREFIX) and src.endswith(VIDEO_EXTENSIONS)


def make_source(name: str, src: str, metadata: dict | None = None, plan_path=None) -> VideoSource:
    """Construct a VideoSource for the given src.

    - "drone:<url>"           -> DroneSource (live video + telemetry; a camera named drone_<n> flies
                                 drone n of the plan at plan_path, others use the default patrol)
    - a recorded-file extension -> VODSource
    - anything else            -> LiveSource (rtsp://, http://, udp://, a device, ...)
    """
    if not isinstance(src, str):
        raise TypeError(f"src must be a string, got {type(src).__name__}")
    if src.startswith(DRONE_PREFIX):
        return DroneSource(name, src, metadata=metadata, telemetry=provider_for_camera(name, plan_path))
    if is_vod_src(src):
        return VODSource(name, src, metadata)
    return LiveSource(name, src, metadata)
