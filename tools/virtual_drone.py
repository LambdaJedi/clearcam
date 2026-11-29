"""Stream a video file as a virtual drone feed (loops forever) over UDP.

    python tools/virtual_drone.py sample.mp4

Then add a camera in ClearCam with the source it prints (drone:udp://...).
Telemetry is simulated inside ClearCam (sources/telemetry.py); this script only
supplies the picture. Run it in WSL, in a second terminal.
"""
import argparse
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video file to loop as the drone camera")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    url = f"udp://{args.host}:{args.port}"
    print(f"Add this camera source in ClearCam:  drone:{url}")
    print(f"Or open: http://localhost:8080/add_camera?cam_name=drone_sim&src=drone:{url}")
    cmd = ["ffmpeg", "-re", "-stream_loop", "-1", "-i", args.video,
           "-c:v", "libx264", "-preset", "veryfast", "-g", "20", "-an",
           "-f", "mpegts", f"{url}?pkt_size=1316"]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())