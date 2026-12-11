"""Stream a video file as a virtual drone feed (loops forever) over UDP.

    python tools/virtual_drone.py sample.mp4
    python tools/virtual_drone.py sample.mp4 --drone 2     # drone 2 of the patrol plan (port 5001)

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
    ap.add_argument("--drone", type=int, default=None,
                    help="drone number from the patrol plan: uses port 5000+N-1 and the camera name drone_N")
    args = ap.parse_args()

    if args.drone is not None:
        if args.drone < 1:
            ap.error("--drone must be 1 or higher")
        args.port = 5000 + args.drone - 1
    cam = f"drone_{args.drone}" if args.drone is not None else "drone_sim"
    url = f"udp://{args.host}:{args.port}"
    print(f"Add this camera source in ClearCam:  drone:{url}   (camera name: {cam})")
    print(f"Or open: http://localhost:8080/add_camera?cam_name={cam}&src=drone:{url}")
    cmd = ["ffmpeg", "-re", "-stream_loop", "-1", "-i", args.video,
           "-c:v", "libx264", "-preset", "veryfast", "-g", "20", "-an",
           "-f", "mpegts", f"{url}?pkt_size=1316"]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
