# Baseline run — 2026-11-25T13:03:42Z

## Command
`DEV=CPU python clearcam.py`

## Environment
- WSL2 Ubuntu 24.04, Python 3.11.18
- tinygrad 0.14.0 @ ebe4623e93ec3814da5049c95d968de8bd3b28ea
- FFmpeg 6.1.1, clang-18, numpy 2.0.0, opencv-python-headless 4.10.0.84
- GPU: GTX 1060 (Pascal). CUDA backend hangs in load_state_dict at 2/373; DEV=CPU used.

## Observed
- objects/video/: 60 jpg crops
- streams/video/: 23 HLS segments
- UI: tracking progress advanced 12% -> 16%
- RAM: 1.0 GiB used / 5.0 GiB free (7.7 GiB total)
- GPU util: 0% (CPU mode)

## Known bugs observed (do not fix in baseline)
- VOD dead frame_loop thread: 'Waiting for frames from drone_test...' spam (proc is None)
- Negative VOD timestamps from the -5 offset (e.g. -2.7_1_0.jpg)
