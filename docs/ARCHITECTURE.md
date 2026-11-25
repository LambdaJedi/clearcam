# AeroSentinel Architecture

Status: Milestone 0 complete. Baseline verified on WSL2 + `DEV=CPU`.
Evidence: `docs/evidence/baseline-cpu.md`.

## 1. Foundation: ClearCam

AeroSentinel is built on top of [ClearCam](https://github.com/roryclear/clearcam)
(fork: `LambdaJedi/clearcam`). ClearCam already provides video ingestion, object
detection, tracking, event generation, notifications, and a web UI. We extend it;
we do not replace its detection pipeline.

| Capability       | Existing implementation                  | AeroSentinel relevance              |
| ---------------- | ---------------------------------------- | ----------------------------------- |
| Video ingestion  | `VideoCapture` (FFmpeg live / OpenCV VOD) | Recorded and live drone footage     |
| Object detection | YOLOv9 (from-scratch tinygrad impl)       | People, vehicles, objects on ground |
| Object tracking  | OC-SORT (`max_age=100`)                   | Follow objects across frames        |
| Event detection  | `RollingClassCounter`, detection rules    | Security incidents                  |
| Restricted areas | Polygon zone (image-space, `settings["coords"]`) | Geofencing (image-space)      |
| AI descriptions  | Qwen3-VL (local, tinygrad, GGUF)          | Incident summaries                  |
| Event images     | `data/cameras/<cam>/{objects,event_images}/` | Incident evidence                |
| Notifications    | `send_notif` (selfnotify + HTTPS)         | Operator alerts                     |
| Persistence      | SQLite + Python pickle (KV store)         | Existing app state                  |

## 2. Confirmed environment (this machine)

- WSL2 Ubuntu 24.04, Python 3.11.18
- FFmpeg 6.1.1, clang-18
- tinygrad `0.14.0` @ `ebe4623e93ec3814da5049c95d968de8bd3b28ea`
- numpy `2.0.0`, opencv-python-headless `4.10.0.84`, selfnotify `0.1.0`
- GPU: NVIDIA GTX 1060 6 GB (Pascal, compute capability 6.1)
- Baseline command: **`DEV=CPU python clearcam.py`**

### Why `DEV=CPU` is mandatory here

tinygrad's CUDA backend hangs inside `load_state_dict` at iteration 2/373 on this
Pascal card (both NVRTC and PTX paths). CUDA 13 has dropped Pascal support, and
tinygrad's NV backend targets Ampere/Ada/Blackwell. CPU inference is the only
reliable path on this hardware.

**Deferred optimization:** GPU acceleration on this machine requires either newer
hardware or a different runtime (e.g. ONNX Runtime CUDA, which still ships Pascal
kernels). Not on the critical path for baseline.

## 3. Verified pipeline (baseline evidence)
recorded .mp4
│
▼
VideoCapture.process_frame_vod cv2.VideoCapture, no FFmpeg subprocess for frames
│
▼
YOLOv9 (CPU, res=960) tinygrad, 373 tensors, ~9 s load
│
▼
OC-SORT (max_age=100) 7-tuple: x1,y1,x2,y2,score,class_id,track_id
│
├──► save_object → data/cameras/<cam>/objects/video/<ts><track><cls>.jpg
├──► HLS segments → data/cameras/<cam>/streams/video/init.mp4 + seg_*.m4s
├──► analysis_prog → "Tracking: NN%" (UI polls this)
└──► RollingClassCounter → alerts (event_images when threshold hit)
text


Observed in `docs/evidence/baseline-cpu.md`: 60 crops, 23 HLS segments, UI tracking
progress 12%→16%, ~1 GiB RAM, 0% GPU.

## 4. Known bugs (pin in baseline; do not fix yet)

1. **VOD dead `frame_loop` thread.** `start()`'s initial loop starts `frame_loop`
   for every camera including VOD. `_open_ffmpeg` returns `proc=None` for VOD, so
   `frame_loop` hits `None.stdout` → `AttributeError` caught by a bare `except`,
   printing `Waiting for frames from <cam>...` every ~1 s. Harmless (VOD is driven
   by `process_frame_vod`), but noisy. The hot-add path is correctly guarded —
   the asymmetry is the bug.
2. **Negative VOD timestamps.** `process_frame_vod`'s `ts = (pos/fps) - 5` yields
   negative values for the first ~5 s (e.g. `-2.7_1_0.jpg`).
3. **Bare `self.last_preds = []`.** In `process_frame`'s `alerts_on=False` branch,
   a list is assigned to the dict attribute instead of `self.last_preds[cam]`.
   Downstream uses `self.last_preds[cam]`, so it "works" but corrupts state.
4. **Dead `og_shape` parameter** in `YOLOv9.__call__` — accepted, unused.
5. **`_get_stream_resolution` silent fallback** to 1920×1080 on regex failure.

## 5. AeroSentinel extensions (planned)

### 5.1 Source adapter (seam)

Insert between `VideoCapture.init_cam`/`start()` and `process_frame*`:

Video sources: recorded · virtual drone · physical drone · CCTV
│
▼
Unified ingestion (frame + metadata sidecar)
│
▼
ClearCam detection pipeline (YOLOv9 → OC-SORT → events)
│
▼
AeroSentinel intelligence (patrols · geofence · incidents · reports)
text


Frames today are bare `np.ndarray` in `raw_frame` / `last_frames`. The adapter
must emit `(frame, metadata)` and ClearCam's `process_frame*` should accept the
frame as before, with metadata threaded alongside (additive; default-empty so
existing behavior and the baseline test still pass).

### 5.2 Intelligence records (separate schema)

ClearCam's KV store (`utils/db.py`: table `{name}_{VERSION}`, columns
`id`, key columns, pickled `val`) is runtime state, not a record store. Do **not**
force patrol/GPS/geofence/incident records into it. Use a separate SQLite schema
(or JSON/GeoJSON files), joined to ClearCam events on `cam_name` + `track_id` +
timestamp.

### 5.3 Per-source class filtering

Today `classes = {"0","1","2","7"}` (person, bicycle, car, truck) is module-level
in `clearcam.py`. The source adapter should carry per-source class filters so a
drone feed can, e.g., ignore birds while a ground cam ignores vehicles.

### 5.4 Qwen3-VL (deferred)

- Default `use_qwen=False`; constructing Qwen loads a 2B F16 GGUF (~4 GB) plus
  projector and prewarms synchronously at startup.
- Res `(544, 960)`; token cost ≈ 518 per image of a 2000-token context → ~3 images
  max. This is why incident-only, serialized use is the only viable mode.
- On this machine: 4.9 GB free VRAM, and `DEV=CPU` means Qwen would run on CPU.
  Treat Qwen as an incident-report batch step, invoked after detection, with a
  drone-specific prompt and multi-event aggregation (concatenate summaries → one
  text-only `generate()` call).

## 6. API note

`tinygrad.helpers.fetch` at commit `ebe4623e` returns `pathlib.Path`. Adapter code
must call `.read_text()` / `.read_bytes()`, never treat the result as `str`.

## 7. Milestones

0. **Understand and successfully run ClearCam** — complete (this doc + baseline test).
1. Process recorded drone footage (VOD path already proven; promote to first-class).
2. Unified video source interface.
3. Virtual drone + simulated flight telemetry (position, altitude, heading, speed,
   battery, patrol state — not just an animation).
4. Patrol routes, checkpoints, world-space geofencing.
5. Security event rules and incident management.
6. Operator dashboard.
7. AI incident summaries, search, reporting.
8. Complete simulated security operation.

## 8. Change tracking

- `aerosentinel-baseline` → `40c0fe5` — pristine upstream ClearCam.
- `aerosentinel-baseline-cpu` → normalized LF tree with pinned deps, baseline
  evidence, and `.gitignore`. **Diff against this tag to see AeroSentinel changes.**
- Working branch: `aerosentinel-dev`.
