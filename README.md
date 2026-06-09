# Weapon Detection Monitor

Real-time weapon detection system for live RTSP/RTMP/HTTP camera streams and video files. Built for production deployment with multi-GPU inference, Azure Blob alerting, and hot-reloadable camera configuration.

---

## Features

- **Multi-source input** — RTSP, RTMP, HTTP streams via CSV; local video files and folders; single-file playback with live window
- **FFmpeg subprocess frame grabbing** — fresh TCP connection per grab, clean timeout via `proc.kill()`, low-latency flags (`nobuffer`, `low_delay`). No stale sockets from `cv2.VideoCapture`
- **SAM3 semantic inference** — text-prompted segmentation using `SAM3SemanticPredictor` with prompts: `GUN`, `RIFLE`, `PISTOL`, `KNIFE`
- **Multi-worker GPU pool** — configurable number of inference workers, each owning its own model replica
- **3-frame burst sampling** — fires an alert only when ≥N frames in a burst contain a detection, reducing false positives
- **NMS + area filtering** — removes detections outside configurable area bounds; IoM-based deduplication suppresses nested boxes
- **Azure Blob Storage upload** — annotated alert PNGs uploaded with SAS token
- **Webhook alerting** — structured JSON POST per alert with camera ID, timestamp, image URL, weapon count
- **CSV hot-reload** — edit the camera list while the system is running; file watcher picks up changes at the next cycle boundary
- **Per-camera cooldown** — configurable alert cooldown prevents alert storms from a single camera
- **CycleStats telemetry** — per-cycle logging of grab latency, inference latency, alert counts, and wall time
- **Production logging** — separate `pipeline.log`, `alerts.log`, `debug.log`, and `cycle.log`

---

## Architecture

```
Input (CSV / folder / single file)
        │
        ▼
FFmpeg subprocess  ──────────►  cv2.VideoCapture
(live streams)                  (local files only)
        │
        ▼
  Burst sampler (3 frames / camera / cycle)
        │
        ▼
  Inference queue (async, 1000-frame buffer)
        │
        ▼
  SAM3 worker pool  ←── text prompts: GUN, RIFLE, PISTOL, KNIFE
        │
        ▼
  NMS + area filter + IoM dedup
        │
        ▼
  Burst vote  ──── annotate frame (RoundBox + HUD badge)
        │
        ├──► Azure Blob (annotated PNG)
        ├──► Webhook POST (JSON payload)
        └──► alert.log / cycle.log
```

---

## Requirements

```
python >= 3.10
torch
opencv-python
ultralytics      # with SAM3SemanticPredictor
supervision
pandas
requests
azure-storage-blob
watchdog         # optional — CSV hot-reload
uvloop           # optional — faster event loop
```

Install:

```bash
pip install torch opencv-python ultralytics supervision pandas requests azure-storage-blob watchdog uvloop
```

---

## Configuration

All config is at the top of `weapon.py` — no CLI flags, just edit and run.

| Variable | Default | Description |
|---|---|---|
| `INPUT_PATH` | `stream1.csv` | CSV of RTSP/RTMP/HTTP URLs, or path to video file/folder |
| `MODEL_PATH` | `sam3.pt` | SAM3 model weights |
| `DEVICE` | auto | `cuda` if available, else `cpu` |
| `CONF` | `0.50` | Detection confidence threshold |
| `INFERENCE_WORKERS` | `2` | GPU worker threads |
| `FRAMES_PER_BURST` | `3` | Frames grabbed per camera per cycle |
| `BREACH_FRAMES_REQUIRED` | `1` | Min burst frames with detection to fire alert |
| `POLL_INTERVAL_SEC` | `30` | Cycle interval per camera |
| `ALERT_COOLDOWN_SEC` | `10` | Per-camera alert suppression window |
| `MAX_DETECTION_AREA_RATIO` | `0.20` | Ignore detections larger than 20% of frame |
| `MIN_DETECTION_AREA_RATIO` | `0.0001` | Ignore detections smaller than 0.01% of frame |
| `TEXT_PROMPTS` | `[GUN, RIFLE, PISTOL, KNIFE]` | SAM3 semantic text prompts |
| `ALERT_WEBHOOK_URL` | — | POST endpoint for alert payloads |
| `AZURE_CONN_STR` | — | Azure Blob SAS connection string |
| `SAVE_ALERT_IMAGES` | `False` | Also save alert PNGs locally |
| `SAVE_INFERENCE_FRAMES` | `False` | Save every burst frame to `inference/<cam_id>/` |
| `SHOW_WINDOW` | `True` | Display live window (file/folder mode) |

---

## Input Modes

### CSV / live streams (default)

Create a CSV with one stream URL per line:

```
rtsp://192.168.1.10:554/stream1
rtsp://192.168.1.11:554/cam2
http://192.168.1.20:8080/video
```

Set `INPUT_PATH = "stream1.csv"` and run. The system polls all cameras on a synchronized cycle.

**Hot-reload** — modify the CSV while running. The file watcher detects the change and adds/removes cameras at the next cycle boundary with no restart required.

### Folder of videos

Set `INPUT_PATH` to a directory path. The system walks the folder, processes each video sequentially, and samples one frame every `VIDEO_SAMPLE_INTERVAL_SEC` seconds of video time.

### Single video file

Set `INPUT_PATH` to a `.mp4` / `.avi` / `.mkv` / `.flv` / `.mov` file. Plays back with a live annotated window and saves output to `weapon_output.mp4`.

---

## Running

```bash
python weapon.py
```

The mode is inferred from `INPUT_PATH`:
- File ending in a video extension → single-file mode
- Directory → folder mode
- CSV / URL → live stream mode

---

## Output

### Annotated frames

Each detected frame is annotated with:
- Red rounded bounding boxes around detections (via `supervision.RoundBoxAnnotator`)
- Top-right HUD badge: `CLEAR` (green) or `WEAPON DETECTED` (red)

### Alert webhook payload

```json
{
  "cameradid": "cam_001",
  "sendtime": "2025-06-01 14:32:07.123",
  "imgurl": "https://<blob>.blob.core.windows.net/...",
  "an_id": 105,
  "weapon_count": 1,
  "alert_type": "weapon",
  "ImgCount": 3
}
```

### Log files

| File | Contents |
|---|---|
| `pipeline.log` | Full INFO-level pipeline events |
| `alerts.log` | Alert-only entries (filtered) |
| `debug.log` | DEBUG-level detail |
| `cycle.log` | Per-cycle telemetry (latency, alert counts, wall time) |
| `alert.log` | One line per alert with cam ID, timestamp, image URL |

---

## Why FFmpeg subprocess over cv2.VideoCapture for streams

`cv2.VideoCapture` can hang on unresponsive RTSP streams and returns stale frames from buffered keyframes. The FFmpeg subprocess approach:

1. Opens a fresh TCP connection on every grab — no accumulated socket state
2. Uses `proc.kill()` for hard timeout — `cv2` has no equivalent
3. Sets `nobuffer`, `low_delay`, minimal `analyzeduration`/`probesize` for fast connection setup
4. Decodes exactly 1 frame to MJPEG via stdout — no internal queue drift

`cv2.VideoCapture` is kept only for local video files where frame-accurate seeking by position is required.

---

## Tech Stack

- [Ultralytics SAM3](https://github.com/ultralytics/ultralytics) — semantic segmentation model
- [Supervision](https://github.com/roboflow/supervision) — annotation utilities
- [OpenCV](https://opencv.org/) — frame decode, annotation, video I/O
- [PyTorch](https://pytorch.org/) — inference backend
- [Azure Blob Storage](https://azure.microsoft.com/en-us/products/storage/blobs) — alert image storage
- [asyncio](https://docs.python.org/3/library/asyncio.html) + [ThreadPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html) — concurrent camera polling
- [watchdog](https://github.com/gorakhargosh/watchdog) — CSV file watcher

---

## Project Structure

```
weapon.py           Main system (all modes)
stream1.csv         Camera URL list (create this)
sam3.pt             Model weights (download separately)
pipeline.log        Runtime log
alerts.log          Alert-only log
cycle.log           Per-cycle telemetry
alert.log           Alert history
inference/          Per-camera burst frames (if enabled)
alert/weapon/       Local alert PNGs (if enabled)
weapon_output.mp4   Annotated output (single-file mode)
```
