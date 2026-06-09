#!/usr/bin/env python3
"""
Weapon Detection Monitor — Unified Edition (v2, FFmpeg subprocess grabber)
==========================================================================
Architecture mirrors EVM Polling Booth Monitor v5.

Key changes in v2:
  - Frame grabbing now uses raw FFmpeg subprocess (subprocess.Popen)
    instead of cv2.VideoCapture for RTSP/RTMP/HTTP streams.
    This gives: fresh TCP connections per grab, clean timeout via proc.kill(),
    and FFmpeg's low-latency flags (nobuffer, low_delay).
  - cv2.VideoCapture retained ONLY for local video files (single-file &
    folder mode) where seeking by frame number is needed.

Key features:
  - Multi-worker GPU inference pool (SAM3 semantic model)
  - 3-frame burst sampling per camera per poll cycle
  - Per-camera alert cooldown
  - Azure Blob Storage upload
  - Webhook alerting
  - CSV-based RTSP/RTMP/HTTP camera source loading
  - NMS + area filtering on detections
  - CycleStats telemetry
  - Production-grade logging (pipeline.log, alerts.log, debug.log)
"""

# ── env tweaks before any heavy imports ───────────────────────────────────────
import os
os.environ["OPENCV_FFMPEG_LOGLEVEL"]  = "-8"
os.environ["OPENCV_LOG_LEVEL"]        = "OFF"
os.environ["OPENCV_FFMPEG_READ_TIMEOUT"] = "500000"
os.environ["OMP_NUM_THREADS"]         = "1"
os.environ["OPENBLAS_NUM_THREADS"]    = "1"
os.environ["MKL_NUM_THREADS"]         = "1"
os.environ["VECLIB_MAXIMUM_THREADS"]  = "1"
os.environ["NUMEXPR_NUM_THREADS"]     = "1"
os.environ["TOKENIZERS_PARALLELISM"]  = "false"

import resource
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (1048576, 1048576))

import asyncio
import cv2
import numpy as np
import torch
import math
import time
import sys
import signal
import subprocess
import threading
import queue
from datetime import datetime, timedelta, timezone
import logging
import traceback
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Tuple
import supervision as sv

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from azure.storage.blob import BlobServiceClient, ContentSettings
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False

try:
    from ultralytics.models.sam import SAM3SemanticPredictor
    SAM3_AVAILABLE = True
except ImportError:
    SAM3_AVAILABLE = False


# ============================================================
# LOGGING
# ============================================================

class _AlertFilter(logging.Filter):
    def filter(self, record):
        return "[ALERT]" in record.getMessage()

def setup_production_logging():
    LOG_LEVEL = logging.INFO
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    root.setLevel(LOG_LEVEL)
    root.handlers.clear()

    for lib in ("watchdog", "urllib3", "azure", "matplotlib", "ultralytics"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    fh = logging.FileHandler("pipeline.log", encoding="utf-8")
    fh.setLevel(logging.INFO); fh.setFormatter(fmt)
    root.addHandler(fh)

    ah = logging.FileHandler("alerts.log", encoding="utf-8")
    ah.setLevel(logging.INFO); ah.setFormatter(fmt)
    ah.addFilter(_AlertFilter())
    root.addHandler(ah)

    dh = logging.FileHandler("debug.log", encoding="utf-8")
    dh.setLevel(logging.DEBUG); dh.setFormatter(fmt)
    root.addHandler(dh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    ch.addFilter(lambda r: any(x in r.getMessage() for x in ["[WATCH]", "[MAIN]", "[ALERT]", "[ENGINE]"]))
    root.addHandler(ch)

setup_production_logging()
log = logging.getLogger(__name__)

# Module-level shutdown signal — set by SIGINT/SIGTERM handler, polled by
# tight loops (folder-mode video scan) so Ctrl+C stops promptly.
STOP_EVENT = threading.Event()


# ============================================================
# CONFIGURATION
# ============================================================

# ── Input ────────────────────────────────────────────────────────────────────
INPUT_PATH               = "stream1.csv"          # CSV with RTSP/RTMP/HTTP URLs, one per line
VIDEO_EXTENSIONS         = ('.flv', '.mp4', '.avi', '.mkv', '.mov')
FOLDER_POLL_INTERVAL_SEC = 30

# ── Timing ───────────────────────────────────────────────────────────────────
POLL_INTERVAL_SEC        = 30       # How often to grab frames per camera (seconds)
FFMPEG_TIMEOUT_SEC       = 20
FFMPEG_POOL_WORKERS      = 500
UPLOAD_POOL_WORKERS      = 128
CAM_BACKOFF_MAX_CYCLES   = 10
CSV_RELOAD_INTERVAL_SEC  = 600

# ── Inference pool ───────────────────────────────────────────────────────────
INFERENCE_WORKERS        = 2        # GPU worker threads (each owns its own model replica)
INFERENCE_BATCH_SIZE     = 64       # Max frames per GPU batch
INFERENCE_QUEUE_SIZE     = 1000

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_PATH               = "sam3.pt"
DEVICE                   = "cuda" if torch.cuda.is_available() else "cpu"
INFERENCE_SIZE           = 644
CONF                     = 0.50

# ── Weapon prompts ────────────────────────────────────────────────────────────
TEXT_PROMPTS = [
    "GUN" , "RIFLE" , "PISTOL" , "Knife"
]

# ── Detection filters ─────────────────────────────────────────────────────────
MAX_DETECTION_AREA_RATIO = 0.20     # Ignore detections > 20% of frame area
MIN_DETECTION_AREA_RATIO = 0.0001   # Ignore detections < 0.01% of frame area
NMS_THRESHOLD            = 0.3

# ── Burst sampling ────────────────────────────────────────────────────────────
FRAMES_PER_BURST         = 1        # Frames captured per camera per cycle
BREACH_FRAMES_REQUIRED   = 1        # Min burst frames with weapon to fire alert

# ── Folder mode (sequential video scan) ───────────────────────────────────────
VIDEO_SAMPLE_INTERVAL_SEC = 30      # Step size in video-time between sampled frames

# ── Cooldowns ────────────────────────────────────────────────────────────────
COOLDOWN_SECONDS         = 20       # Per-camera grab cooldown
ALERT_COOLDOWN_SEC       = 10        # Per-camera alert cooldown (Disabled)

# ── Output ───────────────────────────────────────────────────────────────────
ALERT_FOLDER             = "alert"
SAVE_ALERT_IMAGES        = False    # Save annotated alert PNGs locally
INFERENCE_ROOT_DIR       = "inference"
SAVE_INFERENCE_FRAMES    = False    # Save every annotated burst frame to inference/<cam_id>/

# ── Runtime flags (no CLI; edit here) ────────────────────────────────────────
DEBUG_OVERLAY            = False    # Show debug overlay (cam ID watermark, etc.)
SHOW_WINDOW              = True     # Display live inference window (single-file & folder mode)

ALERT_WEBHOOK_URL        = "https://tn2023demo.vmukti.com/api/analytics"
ANALYTICS_ID_WEAPON      = 105      # Analytics ID for weapon alert (only alert type sent)


AZURE_CONN_STR = (
    "BlobEndpoint=https://nvrdatashinobi.blob.core.windows.net/;"
    "QueueEndpoint=https://nvrdatashinobi.queue.core.windows.net/;"
    "FileEndpoint=https://nvrdatashinobi.file.core.windows.net/;"
    "TableEndpoint=https://nvrdatashinobi.table.core.windows.net/;"
    "SharedAccessSignature=sv=2024-11-04&ss=bfqt&srt=sco&sp=rwdlacupiytfx"
    "&se=2026-05-30T20:16:33Z&st=2026-02-20T12:01:33Z&spr=https,http"
    "&sig=YenJbBQB3iuMwhJqtu724lm7ID%2B6L2GXpbv%2BpmhTwrk%3D"
)
AZURE_CONTAINER_NAME = "nvrdatashinobi"
AZURE_BLOB_PREFIX    = "live-record/frimages"
STATIC_IMAGE_URL     = (
    f"https://nvrdatashinobi.blob.core.windows.net/"
    f"{AZURE_CONTAINER_NAME}/{AZURE_BLOB_PREFIX}"
)

# ============================================================
# CYCLE STATS
# ============================================================

class CycleStats:
    def __init__(self):
        self._lock = threading.Lock()
        self._reset()

    def _reset(self):
        self.grabs_ok = 0;     self.grabs_fail = 0
        self.grab_sum_s = 0.0; self.grab_max_s = 0.0; self._last_grab_mon = 0.0
        self.infers_ok = 0
        self.infer_sum_s = 0.0; self.infer_max_s = 0.0; self._last_infer_mon = 0.0
        self.alerts_weapon = 0
        self.alerts_ok = 0;    self.alerts_fail = 0
        self.cycle_start_mon = time.monotonic()

    current_cycle: int = 1

    def record_grab(self, elapsed_s: float, success: bool):
        with self._lock:
            if success: self.grabs_ok += 1
            else:       self.grabs_fail += 1
            self.grab_sum_s += elapsed_s
            if elapsed_s > self.grab_max_s: self.grab_max_s = elapsed_s
            t = time.monotonic()
            if t > self._last_grab_mon: self._last_grab_mon = t

    def record_infer(self, elapsed_s: float):
        with self._lock:
            self.infers_ok += 1
            self.infer_sum_s += elapsed_s
            if elapsed_s > self.infer_max_s: self.infer_max_s = elapsed_s
            t = time.monotonic()
            if t > self._last_infer_mon: self._last_infer_mon = t

    def record_alert(self, kind: str = "weapon"):
        with self._lock:
            if kind == "weapon": self.alerts_weapon += 1

    def record_alert_status(self, success: bool):
        with self._lock:
            if success: self.alerts_ok += 1
            else:       self.alerts_fail += 1

    def snapshot_and_reset(self) -> dict:
        with self._lock:
            now = time.monotonic()
            snap = dict(
                grabs_ok=self.grabs_ok,
                grabs_fail=self.grabs_fail,
                grab_avg_ms=round(1000*self.grab_sum_s/self.grabs_ok, 1) if self.grabs_ok else 0.0,
                grab_max_ms=round(self.grab_max_s * 1000, 1),
                infers_ok=self.infers_ok,
                infer_avg_ms=round(1000*self.infer_sum_s/self.infers_ok, 1) if self.infers_ok else 0.0,
                infer_max_ms=round(self.infer_max_s * 1000, 1),
                cycle_wall_s=round(now - self.cycle_start_mon, 2),
                alerts_weapon=self.alerts_weapon,
                alerts_ok=self.alerts_ok,
                alerts_fail=self.alerts_fail,
            )
            self._reset()
            return snap


# ============================================================
# HELPERS
# ============================================================

def make_json_serializable(obj):
    if isinstance(obj, dict):   return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [make_json_serializable(v) for v in obj]
    if isinstance(obj, (np.integer, np.int64)):    return int(obj)
    if isinstance(obj, (np.floating, np.float64)): return float(obj)
    if isinstance(obj, np.ndarray):                return obj.tolist()
    return obj


def draw_styled_label(img, text, pos, font_scale=0.5,
                      color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(font_scale * 2))
    (w, h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x, y - h - baseline), (x + w + 5, y + baseline), bg_color, -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def load_camera_urls(csv_path: str) -> List[str]:
    if not PANDAS_AVAILABLE:
        log.error("pandas required: pip install pandas"); sys.exit(1)
    df = pd.read_csv(csv_path, header=None, encoding="utf-8-sig")
    urls = [u.strip() for u in df[0].dropna().unique().tolist()
            if str(u).strip().startswith(("rtmp", "rtsp", "http"))]
    if not urls:
        log.error("No valid camera URLs in CSV."); sys.exit(1)
    log.info(f"[MAIN] Loaded {len(urls)} camera URLs from {csv_path}")
    return urls


def get_all_video_files(root_dir: str) -> List[str]:
    files = []
    for root, _, filenames in os.walk(root_dir):
        for f in sorted(filenames):
            if f.lower().endswith(VIDEO_EXTENSIONS):
                files.append(os.path.join(root, f))
    return files


# ============================================================
# DETECTION HELPERS
# ============================================================

def run_nms_on_masks(results, frame_h: int, frame_w: int) -> List[Tuple]:
    """
    Extract bounding boxes from SAM3 mask results, apply area filters and NMS.
    Returns list of (x, y, w, h) tuples that survive all filters.
    """
    raw_bboxes = []
    raw_scores = []

    if results and results[0].masks is not None and results[0].boxes is not None:
        masks_data = results[0].masks.data.cpu().numpy()
        conf_data  = results[0].boxes.conf.cpu().numpy()

        for i, mask in enumerate(masks_data):
            m_uint8   = (mask > 0.5).astype(np.uint8)
            m_resized = cv2.resize(m_uint8, (frame_w, frame_h),
                                   interpolation=cv2.INTER_NEAREST)
            area = int(np.sum(m_resized))

            min_area = int(frame_w * frame_h * MIN_DETECTION_AREA_RATIO)
            max_area = int(frame_w * frame_h * MAX_DETECTION_AREA_RATIO)
            if area < min_area or area > max_area:
                continue

            x, y, w, h = cv2.boundingRect(m_resized)
            raw_bboxes.append([x, y, w, h])
            score = float(conf_data[i]) if i < len(conf_data) else CONF
            raw_scores.append(score)

    nms_bboxes: List[Tuple] = []
    if len(raw_bboxes) > 0:
        indices = cv2.dnn.NMSBoxes(raw_bboxes, raw_scores, CONF, NMS_THRESHOLD)
        if len(indices) > 0:
            for i in indices:
                idx = i[0] if isinstance(i, (list, np.ndarray, tuple)) else i
                nms_bboxes.append(tuple(raw_bboxes[idx]))

    # Remove boxes that are largely inside another box (IoM > 0.7)
    final_bboxes = []
    nms_bboxes = sorted(nms_bboxes, key=lambda b: b[2] * b[3], reverse=True)

    for i, (x1, y1, w1, h1) in enumerate(nms_bboxes):
        is_inside = False
        area1 = w1 * h1
        for j, (x2, y2, w2, h2) in enumerate(final_bboxes):
            ix1 = max(x1, x2)
            iy1 = max(y1, y2)
            ix2 = min(x1 + w1, x2 + w2)
            iy2 = min(y1 + h1, y2 + h2)

            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter_area = iw * ih

            if inter_area > 0:
                if inter_area / area1 > 0.7:
                    is_inside = True
                    break

        if not is_inside:
            final_bboxes.append((x1, y1, w1, h1))

    return final_bboxes


def annotate_frame(frame, detections: List[Tuple],
                   cam_id: str = "", debug: bool = False) -> np.ndarray:
    """
    Draw weapon bounding boxes and HUD on frame using supervision.
    detections: list of (x, y, w, h) tuples.
    """
    ann = frame.copy()
    h, w = ann.shape[:2]
    ui_scale = max(0.4, w / 1200.0)
    weapon_ct = len(detections)

    if weapon_ct > 0:
        xyxy = []
        for (bx, by, bw, bh) in detections:
            xyxy.append([bx, by, bx + bw, by + bh])
        sv_detections = sv.Detections(
            xyxy=np.array(xyxy),
            class_id=np.zeros(len(xyxy), dtype=int)
        )

        round_box_annotator = sv.RoundBoxAnnotator(
            color=sv.Color.from_hex("#FF0000"),
            thickness=max(2, int(2 * ui_scale))
        )

        ann = round_box_annotator.annotate(scene=ann, detections=sv_detections)

    # HUD — top-right corner
    font = cv2.FONT_HERSHEY_DUPLEX
    fs = max(0.3, ui_scale * 0.4)
    curr_y = 10
    hx2 = w - 10

    ts_str = datetime.now().strftime("%H:%M:%S")
    if weapon_ct == 0:
        badge = f"CLEAR"
        bg_col = (40, 150, 40)
        fg_col = (240, 255, 240)
    else:
        badge = f"WEAPON DETECTED"
        bg_col = (0, 0, 220)
        fg_col = (255, 255, 255)

    thickness = max(1, int(1.0 * ui_scale))
    (bw2, bh2), _ = cv2.getTextSize(badge, font, fs, thickness)
    HUD_W = bw2 + 20
    hx1 = hx2 - HUD_W
    ry2 = curr_y + bh2 + 10

    overlay = ann.copy()
    cv2.rectangle(overlay, (hx1, curr_y), (hx2, ry2), bg_col, -1)
    alpha = 0.85
    ann = cv2.addWeighted(overlay, alpha, ann, 1 - alpha, 0)

    cv2.rectangle(ann, (hx1, curr_y), (hx2, ry2), (255, 255, 255), thickness)

    cv2.putText(ann, badge,
                (hx1 + 10, curr_y + bh2 + 5),
                font, fs, fg_col, thickness, cv2.LINE_AA)

    if cam_id and debug:
        draw_styled_label(ann, f"CAM: {cam_id}", (20, 40),
                          font_scale=ui_scale * 0.8,
                          color=(200, 200, 200), bg_color=(20, 20, 20))

    return ann


# ============================================================
# FRAME GRABBER — FFmpeg subprocess (from reference code)
# ============================================================
# This replaces the old cv2.VideoCapture-based grab_frames_ffmpeg().
#
# Why subprocess instead of cv2.VideoCapture for streams:
#   1. Fresh TCP connection every grab — no stale/hung sockets
#   2. Clean timeout handling via proc.kill() — cv2.VideoCapture can
#      hang indefinitely on unresponsive RTSP streams
#   3. FFmpeg's low-latency flags (nobuffer, low_delay, minimal
#      analyzeduration/probesize) reduce connection setup time
#   4. Decodes to MJPEG in-process — avoids OpenCV's internal
#      buffering which can return stale frames from old keyframes
#
# cv2.VideoCapture is still used for LOCAL VIDEO FILES (single-file
# and folder mode) where frame-accurate seeking is needed.
# ============================================================

def grab_single_frame_ffmpeg(url: str,
                             timeout: int = FFMPEG_TIMEOUT_SEC) -> Optional[np.ndarray]:
    """
    Spawn an ffmpeg subprocess, grab exactly 1 frame from a live stream,
    decode to BGR numpy array.

    Returns None on any failure — never raises.

    The frame is returned at its native resolution (no resize here) so that
    the inference engine and annotation pipeline see the full-size image.
    """
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        # ── low-latency stream flags ─────────────────────────────────────────
        "-fflags",          "nobuffer+discardcorrupt",
        "-flags",           "low_delay",
        "-rw_timeout",      str(timeout * 1_000_000),   # microseconds
        "-analyzeduration", "50000",          # minimal probe — we only need 1 frame
        "-probesize",       "100000",         # smallest probe size for 1 frame
        "-threads",         "1",              # 1 thread per grab — saves CPU
        # ── input ────────────────────────────────────────────────────────────
        "-i",               url,
        # ── output: exactly 1 frame as MJPEG to stdout ───────────────────────
        "-frames:v",        "1",
        "-f",               "image2",
        "-vcodec",          "mjpeg",
        "pipe:1",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            out, err = proc.communicate(timeout=timeout + 2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None

        if proc.returncode != 0 or not out:
            msg = (err or b"").decode("utf-8", errors="ignore").strip()
            if msg:
                log.debug(f"ffmpeg [{url[-40:]}]: {msg[:150]}")
            return None

        # Decode MJPEG bytes → BGR numpy array
        arr   = np.frombuffer(out, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    except Exception as exc:
        log.debug(f"grab_single_frame_ffmpeg exception [{url[-40:]}]: {exc}")
        return None


def grab_burst_frames_ffmpeg(url: str,
                             n_frames: int = FRAMES_PER_BURST,
                             timeout: int = FFMPEG_TIMEOUT_SEC) -> List[np.ndarray]:
    """
    Grab `n_frames` from a live stream using the FFmpeg subprocess method.

    For burst sizes > 1, we spawn one ffmpeg per frame (each gets a fresh
    connection). This avoids buffering issues where multiple frames from a
    single connection might all be from the same keyframe.

    For burst size == 1 (the common case), this is just one subprocess call.

    Returns whatever frames were successfully captured (may be fewer than
    n_frames if some grabs fail).
    """
    frames = []
    for _ in range(n_frames):
        frame = grab_single_frame_ffmpeg(url, timeout=timeout)
        if frame is not None:
            frames.append(frame)
    return frames


def grab_frames_from_local_video(video_path: str,
                                 n_frames: int = FRAMES_PER_BURST) -> List[np.ndarray]:
    """
    Use cv2.VideoCapture to grab `n_frames` evenly spaced frames from a
    LOCAL video file. This is only used for single-file and folder modes
    where frame-accurate seeking by position is required.

    NOT used for live streams — those use grab_burst_frames_ffmpeg().
    """
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return frames

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total > 0 and n_frames > 1:
            step = max(1, total // n_frames)
            positions = [step * i for i in range(n_frames)]
        else:
            positions = list(range(n_frames))

        for pos in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)
            if len(frames) >= n_frames:
                break

        cap.release()
    except Exception as e:
        log.warning(f"[GRAB] Error reading local video {video_path}: {e}")
    return frames


# ============================================================
# INFERENCE ENGINE  (mirrors UnifiedInferenceEngine from EVM)
# ============================================================

class WeaponInferenceEngine:
    """
    Multi-worker SAM3 inference pool.
    Each worker owns its own SAM3SemanticPredictor replica.
    Frames are queued; workers pull and run inference, then
    set the asyncio Future with results.
    """

    def __init__(self, n_workers: int = INFERENCE_WORKERS,
                 queue_size: int = INFERENCE_QUEUE_SIZE):
        self.queue          = queue.Queue(maxsize=queue_size)
        self.shutdown_event = threading.Event()

        self.workers = []
        for i in range(n_workers):
            t = threading.Thread(target=self._worker, args=(i,),
                                 daemon=True, name=f"weapon-infer-W{i}")
            t.start()
            self.workers.append(t)
        log.info(f"[ENGINE] Started {n_workers} SAM3 workers (queue={queue_size})")

    def _load_predictor(self, widx: int):
        if not SAM3_AVAILABLE:
            raise ImportError("ultralytics SAM3SemanticPredictor not available")
        predictor = SAM3SemanticPredictor(overrides=dict(
            conf=CONF,
            task="segment",
            model=MODEL_PATH,
            device=DEVICE,
            imgsz=INFERENCE_SIZE,
            half=(DEVICE == "cuda"),
            verbose=False,
            save=False
        ))
        log.info(f"[ENGINE-W{widx}] SAM3 predictor ready on {DEVICE}")
        return predictor

    def _worker(self, widx: int):
        try:
            predictor = self._load_predictor(widx)
        except Exception as e:
            log.error(f"[ENGINE-W{widx}] Model load failed: {e}")
            return

        while not self.shutdown_event.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue

            frame, fut = item
            try:
                t0 = time.monotonic()
                with torch.inference_mode():
                    results = predictor(frame, text=TEXT_PROMPTS)
                elapsed = time.monotonic() - t0

                h, w = frame.shape[:2]
                bboxes = run_nms_on_masks(results, h, w)

                result_data = {
                    "bboxes":   bboxes,
                    "elapsed":  elapsed,
                    "weapon":   len(bboxes) > 0,
                }
                if not fut.done():
                    fut.get_loop().call_soon_threadsafe(fut.set_result, result_data)

            except Exception as e:
                log.error(f"[ENGINE-W{widx}] Inference error: {e}")
                if not fut.done():
                    fut.get_loop().call_soon_threadsafe(fut.set_exception, e)

    def submit(self, frame: np.ndarray):
        loop = asyncio.get_event_loop()
        fut  = loop.create_future()
        try:
            self.queue.put_nowait((frame, fut))
        except queue.Full:
            fut.set_exception(RuntimeError("Inference queue full — dropping frame"))
        return fut

    def stop(self):
        self.shutdown_event.set()
        for t in self.workers:
            if t.is_alive():
                t.join(timeout=2.0)
        log.info("[ENGINE] All workers stopped.")


# ============================================================
# ALERT / SAVE
# ============================================================

def save_inference_frame(cam_id: str, frame: np.ndarray, has_weapon: bool):
    if not SAVE_INFERENCE_FRAMES:
        return
    try:
        sub = os.path.join(INFERENCE_ROOT_DIR, str(cam_id))
        os.makedirs(sub, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        tag = "weapon" if has_weapon else "clear"
        cv2.imwrite(os.path.join(sub, f"{ts}_{tag}.jpg"), frame)
    except Exception as e:
        log.error(f"[{cam_id}] save_inference_frame error: {e}")


def save_alert_image(cam_id: str, frame: np.ndarray,
                     timestamp: datetime, alert_data: dict,
                     cycle_stats: Optional[CycleStats] = None):
    try:
        only_filename = (
            f"{cam_id}_weapon_alert_"
            f"{timestamp.strftime('%Y%m%d_%H%M%S')}.png"
        )
        img_url = f"{STATIC_IMAGE_URL}/{only_filename}"

        # ── Azure upload ─────────────────────────────────────────────────────
        if AZURE_AVAILABLE and AZURE_CONN_STR and "YOUR_SIG_HERE" not in AZURE_CONN_STR:
            try:
                bc   = BlobServiceClient.from_connection_string(AZURE_CONN_STR)
                blob = bc.get_blob_client(
                    container=AZURE_CONTAINER_NAME,
                    blob=f"{AZURE_BLOB_PREFIX}/{only_filename}"
                )
                _, buf = cv2.imencode(".png", frame)
                blob.upload_blob(
                    buf.tobytes(), overwrite=True,
                    content_settings=ContentSettings(content_type="image/png")
                )
                log.info(f"[{cam_id}] Azure upload OK: {img_url}")
            except Exception as e:
                log.error(f"[{cam_id}] Azure upload failed: {e}")

        # ── Local save ───────────────────────────────────────────────────────
        if SAVE_ALERT_IMAGES:
            local_dir = os.path.join(ALERT_FOLDER, "weapon")
            os.makedirs(local_dir, exist_ok=True)
            cv2.imwrite(os.path.join(local_dir, only_filename), frame)

        # ── Webhook ──────────────────────────────────────────────────────────
        payload = make_json_serializable({
            "cameradid":     str(cam_id),
            "sendtime":      (datetime.now(timezone.utc)
                              + timedelta(hours=5, minutes=30)
                              ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "imgurl":        img_url,
            "an_id":         ANALYTICS_ID_WEAPON,
            "weapon_count":  alert_data.get("weapon_count", 0),
            "alert_type":    "weapon",
            "ImgCount":      FRAMES_PER_BURST,
        })
        status_str = "SKIPPED"
        if ALERT_WEBHOOK_URL and "your-server" not in ALERT_WEBHOOK_URL:
            try:
                r = requests.post(ALERT_WEBHOOK_URL, json=payload, timeout=10)
                #log.info(f"[{cam_id}] [ALERT] Webhook sent → {r.status_code}")
                if cycle_stats: cycle_stats.record_alert_status(success=True)
                status_str = "OK"
            except Exception as e:
                log.error(f"[{cam_id}] [ALERT] Webhook failed: {e}")
                if cycle_stats: cycle_stats.record_alert_status(success=False)
                status_str = "FAILED"

        # ── alert.log ────────────────────────────────────────────────────────
        ts_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open("alert.log", "a", encoding="utf-8") as f:
                f.write(
                    f"[{ts_str}] Cam: {cam_id} | Alert: weapon "
                    f"| Weapons: {alert_data.get('weapon_count', 0)} "
                    f"| Status: {status_str} | URL: {img_url}\n"
                )
        except Exception:
            pass

    except Exception as e:
        log.error(f"[{cam_id}] save_alert_image error: {e}")


# ============================================================
# CAMERA STATE
# ============================================================

class CameraState:
    """Tracks per-camera cooldown and cycle counters."""

    def __init__(self, cam_id: str):
        self.cam_id               = cam_id
        self.last_alert_time      = 0.0   # monotonic
        self.in_cooldown          = False
        self.consecutive_failures = 0
        self.total_alerts         = 0


# ============================================================
# CORE: PROCESS BURST OF FRAMES
# ============================================================

async def process_burst(
    frames: List[np.ndarray],
    cam_id: str,
    engine: WeaponInferenceEngine,
    cam_state: CameraState,
    cycle_stats: CycleStats,
    debug: bool = False,
) -> Optional[dict]:
    """
    Submit all burst frames to the inference engine concurrently.
    Apply burst decision logic (mirrors EVM process_frames_multi).
    Return alert dict if threshold met, else None.
    """
    if not frames:
        return None

    # 1. Submit all frames concurrently
    futs = [engine.submit(f) for f in frames]

    frame_results = []
    for frame, fut in zip(frames, futs):
        t0 = time.monotonic()
        try:
            res = await fut
            cycle_stats.record_infer(time.monotonic() - t0)
        except Exception as e:
            log.warning(f"[{cam_id}] Inference future failed: {e}")
            continue

        annotated = annotate_frame(frame, res["bboxes"], cam_id=cam_id, debug=debug)
        save_inference_frame(cam_id, annotated, res["weapon"])
        frame_results.append({
            "frame":        frame,
            "annotated":    annotated,
            "bboxes":       res["bboxes"],
            "weapon":       res["weapon"],
            "weapon_count": len(res["bboxes"]),
            "elapsed":      res["elapsed"],
        })

    if not frame_results:
        return None

    # 2. Burst decision — mirrors EVM logic
    weapon_frames = [f for f in frame_results if f["weapon"]]
    burst_weapon  = len(weapon_frames) >= BREACH_FRAMES_REQUIRED

    if not burst_weapon:
        return None

    # 3. Pick worst-case trigger frame (most weapons detected)
    trigger = max(weapon_frames, key=lambda f: f["weapon_count"])

    return {
        "trigger_frame":    trigger["annotated"],
        "raw_frame":        trigger["frame"],
        "weapon_count":     trigger["weapon_count"],
        "bboxes":           trigger["bboxes"],
        "burst_weapon_hits": len(weapon_frames),
        "burst_total":      len(frame_results),
    }


# ============================================================
# CAMERA POLL LOOP
# ============================================================

async def poll_camera(
    cam_url: str,
    cam_id: str,
    engine: WeaponInferenceEngine,
    cam_state: CameraState,
    cycle_stats: CycleStats,
    upload_pool: ThreadPoolExecutor,
    ffmpeg_pool: ThreadPoolExecutor,
    debug: bool = False,
):
    now = time.monotonic()

    # ── Cooldown gate ─────────────────────────────────────────────────────────
    if cam_state.in_cooldown:
        elapsed = now - cam_state.last_alert_time
        if elapsed < ALERT_COOLDOWN_SEC:
            log.debug(f"[{cam_id}] In cooldown ({elapsed:.0f}/{ALERT_COOLDOWN_SEC}s)")
            return
        cam_state.in_cooldown = False

    # ── Grab burst frames via FFmpeg subprocess in thread pool ─────────────────
    loop = asyncio.get_event_loop()
    t_grab = time.monotonic()
    frames = await loop.run_in_executor(
        ffmpeg_pool,
        grab_burst_frames_ffmpeg,
        cam_url,
        FRAMES_PER_BURST,
        FFMPEG_TIMEOUT_SEC,
    )
    grab_ok = len(frames) > 0
    cycle_stats.record_grab(time.monotonic() - t_grab, success=grab_ok)

    if not grab_ok:
        cam_state.consecutive_failures += 1
        log.warning(f"[{cam_id}] Frame grab failed "
                    f"(consecutive: {cam_state.consecutive_failures})")
        return

    cam_state.consecutive_failures = 0

    # ── Inference + decision ──────────────────────────────────────────────────
    alert = await process_burst(frames, cam_id, engine, cam_state,
                                cycle_stats, debug=debug)

    if alert is None:
        log.debug(f"[{cam_id}] No weapon detected (burst={len(frames)} frames)")
        return

    # ── Alert fired ───────────────────────────────────────────────────────────
    cam_state.last_alert_time = time.monotonic()
    cam_state.in_cooldown     = True
    cam_state.total_alerts   += 1
    cycle_stats.record_alert("weapon")

    ts = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    # log.info(
    #     f"[{cam_id}] [ALERT] WEAPON DETECTED — "
    #     f"count={alert['weapon_count']} | "
    #     f"burst={alert['burst_weapon_hits']}/{alert['burst_total']} frames | "
    #     f"total_alerts={cam_state.total_alerts}"
    # )

    alert_data = {
        "weapon_count": alert["weapon_count"],
        "cam_id":       cam_id,
    }

    # Fire-and-forget upload/webhook in thread pool
    loop.run_in_executor(
        upload_pool,
        save_alert_image,
        cam_id, alert["trigger_frame"], ts, alert_data, cycle_stats
    )


# ============================================================
# FOLDER MODE — sequential video scan (uses cv2.VideoCapture)
# ============================================================

async def scan_videos_sequentially(
    video_files: List[str],
    engine: WeaponInferenceEngine,
    cycle_stats: CycleStats,
    upload_pool: ThreadPoolExecutor,
):
    """
    Process each video one after another. Within a video, sample one frame every
    VIDEO_SAMPLE_INTERVAL_SEC of video-time, run inference, save the annotated
    inference frame, and fire an alert (subject to per-video cooldown) if a
    weapon is detected.

    NOTE: This mode uses cv2.VideoCapture (not FFmpeg subprocess) because it
    needs frame-accurate seeking within local video files.
    """
    win_name = "Weapon Detection — Folder Mode"
    if SHOW_WINDOW:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    cap = None
    user_quit = False
    try:
        for vid_idx, vid_path in enumerate(video_files, 1):
            if user_quit or STOP_EVENT.is_set():
                break
            cam_id = os.path.splitext(os.path.basename(vid_path))[0]
            cam_state = CameraState(cam_id=cam_id)

            cap = cv2.VideoCapture(vid_path)
            if not cap.isOpened():
                log.warning(f"[{cam_id}] Cannot open video — skipping")
                cap = None
                continue

            fps   = cap.get(cv2.CAP_PROP_FPS) or 24.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            dur_s = total / fps if fps > 0 else 0.0
            step  = max(1, int(VIDEO_SAMPLE_INTERVAL_SEC * fps))
            positions = list(range(0, max(total, 1), step))

            log.info(
                f"[WATCH] [{vid_idx}/{len(video_files)}] {cam_id} | "
                f"{dur_s:.1f}s @ {fps:.1f}fps | {len(positions)} samples "
                f"(every {VIDEO_SAMPLE_INTERVAL_SEC}s)"
            )

            for pos in positions:
                if STOP_EVENT.is_set():
                    log.info("[MAIN] Shutdown requested — stopping folder scan")
                    user_quit = True
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                t_grab = time.monotonic()
                ret, frame = cap.read()
                cycle_stats.record_grab(time.monotonic() - t_grab, success=bool(ret))
                if not ret or frame is None:
                    continue

                # Inference
                t0 = time.monotonic()
                try:
                    res = await engine.submit(frame)
                    cycle_stats.record_infer(time.monotonic() - t0)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.warning(f"[{cam_id}] Inference failed @ frame {pos}: {e}")
                    continue

                annotated = annotate_frame(frame, res["bboxes"],
                                           cam_id=cam_id, debug=DEBUG_OVERLAY)
                save_inference_frame(cam_id, annotated, res["weapon"])

                if SHOW_WINDOW:
                    cv2.imshow(win_name, annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        log.info("[MAIN] 'q' pressed — stopping folder scan")
                        user_quit = True
                        break

                if not res["weapon"]:
                    continue

                # Per-video cooldown (real-time)
                now = time.monotonic()
                if cam_state.in_cooldown and (now - cam_state.last_alert_time) < ALERT_COOLDOWN_SEC:
                    continue
                cam_state.last_alert_time = now
                cam_state.in_cooldown     = True
                cam_state.total_alerts   += 1
                cycle_stats.record_alert("weapon")

                vid_ts = pos / fps if fps > 0 else 0.0
                log.info(
                    f"[{cam_id}] [ALERT] WEAPON @ video_t={vid_ts:.1f}s "
                    f"(frame {pos}) | weapons={len(res['bboxes'])} | "
                    f"total_alerts={cam_state.total_alerts}"
                )

                ts = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
                alert_data = {"weapon_count": len(res["bboxes"]), "cam_id": cam_id}
                loop = asyncio.get_event_loop()
                loop.run_in_executor(
                    upload_pool, save_alert_image,
                    cam_id, annotated, ts, alert_data, cycle_stats
                )

            cap.release()
            cap = None
            log.info(f"[{cam_id}] ✓ done — alerts={cam_state.total_alerts}")
    except asyncio.CancelledError:
        log.info("[MAIN] Folder scan cancelled.")
    finally:
        if cap is not None:
            cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        snap = cycle_stats.snapshot_and_reset()
        log.info(
            f"[WATCH] Folder scan complete | grabs={snap['grabs_ok']}/"
            f"{snap['grabs_ok']+snap['grabs_fail']} OK | "
            f"infer_avg={snap['infer_avg_ms']}ms | "
            f"weapon_alerts={snap['alerts_weapon']} | "
            f"wall={snap['cycle_wall_s']}s"
        )


# ============================================================
# NEW: WATCHDOG & CSV HOT-RELOAD LOGIC
# ============================================================

async def watchdog_csv(cycle_stats: CycleStats, shutdown: asyncio.Event, active_urls_ref: list, interval=POLL_INTERVAL_SEC):
    """
    Summarizes cycle performance every POLL_INTERVAL_SEC and logs to cycle.log.
    """
    cycle_num = 1
    while not shutdown.is_set():
        try:
            # Wait for next cycle boundary
            await asyncio.wait_for(shutdown.wait(), timeout=interval)
            break
        except asyncio.TimeoutError:
            pass
        
        try:
            snap = cycle_stats.snapshot_and_reset()
            wall = snap["cycle_wall_s"]
            status = "OK" if wall <= POLL_INTERVAL_SEC else f"OVERRUN +{wall-POLL_INTERVAL_SEC:.1f}s"
            
            n_cams    = len(active_urls_ref)
            cams_ok   = snap['grabs_ok']
            cams_fail = n_cams - cams_ok
            
            log.info(f"[WATCH] ── cycle={cycle_num}  wall={wall:.1f}s  [{status}]")
            log.info(f"[WATCH]   Cameras : OK={cams_ok:<3}  FAIL={cams_fail:<3}  (Total={n_cams})")
            log.info(f"[WATCH]   Latency : Grab_avg={snap['grab_avg_ms']:.0f}ms  Infer_avg={snap['infer_avg_ms']:.0f}ms")
            log.info(f"[WATCH]   Alerts  : Weapon={snap['alerts_weapon']}")

            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                with open("cycle.log", "a", encoding="utf-8") as f:
                    f.write(
                        f"{ts_str} | Cycle {cycle_num:04d} | {status:<12} | "
                        f"Cams: {cams_ok}/{n_cams} | "
                        f"Grab_Avg: {snap['grab_avg_ms']:>5.0f}ms | "
                        f"Infer_Avg: {snap['infer_avg_ms']:>4.0f}ms | "
                        f"Weapon_Alerts: {snap['alerts_weapon']}\n"
                    )
            except Exception as e:
                log.error(f"Failed to write to cycle.log: {e}")

            cycle_num += 1
        except Exception as e:
            log.error(f"[WATCH] Error in watchdog cycle {cycle_num}: {e}")
            cycle_num += 1

class CSVChangeHandler(FileSystemEventHandler):
    def __init__(self, csv_path: str, reload_callback):
        self.csv_path = os.path.abspath(csv_path)
        self.reload_callback = reload_callback
        self.last_modified = 0
        self.debounce_seconds = 2
        
    def on_modified(self, event):
        if event.is_directory: return
        if os.path.abspath(event.src_path) == self.csv_path:
            now = time.time()
            if now - self.last_modified > self.debounce_seconds:
                self.last_modified = now
                log.info(f"[CSV-WATCH] 📝 CSV saved - reloading cameras now!")
                if self.reload_callback:
                    self.reload_callback()

async def camera_coroutine_csv(
    url: str, 
    cam_id: str, 
    state: CameraState, 
    engine: WeaponInferenceEngine, 
    ffmpeg_pool: ThreadPoolExecutor, 
    upload_pool: ThreadPoolExecutor, 
    shutdown: asyncio.Event, 
    debug: bool, 
    cycle_stats: CycleStats,
    stagger_offset: float = 0.0,
):
    """
    Infinite loop for a single camera, synchronized to POLL_INTERVAL_SEC.
    """
    scheduled_at = time.monotonic() + stagger_offset

    while not shutdown.is_set():
        now = time.monotonic()
        sleep_for = scheduled_at - now
        
        if sleep_for < 0:
            # Overrun: skip cycles to catch up
            skipped = int(-sleep_for / POLL_INTERVAL_SEC) + 1
            scheduled_at += skipped * POLL_INTERVAL_SEC
            sleep_for = scheduled_at - time.monotonic()

        if sleep_for > 0:
            try:
                await asyncio.wait_for(shutdown.wait(), timeout=sleep_for)
                break
            except asyncio.TimeoutError:
                pass

        if shutdown.is_set():
            break

        # Boundary reached
        scheduled_at += POLL_INTERVAL_SEC
        
        # Execute the poll
        await poll_camera(url, cam_id, engine, state, cycle_stats, upload_pool, ffmpeg_pool, debug)

async def async_csv_main(csv_path: str, debug: bool):
    log.info(f"[MAIN] [CSV] Starting with SYNCHRONIZED CYCLES — {csv_path}")
    log.info(f"[MAIN] Device: {DEVICE} | Conf: {CONF} | Burst: {FRAMES_PER_BURST} frames")
    
    if not WATCHDOG_AVAILABLE:
        log.warning("[MAIN] pip install watchdog for instant CSV updates")
    
    # 1. Thread pools for blocking I/O
    ffmpeg_pool = ThreadPoolExecutor(max_workers=FFMPEG_POOL_WORKERS, thread_name_prefix="ffmpeg")
    upload_pool = ThreadPoolExecutor(max_workers=UPLOAD_POOL_WORKERS, thread_name_prefix="upload")
    
    shutdown    = asyncio.Event()
    cycle_stats = CycleStats()
    loop        = asyncio.get_event_loop()

    # Handle OS signals
    def _sig(signum, _frame):
        log.info(f"[MAIN] Signal {signum} received — shutting down…")
        loop.call_soon_threadsafe(shutdown.set)

    signal.signal(signal.SIGINT,  _sig)
    signal.signal(signal.SIGTERM, _sig)

    # 2. Start Inference Engine
    engine = WeaponInferenceEngine(n_workers=INFERENCE_WORKERS, queue_size=INFERENCE_QUEUE_SIZE)
    
    running_tasks = {}  # url -> Task
    active_urls   = []  # for watchdog stats
    
    # 3. Start Watchdog (Stats summary)
    watchdog_task = asyncio.create_task(watchdog_csv(cycle_stats, shutdown, active_urls), name="watchdog")

    # 4. Hot-reload Setup
    reload_requested = asyncio.Event()
    cycle_boundary   = asyncio.Event()
    
    def trigger_reload():
        loop.call_soon_threadsafe(reload_requested.set)
    
    file_observer = None
    if WATCHDOG_AVAILABLE:
        try:
            csv_dir = os.path.dirname(os.path.abspath(csv_path)) or "."
            handler = CSVChangeHandler(csv_path, trigger_reload)
            file_observer = Observer()
            file_observer.schedule(handler, csv_dir, recursive=False)
            file_observer.start()
            log.info(f"[MAIN] 👁️  Watching CSV for changes: {os.path.basename(csv_path)}")
        except Exception as e:
            log.error(f"[MAIN] File watcher failed: {e}")

    last_reload = -float('inf')
    is_initial_run = True
    cycle_start_time = time.monotonic()
    
    pending_additions = [] # list of {'url': u, 'task': task}
    pending_removals  = set()
    
    def _cam_id_for(url):
        return url.rstrip("/").split("/")[-1].strip().rstrip(",")

    try:
        while not shutdown.is_set():
            now = time.monotonic()
            
            # Boundary Logic
            time_since_cycle_start = now - cycle_start_time
            at_cycle_boundary = time_since_cycle_start >= POLL_INTERVAL_SEC
            
            if at_cycle_boundary:
                cycle_start_time = now
                cycle_boundary.set()
                
                # Apply pending changes
                if pending_removals:
                    log.info(f"[MAIN] ❌ Stopping {len(pending_removals)} cameras at cycle boundary")
                    for u in list(pending_removals):
                        if u in running_tasks:
                            running_tasks[u].cancel()
                            del running_tasks[u]
                        # Also purge from pending additions if somehow overlapping
                        pending_additions = [p for p in pending_additions if p['url'] != u]
                    pending_removals.clear()

                if pending_additions:
                    log.info(f"[MAIN] 🚀 Starting {len(pending_additions)} cameras at cycle boundary")
                    for task_info in pending_additions:
                        running_tasks[task_info['url']] = task_info['task']
                    pending_additions.clear()
                
                active_urls[:] = list(running_tasks.keys())
                cycle_boundary.clear()

            # Check if reload needed
            should_reload = False
            if reload_requested.is_set():
                should_reload = True
                reload_requested.clear()
                log.info("[MAIN] 🔄 CSV changed - updating camera list at next cycle...")
            elif now - last_reload >= CSV_RELOAD_INTERVAL_SEC:
                should_reload = True
                log.info("[MAIN] 🔄 Periodic CSV check...")
            
            if should_reload:
                try:
                    new_urls = load_camera_urls(csv_path)
                    current_set = set(new_urls)
                    running_set = set(running_tasks.keys())
                    pending_set = {p['url'] for p in pending_additions}
                    all_managed = running_set | pending_set
                    
                    # 1. Identify Removals
                    to_remove = all_managed - current_set
                    if to_remove:
                        log.info(f"[MAIN] ⏳ Queueing {len(to_remove)} removals for next cycle boundary")
                        pending_removals.update(to_remove)

                    # 2. Identify Additions
                    to_add = current_set - all_managed
                    if to_add:
                        # If it was marked for removal, unmark it
                        pending_removals -= to_add
                        
                        next_cycle_wait = POLL_INTERVAL_SEC - time_since_cycle_start
                        log.info(f"[MAIN] ⏳ Queueing {len(to_add)} additions (will start in {next_cycle_wait:.1f}s)")
                        
                        to_add_list = list(to_add)
                        n_adding = max(len(to_add_list), 1)
                        stagger_step = POLL_INTERVAL_SEC / n_adding

                        for i, u in enumerate(to_add_list):
                            cid = _cam_id_for(u)
                            state = CameraState(cam_id=cid)
                            stagger = i * stagger_step

                            async def _start_cam_synced(url_in=u, cid_in=cid, st_in=state, skip_wait=is_initial_run, stag=stagger):
                                if not skip_wait:
                                    try: await cycle_boundary.wait()
                                    except: return
                                if not shutdown.is_set():
                                    await camera_coroutine_csv(
                                        url_in, cid_in, st_in, engine, ffmpeg_pool, upload_pool, shutdown, 
                                        debug, cycle_stats, stagger_offset=stag
                                    )

                            task = asyncio.create_task(_start_cam_synced(), name=f"cam-{cid}")
                            
                            if is_initial_run:
                                running_tasks[u] = task
                            else:
                                pending_additions.append({'url': u, 'task': task, 'cid': cid})

                    active_urls[:] = list(running_tasks.keys())
                    last_reload = now
                    is_initial_run = False
                    
                    total_managed = len(running_tasks) + len(pending_additions)
                    log.info(f"[MAIN] 📊 Status: {len(running_tasks)} active | {len(pending_additions)} pending | {total_managed} total")

                except Exception as e:
                    log.error(f"[MAIN] CSV reload error: {e}")

            # Sleep-wait until next second or signal
            try:
                wait_shutdown = asyncio.ensure_future(shutdown.wait())
                wait_reload   = asyncio.ensure_future(reload_requested.wait())
                done, pending = await asyncio.wait(
                    [wait_shutdown, wait_reload], 
                    timeout=1, 
                    return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending: p.cancel()
                if shutdown.is_set(): break
            except asyncio.TimeoutError:
                pass

    finally:
        log.info("[MAIN] Shutting down monitoring...")
        if file_observer:
            try:
                file_observer.stop()
                file_observer.join(timeout=2)
            except RuntimeError:
                pass
        
        watchdog_task.cancel()
        for t in running_tasks.values(): t.cancel()
        for p in pending_additions: p['task'].cancel()
        
        # Wait for all cleanup
        all_tasks = list(running_tasks.values()) + [p['task'] for p in pending_additions]
        await asyncio.gather(watchdog_task, *all_tasks, return_exceptions=True)
        
        engine.stop()
        ffmpeg_pool.shutdown(wait=False)
        upload_pool.shutdown(wait=False)
        log.info("[MAIN] All workers stopped.")

async def async_folder_main(folder_path: str, debug: bool):
    """
    Process videos in a folder sequentially (like watch_loop folder mode).
    """
    cam_urls = get_all_video_files(folder_path)
    if not cam_urls:
        log.error(f"[MAIN] No video files found in {folder_path}")
        return
    log.info(f"[MAIN] Folder mode: {len(cam_urls)} video files in {folder_path}")

    cycle_stats = CycleStats()
    upload_pool = ThreadPoolExecutor(max_workers=UPLOAD_POOL_WORKERS, thread_name_prefix="upload")
    engine      = WeaponInferenceEngine(n_workers=INFERENCE_WORKERS, queue_size=INFERENCE_QUEUE_SIZE)
    
    # Simple signal handler for folder mode
    loop = asyncio.get_event_loop()
    def _sig():
        STOP_EVENT.set()
        for task in asyncio.all_tasks(loop): task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try: loop.add_signal_handler(sig, _sig)
        except: pass

    try:
        await scan_videos_sequentially(cam_urls, engine, cycle_stats, upload_pool)
    except asyncio.CancelledError:
        pass
    finally:
        engine.stop()
        upload_pool.shutdown(wait=True)
        log.info("[MAIN] Folder scan complete.")

def run_csv_mode(csv_path: str, debug: bool):
    """Entry point for CSV mode."""
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        log.info("[MAIN] [CSV] uvloop enabled")
    except ImportError:
        pass
    asyncio.run(async_csv_main(csv_path, debug))

def run_folder_mode(folder_path: str, debug: bool):
    """Entry point for Folder mode."""
    asyncio.run(async_folder_main(folder_path, debug))


# ============================================================
# SINGLE-FILE VIDEO MODE  (uses cv2.VideoCapture for local files)
# ============================================================

def run_single_video(video_path: str, show: bool = True, debug: bool = False):
    """
    Process a single video file end-to-end with live display.
    Uses a background AI thread (like original code) but now with
    proper NMS, cooldown, area filtering, and alert logging.

    NOTE: Uses cv2.VideoCapture because this is a local file that needs
    sequential frame-by-frame playback with timing control.
    """
    if not SAM3_AVAILABLE:
        log.error("SAM3 not available. Install ultralytics with SAM3 support.")
        return

    import pytz
    IST = pytz.timezone('Asia/Kolkata')

    frame_buffer  = None
    latest_bboxes = []
    results_lock  = threading.Lock()
    keep_running  = [True]

    # Alert state
    last_alert_mon   = 0.0
    alert_cooldown_s = ALERT_COOLDOWN_SEC

    def ai_worker():
        nonlocal frame_buffer, latest_bboxes
        try:
            predictor = SAM3SemanticPredictor(overrides=dict(
                conf=CONF, task="segment", model=MODEL_PATH,
                device=DEVICE, imgsz=INFERENCE_SIZE,
                half=(DEVICE == "cuda"), verbose=False,
                save=False
            ))
            log.info("✅ SAM3 Model Loaded")
        except Exception as e:
            log.error(f"❌ Model init error: {e}")
            return

        while keep_running[0]:
            if frame_buffer is None:
                time.sleep(0.01)
                continue
            with results_lock:
                img = frame_buffer.copy()

            h, w = img.shape[:2]
            try:
                with torch.inference_mode():
                    results = predictor(img, text=TEXT_PROMPTS)
                bboxes = run_nms_on_masks(results, h, w)
                with results_lock:
                    latest_bboxes = bboxes
            except Exception:
                pass
            time.sleep(0.001)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error(f"Cannot open: {video_path}")
        return

    vw   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps  = cap.get(cv2.CAP_PROP_FPS) or 24.0
    log.info(f"[MAIN] Video: {vw}x{vh} @ {fps:.1f} FPS | {video_path}")

    out_path = "weapon_output.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
    out      = cv2.VideoWriter(out_path, fourcc, fps, (vw, vh))

    ai_thread = threading.Thread(target=ai_worker, daemon=True)
    ai_thread.start()

    frame_count = 0
    frame_delay = 1.0 / fps
    base_dt     = datetime.now(IST)

    try:
        while keep_running[0]:
            t0       = time.time()
            ret, frame = cap.read()
            if not ret:
                log.info("[MAIN] Video complete.")
                break

            frame_count += 1
            elapsed_sec  = frame_count / fps
            current_dt   = base_dt + timedelta(seconds=elapsed_sec)

            # Push frame to AI thread
            if frame_count % max(1, int(fps / 4)) == 0:
                with results_lock:
                    frame_buffer = frame

            with results_lock:
                boxes = list(latest_bboxes)

            # Check alert cooldown
            now_mon     = time.monotonic()
            in_cooldown = (now_mon - last_alert_mon) < alert_cooldown_s
            if boxes and not in_cooldown:
                last_alert_mon = now_mon
                ts = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
                alert_data = {"weapon_count": len(boxes)}
                annotated_alert = annotate_frame(frame, boxes, debug=debug)
                threading.Thread(
                    target=save_alert_image,
                    args=("single_video", annotated_alert, ts, alert_data, None),
                    daemon=True
                ).start()
                log.info(f"[ALERT] Frame {frame_count}: {len(boxes)} weapon(s) detected")

            output = annotate_frame(frame, boxes, cam_id="single_video", debug=debug)

            # Log header
            ui_scale = max(0.4, vw / 1200.0)
            draw_styled_label(
                output,
                f"LOG | {current_dt.strftime('%H:%M:%S')} | Frame: {frame_count}",
                (20, int(40 * ui_scale)),
                font_scale=ui_scale
            )

            out.write(output)

            if show:
                cv2.imshow("Weapon Detection", output)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            process_time = time.time() - t0
            time.sleep(max(0, frame_delay - process_time))

    except KeyboardInterrupt:
        log.info("[MAIN] Interrupted.")
    finally:
        keep_running[0] = False
        cap.release()
        out.release()
        if show:
            cv2.destroyAllWindows()
        log.info(f"[MAIN] Output saved → {out_path}")


# ============================================================
# ENTRYPOINT
# ============================================================

def main():
    input_path = INPUT_PATH
    is_single = (
        os.path.isfile(input_path) and
        input_path.lower().endswith(VIDEO_EXTENSIONS + ('.mp4',))
    )
    if is_single:
        run_single_video(input_path, show=SHOW_WINDOW, debug=DEBUG_OVERLAY)
    elif os.path.isdir(input_path):
        run_folder_mode(input_path, DEBUG_OVERLAY)
    else:
        run_csv_mode(input_path, DEBUG_OVERLAY)

if __name__ == "__main__":
    main()