"""
traffic_enforcement.py
======================
Edge-computing traffic enforcement system — Phase 2 Full Implementation.

Hardware target  : NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
Primary model    : YOLO11m  (COCO vehicles + persons + traffic lights)
Tracking         : supervision ByteTrack
Secondary models : Custom YOLO11n classifiers for helmet / seatbelt
Violations       : 7 types — HELMET_NONCOMPLIANCE, SEATBELT_NONCOMPLIANCE,
                   TRIPLE_RIDING, WRONG_SIDE_DRIVING, STOP_LINE_VIOLATION,
                   RED_LIGHT_VIOLATION, ILLEGAL_PARKING

Run
---
    python traffic_enforcement.py --config configs/cam_int_01.json \\
        --model yolo11m.pt \\
        --helmet-model helmet_yolo11n.pt \\
        --seatbelt-model seatbelt_yolo11n.pt \\
        --output ./output/enforced.mp4 \\
        --live-preview

Author : Senior ML Engineer — Phase 2 Implementation
Date   : 2026-06-20
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import queue
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Any, Deque, Dict, Final, List, Optional, Set, Tuple

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════════════
#  §0  CONSTANTS & CLASS-ID REGISTRY
# ═══════════════════════════════════════════════════════════════════════════

# ── COCO class IDs matched by YOLO11m ───────────────────────────────────
CLASS_PERSON: Final[int] = 0
CLASS_BICYCLE: Final[int] = 1
CLASS_CAR: Final[int] = 2
CLASS_MOTORCYCLE: Final[int] = 3
CLASS_BUS: Final[int] = 5
CLASS_TRUCK: Final[int] = 7
CLASS_TRAFFIC_LIGHT: Final[int] = 9

VEHICLE_CLASS_IDS: Final[frozenset] = frozenset({
    CLASS_CAR, CLASS_MOTORCYCLE, CLASS_BUS, CLASS_TRUCK,
})
FOUR_WHEELER_IDS: Final[frozenset] = frozenset({CLASS_CAR, CLASS_BUS, CLASS_TRUCK})
TWO_WHEELER_IDS: Final[frozenset] = frozenset({CLASS_MOTORCYCLE, CLASS_BICYCLE})

# ── Human-readable class name map for OSD ────────────────────────────────
COCO_NAMES: Dict[int, str] = {
    CLASS_PERSON: "person", CLASS_BICYCLE: "bicycle", CLASS_CAR: "car",
    CLASS_MOTORCYCLE: "moto", CLASS_BUS: "bus", CLASS_TRUCK: "truck",
    CLASS_TRAFFIC_LIGHT: "tl",
}

# ── Secondary classifier class IDs ───────────────────────────────────────
HELMET_CLASS: Final[int] = 0        # class 0 = helmet worn
NO_HELMET_CLASS: Final[int] = 1     # class 1 = no helmet
SEATBELT_CLASS: Final[int] = 0      # class 0 = belted
NO_SEATBELT_CLASS: Final[int] = 1   # class 1 = unbelted

# ── Detection & inference thresholds ─────────────────────────────────────
DEFAULT_CONF_THRESHOLD: Final[float] = 0.35
DEFAULT_IOU_THRESHOLD: Final[float] = 0.45
HELMET_CONF_THRESHOLD: Final[float] = 0.40
SEATBELT_CONF_THRESHOLD: Final[float] = 0.40

# ── Violation logic constants ─────────────────────────────────────────────
TRIPLE_RIDE_MIN_PERSONS: Final[int] = 3
# cos(120°) ≈ -0.5  →  angle between motion and legal-flow > 120° = wrong side
WRONG_SIDE_COSINE_THRESHOLD: Final[float] = -0.5
WRONG_SIDE_MIN_DISP_PX: Final[float] = 15.0
# Number of consecutive frames inside the no-parking zone while stationary
ILLEGAL_PARKING_DWELL_FRAMES: Final[int] = 300          # ~10 s @ 30 fps
ILLEGAL_PARKING_STATIONARY_PX: Final[float] = 20.0
# Minimum crop dimension to bother running a secondary model
MIN_CROP_DIMENSION_PX: Final[int] = 16

# ── Traffic-light oracle ──────────────────────────────────────────────────
# Temporal smoothing: majority vote over this many recent inferences
TL_VOTE_BUFFER_LEN: Final[int] = 5
# Minimum pixel-count of dominant HSV mask to declare a colour
TL_MIN_PIXEL_SCORE: Final[float] = 80.0

# ── OSD / display ─────────────────────────────────────────────────────────
PALETTE_BGR: Dict[str, Tuple[int, int, int]] = {
    "red":     (0,   0,   255),
    "yellow":  (0,   220, 220),
    "green":   (0,   200, 0),
    "unknown": (120, 120, 120),
    "viol":    (0,   0,   255),
    "box":     (50,  205, 50),
    "trace":   (255, 165, 0),
    "osd_bg":  (30,  30,  30),
    "osd_txt": (230, 230, 230),
}


class ViolationType(Enum):
    """Canonical violation identifiers — values used in JSON logs + DB keys."""
    HELMET_NONCOMPLIANCE   = "HELMET_NONCOMPLIANCE"
    SEATBELT_NONCOMPLIANCE = "SEATBELT_NONCOMPLIANCE"
    TRIPLE_RIDING          = "TRIPLE_RIDING"
    WRONG_SIDE_DRIVING     = "WRONG_SIDE_DRIVING"
    STOP_LINE_VIOLATION    = "STOP_LINE_VIOLATION"
    RED_LIGHT_VIOLATION    = "RED_LIGHT_VIOLATION"
    ILLEGAL_PARKING        = "ILLEGAL_PARKING"


# ═══════════════════════════════════════════════════════════════════════════
#  §1  DATA CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Immutable per-camera spatial calibration bundle.

    All polygon / line coordinates are **pixel-space** for the source
    video resolution.  Populated via ``load_camera_config()`` from JSON.
    """
    camera_id: str
    source_path: str
    resolution: Tuple[int, int]              # (width, height)

    # ── Zone geometries (pixel-space) ─────────────────────────────────
    stop_line_polygon: np.ndarray            # shape (N, 2) int32
    intersection_entry_line_start: sv.Point  # sv.Point(x, y)
    intersection_entry_line_end:   sv.Point
    legal_flow_vector: np.ndarray            # shape (2,) float64
    no_parking_polygon: np.ndarray           # shape (M, 2) int32

    # ── Windshield ROI fractions (of vehicle bbox) ────────────────────
    windshield_top_frac:    float = 0.0
    windshield_bottom_frac: float = 0.40
    windshield_left_frac:   float = 0.15
    windshield_right_frac:  float = 0.85

    # ── Inference device for secondary models ─────────────────────────
    device: str = "cuda"   # "cuda" or "cpu"


@dataclass(slots=True)
class ViolationEvent:
    """Single enforcement record — JSON-serialisable, DB-ready."""
    event_id:       str   = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc:  str   = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    camera_id:       str  = ""
    frame_index:     int  = 0
    violation_type:  str  = ""
    tracker_id:      int  = -1
    vehicle_class_id: int = -1
    confidence:      float = 0.0
    bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


# ═══════════════════════════════════════════════════════════════════════════
#  §2  STRUCTURED JSON LOGGER
# ═══════════════════════════════════════════════════════════════════════════

class StructuredJSONLogger:
    """Thread-safe, date-tagged JSONL log sink.

    Each call to ``log_event`` appends exactly one JSON line to a file
    named  ``violations_{camera_id}_{YYYYMMDD}.jsonl``.  The write is
    protected by a ``threading.Lock`` so the background image-saver
    thread can also log without corruption.
    """

    def __init__(self, log_dir: str, camera_id: str) -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        date_tag = datetime.now().strftime("%Y%m%d")
        self._log_path = (
            self._log_dir / f"violations_{camera_id}_{date_tag}.jsonl"
        )
        self._lock = threading.Lock()

        # Mirror to stdlib logger for systemd / journald integration
        self._syslog = logging.getLogger(f"enforcement.{camera_id}")
        self._syslog.setLevel(logging.INFO)
        if not self._syslog.handlers:
            _h = logging.StreamHandler()
            _h.setFormatter(logging.Formatter(
                "[%(asctime)s] %(name)s %(levelname)-5s %(message)s",
                datefmt="%H:%M:%S",
            ))
            self._syslog.addHandler(_h)

    def log_event(self, event: ViolationEvent) -> None:
        """Append *event* as a single JSON line (thread-safe)."""
        line = event.to_json() + "\n"
        with self._lock:
            with open(self._log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        self._syslog.info(
            "VIOLATION %-26s  tracker=%-4d  conf=%.2f",
            event.violation_type, event.tracker_id, event.confidence,
        )


# ═══════════════════════════════════════════════════════════════════════════
#  §3  MULTI-THREADED EVIDENCE IMAGE SAVER
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class _SaveJob:
    event: ViolationEvent
    frame: np.ndarray        # full annotated frame (BGR)
    crop:  np.ndarray | None # tight vehicle crop (optional)


class ThreadedImageSaver:
    """Background-thread JPEG writer decoupled from the inference hotpath.

    ``enqueue`` is non-blocking and silently drops jobs under extreme
    back-pressure rather than stalling the main loop.
    File layout::

        <evidence_dir>/
          HELMET_NONCOMPLIANCE/
            <event_id>_<tid>_full.jpg
            <event_id>_<tid>_crop.jpg
          RED_LIGHT_VIOLATION/
            ...
    """

    def __init__(
        self,
        output_dir: str,
        max_queue_size: int = 256,
        jpeg_quality: int = 92,
    ) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue[_SaveJob | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._quality = jpeg_quality
        self._thread = threading.Thread(
            target=self._drain, daemon=True, name="img-saver"
        )
        self._thread.start()

    def enqueue(
        self,
        event: ViolationEvent,
        frame: np.ndarray,
        crop:  np.ndarray | None = None,
    ) -> None:
        """Non-blocking push.  Logs warning if queue is saturated."""
        try:
            self._q.put_nowait(_SaveJob(event=event, frame=frame, crop=crop))
        except queue.Full:
            logging.getLogger(f"enforcement.{event.camera_id}").warning(
                "Evidence queue FULL — dropping image for %s (tracker=%d)",
                event.violation_type, event.tracker_id
            )

    def shutdown(self) -> None:
        """Drain remaining jobs then join the thread (timeout = 10 s)."""
        self._q.put(None)
        self._thread.join(timeout=10.0)

    def _drain(self) -> None:
        params = [cv2.IMWRITE_JPEG_QUALITY, self._quality]
        while True:
            job = self._q.get()
            if job is None:
                break
            vdir = self._out / job.event.violation_type
            vdir.mkdir(parents=True, exist_ok=True)
            stem = f"{job.event.event_id}_{job.event.tracker_id}"
            cv2.imwrite(str(vdir / f"{stem}_full.jpg"), job.frame, params)
            if job.crop is not None and job.crop.size > 0:
                cv2.imwrite(str(vdir / f"{stem}_crop.jpg"), job.crop, params)


# ═══════════════════════════════════════════════════════════════════════════
#  §4  TRAFFIC LIGHT STATE ORACLE
# ═══════════════════════════════════════════════════════════════════════════

class TrafficLightState(Enum):
    RED     = "red"
    YELLOW  = "yellow"
    GREEN   = "green"
    UNKNOWN = "unknown"


class TrafficLightOracle:
    """HSV-colour-band heuristic on the largest detected traffic-light crop.

    Implementation details
    ----------------------
    * Selects the largest ``CLASS_TRAFFIC_LIGHT`` detection by area.
    * Converts the crop to HSV (OpenCV convention: H 0–179).
    * Scores each colour band by the sum of positive pixels in the
      top-third (red), mid-third (yellow), bottom-third (green) of the
      crop.  This exploits the physical layout of traffic lights.
    * The raw per-frame result is fed into a majority-vote ring buffer
      (``TL_VOTE_BUFFER_LEN`` frames) to suppress sensor flicker.
    * Frame-boundary clamp prevents negative-stride slices.

    In production, replace with a fine-tuned YOLO11n-cls model for
    improved accuracy in adverse lighting and partial-occlusion cases.
    """

    # OpenCV HSV: H ∈ [0, 179]
    _RED_LO1 = np.array([0,   120, 100], dtype=np.uint8)
    _RED_HI1 = np.array([10,  255, 255], dtype=np.uint8)
    _RED_LO2 = np.array([160, 120, 100], dtype=np.uint8)
    _RED_HI2 = np.array([179, 255, 255], dtype=np.uint8)
    _YEL_LO  = np.array([15,  100, 100], dtype=np.uint8)
    _YEL_HI  = np.array([35,  255, 255], dtype=np.uint8)
    _GRN_LO  = np.array([40,  80,  80],  dtype=np.uint8)
    _GRN_HI  = np.array([90,  255, 255], dtype=np.uint8)

    def __init__(self) -> None:
        self._vote_buffer: Deque[TrafficLightState] = collections.deque(
            maxlen=TL_VOTE_BUFFER_LEN
        )
        # Cached last known-good state for fast-return when no light detected
        self._last_known: TrafficLightState = TrafficLightState.UNKNOWN

    def infer_state(
        self,
        frame: np.ndarray,
        raw_detections: sv.Detections,
    ) -> TrafficLightState:
        """Return the temporally-smoothed traffic-light state.

        Parameters
        ----------
        frame:
            Full BGR frame (H, W, 3).
        raw_detections:
            Detections **before** ByteTrack filtering so static objects
            (traffic lights) are not stripped.
        """
        if raw_detections.class_id is None or len(raw_detections) == 0:
            self._vote_buffer.append(TrafficLightState.UNKNOWN)
            return self._majority_vote()

        tl_mask = raw_detections.class_id == CLASS_TRAFFIC_LIGHT
        tl_dets = raw_detections[tl_mask]
        if len(tl_dets) == 0:
            self._vote_buffer.append(self._last_known)
            return self._majority_vote()

        # ── Choose the largest detection by bbox area ─────────────────
        areas = (
            (tl_dets.xyxy[:, 2] - tl_dets.xyxy[:, 0]) *
            (tl_dets.xyxy[:, 3] - tl_dets.xyxy[:, 1])
        )
        idx = int(np.argmax(areas))
        fh, fw = frame.shape[:2]
        x1 = max(0, int(tl_dets.xyxy[idx, 0]))
        y1 = max(0, int(tl_dets.xyxy[idx, 1]))
        x2 = min(fw, int(tl_dets.xyxy[idx, 2]))
        y2 = min(fh, int(tl_dets.xyxy[idx, 3]))

        if x2 - x1 < MIN_CROP_DIMENSION_PX or y2 - y1 < MIN_CROP_DIMENSION_PX:
            self._vote_buffer.append(self._last_known)
            return self._majority_vote()

        crop = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h    = crop.shape[0]

        # ── Zone-aware scoring: top=red, mid=yellow, bot=green ────────
        top  = hsv[: h // 3, :, :]
        mid  = hsv[h // 3 : 2 * h // 3, :, :]
        bot  = hsv[2 * h // 3 :, :, :]

        red_score = float(
            np.sum(cv2.inRange(top, self._RED_LO1, self._RED_HI1)) +
            np.sum(cv2.inRange(top, self._RED_LO2, self._RED_HI2))
        )
        yel_score = float(np.sum(cv2.inRange(mid, self._YEL_LO, self._YEL_HI)))
        grn_score = float(np.sum(cv2.inRange(bot, self._GRN_LO, self._GRN_HI)))

        scores = {
            TrafficLightState.RED:    red_score,
            TrafficLightState.YELLOW: yel_score,
            TrafficLightState.GREEN:  grn_score,
        }
        best  = max(scores, key=lambda s: scores[s])
        state = best if scores[best] >= TL_MIN_PIXEL_SCORE else TrafficLightState.UNKNOWN

        self._vote_buffer.append(state)
        self._last_known = state
        return self._majority_vote()

    def _majority_vote(self) -> TrafficLightState:
        if not self._vote_buffer:
            return TrafficLightState.UNKNOWN
        counts: Dict[TrafficLightState, int] = collections.Counter(
            self._vote_buffer
        )  # type: ignore[assignment]
        return max(counts, key=lambda s: counts[s])


# ═══════════════════════════════════════════════════════════════════════════
#  §5  ABSTRACT BASE + VIOLATION ANALYZERS
# ═══════════════════════════════════════════════════════════════════════════

class ViolationAnalyzer(ABC):
    """Stateful per-rule analyzer.  One instance lives for the video lifetime."""

    @abstractmethod
    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,    # ByteTrack-filtered
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        ...

    @abstractmethod
    def prune(self, active_tids: Set[int]) -> None:
        """Garbage-collect state for trackers that have disappeared."""
        ...


# ── §5-A  Helmet Non-compliance ───────────────────────────────────────────

class HelmetAnalyzer(ViolationAnalyzer):
    """Two-wheeler → find riders by centroid containment → head crop → classify.

    Spatial contract
    ----------------
    * A ``CLASS_PERSON`` detection whose *centroid* falls within the
      motorcycle's bounding box expanded **15 % upward** (to capture the
      torso above the saddle) is counted as a rider on that motorcycle.
    * The rider with the *smallest y1* (topmost in frame, i.e. front
      rider / driver) is selected; their top 35 % of bbox height is
      cropped as the head region.
    * The crop is rejected if either dimension is < ``MIN_CROP_DIMENSION_PX``
      to avoid running the model on noise.
    * ``_already_flagged`` prevents re-running inference after a tracker
      has been cited — saving GPU time and avoiding duplicate log entries.
    """

    def __init__(self, helmet_model_path: str, device: str = "cuda") -> None:
        self._model = YOLO(helmet_model_path)
        self._device = device
        self._already_flagged: Set[int] = set()

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []
        if detections.class_id is None or len(detections) == 0:
            return events

        moto_mask   = np.isin(detections.class_id, list(TWO_WHEELER_IDS))
        person_mask = detections.class_id == CLASS_PERSON
        moto_dets   = detections[moto_mask]
        person_dets = detections[person_mask]

        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        fh, fw = frame.shape[:2]
        # Pre-compute all person centres once (vectorised)
        pcx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) * 0.5
        pcy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) * 0.5

        for m_idx in range(len(moto_dets)):
            if moto_dets.tracker_id is None:
                continue
            tid = int(moto_dets.tracker_id[m_idx])
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            expanded_top = my1 - 0.15 * (my2 - my1)

            inside = (
                (pcx >= mx1) & (pcx <= mx2) &
                (pcy >= expanded_top) & (pcy <= my2)
            )
            rider_idx = np.where(inside)[0]
            if len(rider_idx) == 0:
                continue

            # Front rider = smallest y1 (topmost bbox)
            top_i = rider_idx[int(np.argmin(person_dets.xyxy[rider_idx, 1]))]
            px1   = max(0, int(person_dets.xyxy[top_i, 0]))
            py1   = max(0, int(person_dets.xyxy[top_i, 1]))
            px2   = min(fw, int(person_dets.xyxy[top_i, 2]))
            py2_h = min(fh, int(py1 + 0.35 * (person_dets.xyxy[top_i, 3] - py1)))

            if (px2 - px1) < MIN_CROP_DIMENSION_PX or (py2_h - py1) < MIN_CROP_DIMENSION_PX:
                continue

            head_crop = frame[py1:py2_h, px1:px2]
            if head_crop.size == 0:
                continue

            results  = self._model(head_crop, verbose=False, device=self._device)[0]
            sec_dets = sv.Detections.from_ultralytics(results)

            if sec_dets.class_id is None or len(sec_dets) == 0:
                continue

            no_helmet = (
                (sec_dets.class_id == NO_HELMET_CLASS) &
                (sec_dets.confidence >= HELMET_CONF_THRESHOLD)
            )
            if not np.any(no_helmet):
                continue

            conf = float(np.max(sec_dets.confidence[no_helmet]))
            self._already_flagged.add(tid)
            events.append(ViolationEvent(
                camera_id        = camera_cfg.camera_id,
                frame_index      = frame_index,
                violation_type   = ViolationType.HELMET_NONCOMPLIANCE.value,
                tracker_id       = tid,
                vehicle_class_id = int(moto_dets.class_id[m_idx]),
                confidence       = conf,
                bbox_xyxy        = tuple(moto_dets.xyxy[m_idx].tolist()),
                extra            = {
                    "rider_count": int(len(rider_idx)),
                    "head_crop_size": [int(py2_h - py1), int(px2 - px1)],
                },
            ))
        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)


# ── §5-B  Seatbelt Non-compliance ─────────────────────────────────────────

class SeatbeltAnalyzer(ViolationAnalyzer):
    """Four-wheeler → windshield ROI crop → seatbelt classifier.

    Spatial contract
    ----------------
    * Windshield ROI = sub-rectangle of vehicle bbox defined by
      ``windshield_{top,bottom,left,right}_frac`` in ``CameraConfig``.
    * Default fractions (top 0 %, bottom 40 %, inner 70 % width)
      target the upper-front windshield area visible in a fixed overhead
      or slightly elevated intersection camera.
    * Crop is pixel-clamped to frame boundaries.
    * Already-flagged tracker IDs are skipped before any crop is made
      (avoids redundant secondary inference on known violators).
    """

    def __init__(self, seatbelt_model_path: str, device: str = "cuda") -> None:
        self._model  = YOLO(seatbelt_model_path)
        self._device = device
        self._already_flagged: Set[int] = set()

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []
        if detections.class_id is None or len(detections) == 0:
            return events

        four_mask = np.isin(detections.class_id, list(FOUR_WHEELER_IDS))
        car_dets  = detections[four_mask]
        if len(car_dets) == 0:
            return events

        fh, fw = frame.shape[:2]
        cfg = camera_cfg

        for c_idx in range(len(car_dets)):
            if car_dets.tracker_id is None:
                continue
            tid = int(car_dets.tracker_id[c_idx])
            if tid in self._already_flagged:
                continue

            x1, y1, x2, y2 = car_dets.xyxy[c_idx].astype(int)
            bw, bh = x2 - x1, y2 - y1
            if bw < 1 or bh < 1:
                continue

            # Compute windshield ROI and clamp to frame
            ws_x1 = max(0,  x1 + int(cfg.windshield_left_frac   * bw))
            ws_x2 = min(fw, x1 + int(cfg.windshield_right_frac  * bw))
            ws_y1 = max(0,  y1 + int(cfg.windshield_top_frac    * bh))
            ws_y2 = min(fh, y1 + int(cfg.windshield_bottom_frac * bh))

            if (ws_x2 - ws_x1) < MIN_CROP_DIMENSION_PX or \
               (ws_y2 - ws_y1) < MIN_CROP_DIMENSION_PX:
                continue

            ws_crop = frame[ws_y1:ws_y2, ws_x1:ws_x2]
            if ws_crop.size == 0:
                continue

            results  = self._model(ws_crop, verbose=False, device=self._device)[0]
            sec_dets = sv.Detections.from_ultralytics(results)

            if sec_dets.class_id is None or len(sec_dets) == 0:
                continue

            no_belt = (
                (sec_dets.class_id == NO_SEATBELT_CLASS) &
                (sec_dets.confidence >= SEATBELT_CONF_THRESHOLD)
            )
            if not np.any(no_belt):
                continue

            conf = float(np.max(sec_dets.confidence[no_belt]))
            self._already_flagged.add(tid)
            events.append(ViolationEvent(
                camera_id        = cfg.camera_id,
                frame_index      = frame_index,
                violation_type   = ViolationType.SEATBELT_NONCOMPLIANCE.value,
                tracker_id       = tid,
                vehicle_class_id = int(car_dets.class_id[c_idx]),
                confidence       = conf,
                bbox_xyxy        = tuple(car_dets.xyxy[c_idx].tolist()),
                extra            = {
                    "ws_roi": [ws_x1, ws_y1, ws_x2, ws_y2],
                },
            ))
        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)


# ── §5-C  Triple Riding ────────────────────────────────────────────────────

class TripleRidingAnalyzer(ViolationAnalyzer):
    """Count person-centroids inside each motorcycle's expanded bbox.

    Spatial contract
    ----------------
    * Motorcycle bbox is expanded 20 % upward (``my1 - 0.20 * h``) to
      cover passengers behind/above the fuel tank.
    * Person centroid containment is checked vectorially.
    * Trigger threshold: ``TRIPLE_RIDE_MIN_PERSONS`` ≥ 3.
    * Once flagged, the tracker ID is added to ``_already_flagged`` to
      emit exactly one event per unique vehicle sighting.
    """

    def __init__(self) -> None:
        self._already_flagged: Set[int] = set()

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []
        if detections.class_id is None or len(detections) == 0:
            return events

        moto_mask   = detections.class_id == CLASS_MOTORCYCLE
        person_mask = detections.class_id == CLASS_PERSON
        moto_dets   = detections[moto_mask]
        person_dets = detections[person_mask]

        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        pcx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) * 0.5
        pcy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) * 0.5

        for m_idx in range(len(moto_dets)):
            if moto_dets.tracker_id is None:
                continue
            tid = int(moto_dets.tracker_id[m_idx])
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            exp_top = my1 - 0.20 * (my2 - my1)

            inside = (
                (pcx >= mx1) & (pcx <= mx2) &
                (pcy >= exp_top) & (pcy <= my2)
            )
            count = int(np.sum(inside))
            if count < TRIPLE_RIDE_MIN_PERSONS:
                continue

            self._already_flagged.add(tid)
            events.append(ViolationEvent(
                camera_id        = camera_cfg.camera_id,
                frame_index      = frame_index,
                violation_type   = ViolationType.TRIPLE_RIDING.value,
                tracker_id       = tid,
                vehicle_class_id = CLASS_MOTORCYCLE,
                confidence       = 1.0,   # deterministic count — no model uncertainty
                bbox_xyxy        = tuple(moto_dets.xyxy[m_idx].tolist()),
                extra            = {"rider_count": count},
            ))
        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)


# ── §5-D  Wrong-Side Driving ──────────────────────────────────────────────

class WrongSideAnalyzer(ViolationAnalyzer):
    """Velocity vector cosine-similarity vs. legal flow direction.

    Spatial / mathematical contract
    --------------------------------
    * For each tracked vehicle, an EMA-smoothed velocity is maintained:
      ``v_ema = α * v_current + (1 - α) * v_ema_prev``  (α = 0.4).
    * Velocity is computed from inter-frame centroid delta (pixels/frame).
    * Before cosine comparison, displacement must be ≥ ``WRONG_SIDE_MIN_DISP_PX``
      to avoid flagging stationary or jittering detections.
    * cos θ = dot(v_ema_unit, legal_unit)
    * cos θ ≤ WRONG_SIDE_COSINE_THRESHOLD (-0.5) → angle > 120° → wrong side.
    * Confidence = |cos θ| (magnitude of opposite-direction component).
    * Tracker IDs that vanish are pruned from the velocity table each frame.
    """

    _EMA_ALPHA: float = 0.4  # velocity smoothing factor

    def __init__(self) -> None:
        # tracker_id → (ema_vx, ema_vy)
        self._ema_vel: Dict[int, Tuple[float, float]] = {}
        # tracker_id → (prev_cx, prev_cy)
        self._prev_centre: Dict[int, Tuple[float, float]] = {}
        self._already_flagged: Set[int] = set()

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []
        if (detections.class_id is None or len(detections) == 0 or
                detections.tracker_id is None):
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            return events

        legal_vec  = camera_cfg.legal_flow_vector.astype(np.float64)
        legal_norm = np.linalg.norm(legal_vec)
        if legal_norm < 1e-9:
            return events
        legal_unit = legal_vec / legal_norm

        active_tids: Set[int] = set()
        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            active_tids.add(tid)

            cx = float((veh_dets.xyxy[v_idx, 0] + veh_dets.xyxy[v_idx, 2]) * 0.5)
            cy = float((veh_dets.xyxy[v_idx, 1] + veh_dets.xyxy[v_idx, 3]) * 0.5)

            if tid in self._prev_centre:
                px, py = self._prev_centre[tid]
                dx, dy = cx - px, cy - py
                disp   = np.hypot(dx, dy)

                if disp > 1e-6:
                    # Update EMA velocity
                    nvx, nvy = dx / disp, dy / disp
                    if tid in self._ema_vel:
                        evx, evy = self._ema_vel[tid]
                        evx = self._EMA_ALPHA * nvx + (1 - self._EMA_ALPHA) * evx
                        evy = self._EMA_ALPHA * nvy + (1 - self._EMA_ALPHA) * evy
                    else:
                        evx, evy = nvx, nvy
                    self._ema_vel[tid] = (evx, evy)

                    # Evaluate cosine only when displaced enough
                    if (disp >= WRONG_SIDE_MIN_DISP_PX and
                            tid not in self._already_flagged):
                        ema_norm = np.hypot(evx, evy)
                        if ema_norm > 1e-9:
                            ema_unit  = np.array([evx, evy]) / ema_norm
                            cos_theta = float(np.dot(ema_unit, legal_unit))

                            if cos_theta <= WRONG_SIDE_COSINE_THRESHOLD:
                                self._already_flagged.add(tid)
                                events.append(ViolationEvent(
                                    camera_id        = camera_cfg.camera_id,
                                    frame_index      = frame_index,
                                    violation_type   = ViolationType.WRONG_SIDE_DRIVING.value,
                                    tracker_id       = tid,
                                    vehicle_class_id = int(veh_dets.class_id[v_idx]),
                                    confidence       = float(abs(cos_theta)),
                                    bbox_xyxy        = tuple(veh_dets.xyxy[v_idx].tolist()),
                                    extra            = {
                                        "cos_theta":       round(cos_theta, 4),
                                        "displacement_px": round(disp, 1),
                                        "ema_vel":         [round(evx, 4), round(evy, 4)],
                                    },
                                ))

            self._prev_centre[tid] = (cx, cy)

        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)
        for t in list(self._prev_centre.keys()):
            if t not in active_tids:
                self._prev_centre.pop(t, None)
                self._ema_vel.pop(t, None)


# ── §5-E  Stop-Line Violation ─────────────────────────────────────────────

class StopLineAnalyzer(ViolationAnalyzer):
    """``sv.PolygonZone`` containment trigger while traffic light is red.

    State machine
    -------------
    * ``_was_red``        – light state in the previous frame.
    * ``_inside_before_red`` – set of tracker IDs inside the stop zone
      at the exact frame when the light *transitions* to red.  These
      vehicles are grace-listed: they were already stopped at the line
      and should not be cited.
    * ``_known_in_zone``  – tracker IDs inside the zone in the previous
      frame.  A *new entrant* is (current ∩ zone) − known − grace.
    * A new entrant while ``is_red`` → violation event.

    Zone geometry
    -------------
    ``stop_line_polygon`` should be a narrow rectangle drawn on the
    *approach side* of the painted stop line (vehicles cross into it
    as they roll over the line).  The polygon is lazy-initialised on
    first frame.
    """

    def __init__(self) -> None:
        self._zone:              Optional[sv.PolygonZone] = None
        self._inside_before_red: Set[int]  = set()
        self._known_in_zone:     Set[int]  = set()
        self._was_red:           bool      = False
        self._already_flagged:   Set[int]  = set()

    def _get_zone(self, cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(polygon=cfg.stop_line_polygon)
        return self._zone

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []
        zone   = self._get_zone(camera_cfg)
        is_red = traffic_light == TrafficLightState.RED

        if (detections.class_id is None or len(detections) == 0 or
                detections.tracker_id is None):
            self._was_red = is_red
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            self._was_red = is_red
            return events

        in_zone_mask: np.ndarray = zone.trigger(veh_dets)   # shape (N,) bool
        current_in_zone: Set[int] = set()
        for v_idx in range(len(veh_dets)):
            if in_zone_mask[v_idx]:
                current_in_zone.add(int(veh_dets.tracker_id[v_idx]))

        # ── Red-onset snapshot ───────────────────────────────────────
        if is_red and not self._was_red:
            self._inside_before_red = set(current_in_zone)

        # ── Detect new entrants on red ───────────────────────────────
        if is_red:
            new_in = current_in_zone - self._known_in_zone - self._inside_before_red
            for tid in new_in:
                if tid in self._already_flagged:
                    continue
                # Resolve tracker_id → detection index
                hit = np.where(veh_dets.tracker_id == tid)[0]
                if len(hit) == 0:
                    continue
                v_idx = int(hit[0])
                self._already_flagged.add(tid)
                events.append(ViolationEvent(
                    camera_id        = camera_cfg.camera_id,
                    frame_index      = frame_index,
                    violation_type   = ViolationType.STOP_LINE_VIOLATION.value,
                    tracker_id       = tid,
                    vehicle_class_id = int(veh_dets.class_id[v_idx]),
                    confidence       = float(
                        veh_dets.confidence[v_idx]
                        if veh_dets.confidence is not None else 1.0
                    ),
                    bbox_xyxy = tuple(veh_dets.xyxy[v_idx].tolist()),
                ))

        self._known_in_zone = current_in_zone
        self._was_red       = is_red
        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)
        self._inside_before_red.intersection_update(active_tids)
        self._known_in_zone.intersection_update(active_tids)


# ── §5-F  Red-Light Violation ─────────────────────────────────────────────

class RedLightAnalyzer(ViolationAnalyzer):
    """``sv.LineZone`` crossing trigger while traffic light is RED.

    Implementation notes
    --------------------
    * ``sv.LineZone.trigger()`` returns ``(crossed_in, crossed_out)``
      boolean arrays per detection.
    * ``crossed_in[i] = True`` → detection *i* crossed the line from the
      approach side into the intersection.
    * We call ``trigger()`` unconditionally each frame so the LineZone's
      internal per-tracker crossing state stays up to date; then we
      check the traffic-light colour before emitting events.
    * ``triggering_anchors`` default (BOTTOM_CENTER) is appropriate for
      a horizontal entry line: vehicle's wheel contact point crosses last.
    """

    def __init__(self) -> None:
        self._line_zone:     Optional[sv.LineZone] = None
        self._already_flagged: Set[int] = set()

    def _get_zone(self, cfg: CameraConfig) -> sv.LineZone:
        if self._line_zone is None:
            self._line_zone = sv.LineZone(
                start=cfg.intersection_entry_line_start,
                end=cfg.intersection_entry_line_end,
            )
        return self._line_zone

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events:    List[ViolationEvent] = []
        line_zone = self._get_zone(camera_cfg)
        is_red    = traffic_light == TrafficLightState.RED

        if (detections.class_id is None or len(detections) == 0 or
                detections.tracker_id is None):
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            return events

        # Always call trigger to keep internal crossing-history current
        crossed_in, _ = line_zone.trigger(detections=veh_dets)

        if not is_red:
            return events  # light not red — crossing is legal

        for v_idx in range(len(veh_dets)):
            if not crossed_in[v_idx]:
                continue
            tid = int(veh_dets.tracker_id[v_idx])
            if tid in self._already_flagged:
                continue
            self._already_flagged.add(tid)
            events.append(ViolationEvent(
                camera_id        = camera_cfg.camera_id,
                frame_index      = frame_index,
                violation_type   = ViolationType.RED_LIGHT_VIOLATION.value,
                tracker_id       = tid,
                vehicle_class_id = int(veh_dets.class_id[v_idx]),
                confidence       = float(
                    veh_dets.confidence[v_idx]
                    if veh_dets.confidence is not None else 1.0
                ),
                bbox_xyxy = tuple(veh_dets.xyxy[v_idx].tolist()),
                extra     = {"line_in_count": line_zone.in_count},
            ))
        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)


# ── §5-G  Illegal Parking ─────────────────────────────────────────────────

class IllegalParkingAnalyzer(ViolationAnalyzer):
    """``sv.PolygonZone`` dwell-counter with adaptive stationarity check.

    Algorithm
    ---------
    1. For each vehicle inside ``no_parking_polygon``, record an anchor
       centroid on first appearance.
    2. Each subsequent frame, compute Euclidean displacement from anchor.
       * Displacement > ``ILLEGAL_PARKING_STATIONARY_PX`` (20 px) →
         vehicle moved; reset anchor to current centroid and reset counter.
       * Displacement ≤ 20 px → vehicle stationary; increment counter.
    3. Counter ≥ ``ILLEGAL_PARKING_DWELL_FRAMES`` (300 @ 30 fps = ~10 s)
       AND ``tid`` not yet flagged → emit violation.
    4. Vehicles that leave the zone have their state pruned.
    5. Vehicles that disappear from tracking (lost / merged) are pruned
       by diffing active tids each frame.
    """

    def __init__(self) -> None:
        self._zone:   Optional[sv.PolygonZone] = None
        # tracker_id → (anchor_cx, anchor_cy, dwell_count)
        self._dwell:           Dict[int, Tuple[float, float, int]] = {}
        self._already_flagged: Set[int] = set()

    def _get_zone(self, cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(polygon=cfg.no_parking_polygon)
        return self._zone

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events = []
        zone   = self._get_zone(camera_cfg)

        if (detections.class_id is None or len(detections) == 0 or
                detections.tracker_id is None):
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            return events

        in_zone: np.ndarray = zone.trigger(veh_dets)   # bool array
        active_tids: Set[int] = set()

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            active_tids.add(tid)
            cx = float((veh_dets.xyxy[v_idx, 0] + veh_dets.xyxy[v_idx, 2]) * 0.5)
            cy = float((veh_dets.xyxy[v_idx, 1] + veh_dets.xyxy[v_idx, 3]) * 0.5)

            if not in_zone[v_idx]:
                self._dwell.pop(tid, None)
                continue

            if tid not in self._dwell:
                self._dwell[tid] = (cx, cy, 1)
                continue

            anc_cx, anc_cy, count = self._dwell[tid]
            disp = float(np.hypot(cx - anc_cx, cy - anc_cy))

            if disp > ILLEGAL_PARKING_STATIONARY_PX:
                # Significant movement — reset anchor
                self._dwell[tid] = (cx, cy, 1)
                continue

            count += 1
            self._dwell[tid] = (anc_cx, anc_cy, count)

            if count >= ILLEGAL_PARKING_DWELL_FRAMES and tid not in self._already_flagged:
                self._already_flagged.add(tid)
                events.append(ViolationEvent(
                    camera_id        = camera_cfg.camera_id,
                    frame_index      = frame_index,
                    violation_type   = ViolationType.ILLEGAL_PARKING.value,
                    tracker_id       = tid,
                    vehicle_class_id = int(veh_dets.class_id[v_idx]),
                    confidence       = 1.0,
                    bbox_xyxy        = tuple(veh_dets.xyxy[v_idx].tolist()),
                    extra            = {
                        "dwell_frames": count,
                        "dwell_seconds": round(count / 30.0, 1),
                    },
                ))

        return events

    def prune(self, active_tids: Set[int]) -> None:
        self._already_flagged.intersection_update(active_tids)
        for t in list(self._dwell.keys()):
            if t not in active_tids:
                self._dwell.pop(t, None)


# ═══════════════════════════════════════════════════════════════════════════
#  §6  ANNOTATION OVERLAY
# ═══════════════════════════════════════════════════════════════════════════

class AnnotationOverlay:
    """Renders all visual layers onto the output frame.

    Layers (bottom-to-top)
    ----------------------
    1. Tracking traces  — coloured motion trails per tracker.
    2. Bounding boxes   — colour-coded by vehicle class.
    3. Labels           — ``#<tid> <class> <conf>`` text above each box.
    4. Traffic-light pill — coloured circle + text in top-left corner.
    5. Violation flashes — thick red rectangle + violation-type text.
    6. OSD bar          — semi-transparent bottom bar with frame FPS,
       frame counter, and per-violation-type counts.
    """

    _CLASS_COLOURS: Dict[int, Tuple[int, int, int]] = {
        CLASS_CAR:        (50,  205, 50),
        CLASS_MOTORCYCLE: (255, 165, 0),
        CLASS_BUS:        (100, 200, 255),
        CLASS_TRUCK:      (200, 100, 255),
        CLASS_PERSON:     (255, 255, 0),
        CLASS_BICYCLE:    (200, 255, 200),
    }
    _DEFAULT_BOX_COLOUR: Tuple[int, int, int] = (200, 200, 200)

    def __init__(self) -> None:
        self._box_annotator   = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(
            text_thickness=1, text_scale=0.45, text_padding=3
        )
        self._trace_annotator = sv.TraceAnnotator(
            thickness=1, trace_length=45
        )
        self._tl_colours: Dict[TrafficLightState, Tuple[int, int, int]] = {
            TrafficLightState.RED:     (0,   0,   255),
            TrafficLightState.YELLOW:  (0,   215, 255),
            TrafficLightState.GREEN:   (0,   200, 0),
            TrafficLightState.UNKNOWN: (100, 100, 100),
        }

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        violations: List[ViolationEvent],
        traffic_light: TrafficLightState,
        fps: float = 0.0,
        frame_index: int = 0,
        violation_counts: Optional[Dict[str, int]] = None,
    ) -> np.ndarray:
        out = frame.copy()
        fh, fw = out.shape[:2]

        # ── Layer 1: motion traces ────────────────────────────────────
        out = self._trace_annotator.annotate(scene=out, detections=detections)

        # ── Layer 2 & 3: boxes + labels ──────────────────────────────
        labels = self._build_labels(detections)
        out = self._box_annotator.annotate(scene=out, detections=detections)
        out = self._label_annotator.annotate(
            scene=out, detections=detections, labels=labels
        )

        # ── Layer 4: traffic light pill ───────────────────────────────
        tl_col = self._tl_colours[traffic_light]
        cv2.circle(out, (32, 32), 20, tl_col, -1)
        cv2.circle(out, (32, 32), 20, (255, 255, 255), 1)  # white ring
        cv2.putText(
            out, traffic_light.value.upper(),
            (58, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, tl_col, 2,
        )

        # ── Layer 5: violation flash rectangles ───────────────────────
        for v in violations:
            vx1, vy1, vx2, vy2 = (int(c) for c in v.bbox_xyxy)
            cv2.rectangle(out, (vx1, vy1), (vx2, vy2), (0, 0, 255), 3)
            # Semi-transparent label background
            lbl   = v.violation_type.replace("_", " ")
            (tw, th), _ = cv2.getTextSize(
                lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )
            ly = max(vy1 - 6, th + 4)
            cv2.rectangle(
                out, (vx1, ly - th - 3), (vx1 + tw + 4, ly + 2),
                (0, 0, 0), -1
            )
            cv2.putText(
                out, lbl, (vx1 + 2, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
            )

        # ── Layer 6: OSD bottom bar ───────────────────────────────────
        self._draw_osd(out, fw, fh, fps, frame_index, violation_counts or {})

        return out

    def _draw_osd(
        self,
        img: np.ndarray,
        fw: int, fh: int,
        fps: float,
        frame_index: int,
        vcounts: Dict[str, int],
    ) -> None:
        bar_h    = 22
        bar_top  = fh - bar_h
        overlay  = img[bar_top:, :].copy()
        cv2.rectangle(overlay, (0, 0), (fw, bar_h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.55, img[bar_top:, :], 0.45, 0,
                        img[bar_top:, :])

        txt = (
            f"FPS:{fps:5.1f}  Frame:{frame_index:6d}  "
            + "  ".join(
                f"{k.replace('_NONCOMPLIANCE','').replace('_VIOLATION','').replace('_DRIVING','')[:6]}:{v}"
                for k, v in vcounts.items() if v > 0
            )
        )
        cv2.putText(
            img, txt, (6, fh - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1,
        )

    @staticmethod
    def _build_labels(dets: sv.Detections) -> List[str]:
        if dets.class_id is None:
            return ["" for _ in range(len(dets))]
        labels: List[str] = []
        for i in range(len(dets)):
            cls = int(dets.class_id[i])
            cname = COCO_NAMES.get(cls, str(cls))
            conf  = f"{dets.confidence[i]:.2f}" if dets.confidence is not None else "?"
            tid   = int(dets.tracker_id[i]) if dets.tracker_id is not None else -1
            labels.append(f"#{tid} {cname} {conf}")
        return labels


# ═══════════════════════════════════════════════════════════════════════════
#  §7  MAIN PIPELINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════

class TrafficEnforcementPipeline:
    """Top-level orchestrator.

    Hotpath per frame (``_frame_callback``)
    ----------------------------------------
    ① YOLO11m inference on full frame (GPU).
    ② Oracle reads traffic-light state from raw detections (pre-track).
    ③ ByteTrack updates tracker state; static objects stripped here.
    ④ Each ``ViolationAnalyzer.analyze()`` called in sequence.
    ⑤ Events → JSONL logger + evidence image queue.
    ⑥ Annotation overlay composited and returned to ``sv.process_video``.

    Performance notes
    -----------------
    * ``verbose=False`` suppresses per-frame Ultralytics console output.
    * Secondary model calls are gated by ``_already_flagged`` so GPU
      time is not wasted re-classifying known violators.
    * Evidence image saves are fully async (ThreadedImageSaver daemon).
    * Live preview via ``cv2.imshow`` is optional (``--live-preview``).
    """

    def __init__(
        self,
        primary_model_path: str,
        camera_cfg: CameraConfig,
        output_video_path: str,
        log_dir: str          = "./logs",
        evidence_dir: str     = "./evidence",
        helmet_model_path:   Optional[str] = None,
        seatbelt_model_path: Optional[str] = None,
        live_preview: bool    = False,
    ) -> None:
        self._cfg         = camera_cfg
        self._out_path    = output_video_path
        self._preview     = live_preview

        # ── Primary YOLO11m ───────────────────────────────────────────
        self._model = YOLO(primary_model_path)
        # Warm-up pass: allocates CUDA memory and JIT-compiles kernels
        # so the first real frame is not penalised.
        _dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self._model(_dummy, verbose=False, device=camera_cfg.device)

        # ── ByteTrack ─────────────────────────────────────────────────
        self._tracker = sv.ByteTrack(
            track_activation_threshold = DEFAULT_CONF_THRESHOLD,
            lost_track_buffer          = 30,
            minimum_matching_threshold = 0.8,
            frame_rate                 = 30,
        )

        # ── Traffic Light Oracle ──────────────────────────────────────
        self._tl_oracle = TrafficLightOracle()

        # ── Violation analyzers (ordered: cheapest-first) ─────────────
        self._analyzers: List[ViolationAnalyzer] = []
        if helmet_model_path:
            self._analyzers.append(
                HelmetAnalyzer(helmet_model_path, camera_cfg.device)
            )
        if seatbelt_model_path:
            self._analyzers.append(
                SeatbeltAnalyzer(seatbelt_model_path, camera_cfg.device)
            )
        self._analyzers.extend([
            TripleRidingAnalyzer(),    # pure numpy — zero GPU
            WrongSideAnalyzer(),       # pure numpy — zero GPU
            StopLineAnalyzer(),        # sv.PolygonZone — CPU
            RedLightAnalyzer(),        # sv.LineZone — CPU
            IllegalParkingAnalyzer(),  # sv.PolygonZone — CPU
        ])

        # ── I/O sinks ─────────────────────────────────────────────────
        self._logger  = StructuredJSONLogger(log_dir, camera_cfg.camera_id)
        self._saver   = ThreadedImageSaver(evidence_dir)
        self._overlay = AnnotationOverlay()

        # ── Session counters ──────────────────────────────────────────
        self._frame_count: int = 0
        self._vcounts: Dict[str, int] = {v.value: 0 for v in ViolationType}

        # ── FPS tracker ───────────────────────────────────────────────
        self._fps_deque: Deque[float] = collections.deque(maxlen=30)
        self._t_last: float = time.perf_counter()

    # ── Public API ────────────────────────────────────────────────────

    def run(self) -> None:
        """Process the source video end-to-end via ``sv.process_video``."""
        Path(self._out_path).parent.mkdir(parents=True, exist_ok=True)
        sv.process_video(
            source_path=self._cfg.source_path,
            target_path=self._out_path,
            callback=self._frame_callback,
        )
        self._saver.shutdown()
        if self._preview:
            cv2.destroyAllWindows()
        self._print_summary()

    # ── Per-frame hotpath ─────────────────────────────────────────────

    def _frame_callback(self, frame: np.ndarray, index: int) -> np.ndarray:
        """Registered with ``sv.process_video`` — called once per frame.

        Returns the annotated BGR frame to be written to the output file.
        """
        self._frame_count = index
        fh, fw = frame.shape[:2]

        # ① Primary inference ─────────────────────────────────────────
        results      = self._model(
            frame,
            conf    = DEFAULT_CONF_THRESHOLD,
            iou     = DEFAULT_IOU_THRESHOLD,
            verbose = False,
            device  = self._cfg.device,
        )[0]
        raw_dets = sv.Detections.from_ultralytics(results)

        # ② Traffic light state (must use raw_dets — before ByteTrack
        #   strips non-moving objects such as traffic lights)
        tl_state = self._tl_oracle.infer_state(frame, raw_dets)

        # ③ ByteTrack update
        tracked = self._tracker.update_with_detections(raw_dets)

        # ④ Violation analysis
        all_events: List[ViolationEvent] = []
        for analyzer in self._analyzers:
            all_events.extend(analyzer.analyze(
                frame         = frame,
                frame_index   = index,
                detections    = tracked,
                traffic_light = tl_state,
                camera_cfg    = self._cfg,
            ))

        # 4.5 Prune stale tracker state (Garbage Collection)
        active_tids = set(tracked.tracker_id.tolist()) if tracked.tracker_id is not None else set()
        for analyzer in self._analyzers:
            analyzer.prune(active_tids)

        # ⑤ Emit to sinks
        for ev in all_events:
            self._logger.log_event(ev)
            self._vcounts[ev.violation_type] = (
                self._vcounts.get(ev.violation_type, 0) + 1
            )
            x1 = max(0,  int(ev.bbox_xyxy[0]))
            y1 = max(0,  int(ev.bbox_xyxy[1]))
            x2 = min(fw, int(ev.bbox_xyxy[2]))
            y2 = min(fh, int(ev.bbox_xyxy[3]))
            crop = frame[y1:y2, x1:x2]
            self._saver.enqueue(ev, frame, crop if crop.size > 0 else None)

        # ── FPS calculation ───────────────────────────────────────────
        now   = time.perf_counter()
        dt    = now - self._t_last
        self._t_last = now
        self._fps_deque.append(1.0 / dt if dt > 0 else 0.0)
        fps   = float(np.mean(self._fps_deque))

        # ⑥ Annotate
        annotated = self._overlay.draw(
            frame,
            tracked,
            all_events,
            tl_state,
            fps           = fps,
            frame_index   = index,
            violation_counts = self._vcounts,
        )

        # ── Optional live preview ─────────────────────────────────────
        if self._preview:
            cv2.imshow(f"Enforcement — {self._cfg.camera_id}", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                self._preview = False  # disable further preview

        return annotated

    def _print_summary(self) -> None:
        sep = "═" * 64
        print(f"\n{sep}")
        print("  ENFORCEMENT SESSION SUMMARY")
        print(sep)
        print(f"  Camera   : {self._cfg.camera_id}")
        print(f"  Source   : {self._cfg.source_path}")
        print(f"  Output   : {self._out_path}")
        print(f"  Frames   : {self._frame_count}")
        print(f"  Avg FPS  : {np.mean(self._fps_deque):.1f}")
        print("  " + "─" * 60)
        total = 0
        for vtype, count in self._vcounts.items():
            marker = " ← !" if count else ""
            print(f"  {vtype:<30s}: {count:4d}{marker}")
            total += count
        print("  " + "─" * 60)
        print(f"  TOTAL VIOLATIONS: {total}")
        print(f"{sep}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  §8  CONFIGURATION LOADER
# ═══════════════════════════════════════════════════════════════════════════

def load_camera_config(config_path: str) -> CameraConfig:
    """Parse a JSON file into an immutable ``CameraConfig``.

    Expected JSON schema::

        {
            "camera_id":   "CAM_INT_01",
            "source_path": "./videos/intersection_01.mp4",
            "resolution":  [1920, 1080],
            "device":      "cuda",

            "stop_line_polygon":               [[350,680],[1570,680],[1570,720],[350,720]],
            "intersection_entry_line_start":   [0, 780],
            "intersection_entry_line_end":     [1920, 780],
            "legal_flow_vector":               [1.0, 0.15],
            "no_parking_polygon":              [[50,400],[350,400],[350,650],[50,650]],

            "windshield_top_frac":    0.0,
            "windshield_bottom_frac": 0.40,
            "windshield_left_frac":   0.15,
            "windshield_right_frac":  0.85
        }
    """
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = json.load(fh)

    return CameraConfig(
        camera_id   = raw["camera_id"],
        source_path = raw["source_path"],
        resolution  = tuple(raw["resolution"]),
        device      = raw.get("device", "cuda"),
        stop_line_polygon = np.array(
            raw["stop_line_polygon"], dtype=np.int32
        ),
        intersection_entry_line_start = sv.Point(
            *raw["intersection_entry_line_start"]
        ),
        intersection_entry_line_end = sv.Point(
            *raw["intersection_entry_line_end"]
        ),
        legal_flow_vector = np.array(
            raw["legal_flow_vector"], dtype=np.float64
        ),
        no_parking_polygon = np.array(
            raw["no_parking_polygon"], dtype=np.int32
        ),
        windshield_top_frac    = float(raw.get("windshield_top_frac",    0.0)),
        windshield_bottom_frac = float(raw.get("windshield_bottom_frac", 0.40)),
        windshield_left_frac   = float(raw.get("windshield_left_frac",   0.15)),
        windshield_right_frac  = float(raw.get("windshield_right_frac",  0.85)),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  §9  CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog        = "traffic_enforcement",
        description = "Edge-computing traffic enforcement — Phase 2",
        formatter_class = argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",         required=True, metavar="JSON",
        help="Path to camera calibration JSON config."
    )
    p.add_argument(
        "--model",          default="yolo11m.pt", metavar="PT",
        help="Primary YOLO11m weights path."
    )
    p.add_argument(
        "--helmet-model",   default=None, metavar="PT",
        help="Helmet classifier weights (YOLO11n).  Omit to disable."
    )
    p.add_argument(
        "--seatbelt-model", default=None, metavar="PT",
        help="Seatbelt classifier weights (YOLO11n).  Omit to disable."
    )
    p.add_argument(
        "--output",         default="./output/enforced.mp4", metavar="MP4",
        help="Output annotated video path."
    )
    p.add_argument(
        "--log-dir",        default="./logs", metavar="DIR",
        help="Directory for structured JSONL violation logs."
    )
    p.add_argument(
        "--evidence-dir",   default="./evidence", metavar="DIR",
        help="Root directory for JPEG evidence images."
    )
    p.add_argument(
        "--live-preview",   action="store_true",
        help="Show annotated video in an OpenCV window (press Q to close)."
    )
    return p


def main() -> None:
    args       = _build_arg_parser().parse_args()
    camera_cfg = load_camera_config(args.config)

    pipeline = TrafficEnforcementPipeline(
        primary_model_path  = args.model,
        camera_cfg          = camera_cfg,
        output_video_path   = args.output,
        log_dir             = args.log_dir,
        evidence_dir        = args.evidence_dir,
        helmet_model_path   = args.helmet_model,
        seatbelt_model_path = args.seatbelt_model,
        live_preview        = args.live_preview,
    )

    print(f"\n{'═'*64}")
    print(f"  Traffic Enforcement — Phase 2   [{camera_cfg.camera_id}]")
    print(f"{'═'*64}")
    print(f"  Primary model : {args.model}")
    print(f"  Helmet model  : {args.helmet_model or 'disabled'}")
    print(f"  Seatbelt model: {args.seatbelt_model or 'disabled'}")
    print(f"  Device        : {camera_cfg.device}")
    print(f"  Source        : {camera_cfg.source_path}")
    print(f"  Output        : {args.output}")
    print(f"  Analyzers     : {len(pipeline._analyzers)}")
    print(f"{'═'*64}\n")

    pipeline.run()


if __name__ == "__main__":
    main()
