"""
traffic_enforcement_skeleton.py
===============================
Edge-computing traffic enforcement system — production skeleton.

Hardware target  : NVIDIA RTX 4050 Laptop GPU
Primary model    : YOLO11m (vehicles + persons) via ultralytics
Tracking         : ByteTrack via supervision
Secondary logic  : Cascaded ROI crops for micro-attribute classification
Violations       : 7 types (see ViolationType enum)

Architecture
------------
Frame → YOLO11m → sv.Detections → ByteTrack → ZoneRouter
    → ViolationAnalyzers (one per rule)
        → EventBus → JSONLogger + ThreadedImageSaver

Author : Principal AI Systems Engineer
Date   : 2026-06-20
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    Generator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════════
#  §0  CONSTANTS & ENUMS
# ═══════════════════════════════════════════════════════════════════════

# ── COCO-mapped class IDs used by the primary YOLO11m model ──────────
CLASS_PERSON: Final[int] = 0
CLASS_BICYCLE: Final[int] = 1
CLASS_CAR: Final[int] = 2
CLASS_MOTORCYCLE: Final[int] = 3
CLASS_BUS: Final[int] = 5
CLASS_TRUCK: Final[int] = 7
CLASS_TRAFFIC_LIGHT: Final[int] = 9

VEHICLE_CLASS_IDS: Final[Set[int]] = {
    CLASS_CAR, CLASS_MOTORCYCLE, CLASS_BUS, CLASS_TRUCK,
}
FOUR_WHEELER_IDS: Final[Set[int]] = {CLASS_CAR, CLASS_BUS, CLASS_TRUCK}
TWO_WHEELER_IDS: Final[Set[int]] = {CLASS_MOTORCYCLE, CLASS_BICYCLE}

# ── Secondary micro-attribute class IDs (custom-trained models) ──────
HELMET_CLASS: Final[int] = 0
NO_HELMET_CLASS: Final[int] = 1
SEATBELT_CLASS: Final[int] = 0
NO_SEATBELT_CLASS: Final[int] = 1

# ── Thresholds ───────────────────────────────────────────────────────
DEFAULT_CONF_THRESHOLD: Final[float] = 0.35
HELMET_CONF_THRESHOLD: Final[float] = 0.40
SEATBELT_CONF_THRESHOLD: Final[float] = 0.40
TRIPLE_RIDE_MIN_PERSONS: Final[int] = 3
ILLEGAL_PARKING_DWELL_FRAMES: Final[int] = 300   # ~10 s @ 30 fps
WRONG_SIDE_COSINE_THRESHOLD: Final[float] = -0.5  # cos(120°) ≈ negative


class ViolationType(Enum):
    """Canonical violation identifiers for logging and downstream DB."""
    HELMET_NONCOMPLIANCE = auto()
    SEATBELT_NONCOMPLIANCE = auto()
    TRIPLE_RIDING = auto()
    WRONG_SIDE_DRIVING = auto()
    STOP_LINE_VIOLATION = auto()
    RED_LIGHT_VIOLATION = auto()
    ILLEGAL_PARKING = auto()


# ═══════════════════════════════════════════════════════════════════════
#  §1  DATA CONTRACTS
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Immutable per-camera spatial calibration bundle.

    All polygon/line coordinates are in **pixel space** of the source
    video resolution.  They must be set at deploy time via a JSON config
    or a calibration GUI.
    """
    camera_id: str
    source_path: str
    resolution: Tuple[int, int]                # (width, height)
    # ── Zone geometries ──────────────────────────────────────────────
    stop_line_polygon: np.ndarray              # shape (N, 2) int32
    intersection_entry_line_start: sv.Point    # sv.Point(x, y)
    intersection_entry_line_end: sv.Point
    # ── Wrong-side reference vector ──────────────────────────────────
    #    Points FROM camera-left → camera-right in the *legal* flow
    legal_flow_vector: np.ndarray              # shape (2,) float64
    # ── Illegal parking zone ─────────────────────────────────────────
    no_parking_polygon: np.ndarray             # shape (M, 2) int32
    # ── Windshield ROI helper (fraction of bbox) ─────────────────────
    windshield_top_frac: float = 0.0           # top 0 %
    windshield_bottom_frac: float = 0.40       # → bottom 40 %
    windshield_left_frac: float = 0.15
    windshield_right_frac: float = 0.85


@dataclass(slots=True)
class ViolationEvent:
    """Single violation record emitted by any analyzer."""
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    camera_id: str = ""
    frame_index: int = 0
    violation_type: str = ""
    tracker_id: int = -1
    vehicle_class_id: int = -1
    confidence: float = 0.0
    bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


# ═══════════════════════════════════════════════════════════════════════
#  §2  STRUCTURED JSON LOGGER
# ═══════════════════════════════════════════════════════════════════════

class StructuredJSONLogger:
    """Appends one JSON line per violation event to a rotating log file.

    Thread-safe: a single Lock guards all writes so that the
    ThreadedImageSaver and the main loop can both log concurrently.
    """

    def __init__(self, log_dir: str, camera_id: str) -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        date_tag = datetime.now().strftime("%Y%m%d")
        self._log_path = self._log_dir / f"violations_{camera_id}_{date_tag}.jsonl"
        self._lock = threading.Lock()

        # Also wire into stdlib logging for console / syslog visibility
        self._logger = logging.getLogger(f"enforcement.{camera_id}")
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] %(name)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S",
                )
            )
            self._logger.addHandler(handler)

    def log_event(self, event: ViolationEvent) -> None:
        """Append a ViolationEvent as a single JSON line."""
        line = event.to_json() + "\n"
        with self._lock:
            with open(self._log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        self._logger.info(
            "VIOLATION  %s  tracker=%d  conf=%.2f",
            event.violation_type,
            event.tracker_id,
            event.confidence,
        )


# ═══════════════════════════════════════════════════════════════════════
#  §3  MULTI-THREADED IMAGE SAVER
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class _SaveJob:
    """Internal: payload pushed onto the saver queue."""
    event: ViolationEvent
    frame: np.ndarray       # full-res annotated frame (BGR)
    crop: np.ndarray | None  # optional zoomed crop


class ThreadedImageSaver:
    """Drain a queue of (event, frame, crop) on a background daemon thread.

    This decouples I/O-bound JPEG writes from the latency-sensitive
    inference loop, preventing frame drops under high violation rates.
    """

    def __init__(
        self,
        output_dir: str,
        max_queue_size: int = 256,
        jpeg_quality: int = 92,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[_SaveJob | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._jpeg_quality = jpeg_quality
        self._thread = threading.Thread(
            target=self._drain_loop, daemon=True, name="img-saver"
        )
        self._thread.start()

    # ── Public API ───────────────────────────────────────────────────
    def enqueue(
        self,
        event: ViolationEvent,
        frame: np.ndarray,
        crop: np.ndarray | None = None,
    ) -> None:
        """Non-blocking enqueue; silently drops if queue is full."""
        try:
            self._queue.put_nowait(_SaveJob(event=event, frame=frame, crop=crop))
        except queue.Full:
            pass  # back-pressure: drop rather than block inference

    def shutdown(self) -> None:
        """Signal the drain thread to finish remaining jobs and exit."""
        self._queue.put(None)  # sentinel
        self._thread.join(timeout=10.0)

    # ── Internal ─────────────────────────────────────────────────────
    def _drain_loop(self) -> None:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        while True:
            job = self._queue.get()
            if job is None:
                break
            sub = self._output_dir / job.event.violation_type
            sub.mkdir(parents=True, exist_ok=True)
            stem = f"{job.event.event_id}_{job.event.tracker_id}"
            cv2.imwrite(
                str(sub / f"{stem}_full.jpg"), job.frame, encode_params
            )
            if job.crop is not None:
                cv2.imwrite(
                    str(sub / f"{stem}_crop.jpg"), job.crop, encode_params
                )


# ═══════════════════════════════════════════════════════════════════════
#  §4  TRAFFIC LIGHT STATE ORACLE
# ═══════════════════════════════════════════════════════════════════════

class TrafficLightState(Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


class TrafficLightOracle:
    """Determines the current traffic-light phase from detected crops.

    Strategy
    --------
    1.  Filter primary detections for class == TRAFFIC_LIGHT.
    2.  Crop the largest traffic-light bbox from the frame.
    3.  Convert crop to HSV; measure the dominant hue band in the
        top-third (red), middle-third (yellow), bottom-third (green).
    4.  Return the band with highest saturation × value product.

    This is a *heuristic* placeholder.  In production, swap with a
    dedicated traffic-light classifier (e.g., fine-tuned YOLO11n-cls).
    """

    # HSV ranges (OpenCV convention: H 0-179, S 0-255, V 0-255)
    _RED_LOWER_1 = np.array([0, 100, 100], dtype=np.uint8)
    _RED_UPPER_1 = np.array([10, 255, 255], dtype=np.uint8)
    _RED_LOWER_2 = np.array([160, 100, 100], dtype=np.uint8)
    _RED_UPPER_2 = np.array([179, 255, 255], dtype=np.uint8)
    _YELLOW_LOWER = np.array([15, 100, 100], dtype=np.uint8)
    _YELLOW_UPPER = np.array([35, 255, 255], dtype=np.uint8)
    _GREEN_LOWER = np.array([40, 80, 80], dtype=np.uint8)
    _GREEN_UPPER = np.array([90, 255, 255], dtype=np.uint8)

    def infer_state(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
    ) -> TrafficLightState:
        """Return the dominant traffic-light colour visible in *frame*."""
        tl_mask = detections.class_id == CLASS_TRAFFIC_LIGHT
        tl_dets = detections[tl_mask]
        if len(tl_dets) == 0:
            return TrafficLightState.UNKNOWN

        # Pick the largest traffic-light box by area
        areas = (tl_dets.xyxy[:, 2] - tl_dets.xyxy[:, 0]) * (
            tl_dets.xyxy[:, 3] - tl_dets.xyxy[:, 1]
        )
        idx = int(np.argmax(areas))
        x1, y1, x2, y2 = tl_dets.xyxy[idx].astype(int)
        crop = frame[max(y1, 0): max(y2, 1), max(x1, 0): max(x2, 1)]
        if crop.size == 0:
            return TrafficLightState.UNKNOWN

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        scores: Dict[TrafficLightState, float] = {}

        red_mask = cv2.inRange(hsv, self._RED_LOWER_1, self._RED_UPPER_1) | \
                   cv2.inRange(hsv, self._RED_LOWER_2, self._RED_UPPER_2)
        scores[TrafficLightState.RED] = float(np.sum(red_mask))

        yellow_mask = cv2.inRange(hsv, self._YELLOW_LOWER, self._YELLOW_UPPER)
        scores[TrafficLightState.YELLOW] = float(np.sum(yellow_mask))

        green_mask = cv2.inRange(hsv, self._GREEN_LOWER, self._GREEN_UPPER)
        scores[TrafficLightState.GREEN] = float(np.sum(green_mask))

        best = max(scores, key=lambda s: scores[s])
        if scores[best] < 50.0:  # no dominant colour → unknown
            return TrafficLightState.UNKNOWN
        return best


# ═══════════════════════════════════════════════════════════════════════
#  §5  ABSTRACT VIOLATION ANALYZER + CONCRETE IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════

class ViolationAnalyzer(ABC):
    """Base class for every violation rule.

    Subclasses implement `analyze()` which receives the *full*
    detections, the frame, and shared context, and returns zero or more
    ViolationEvents.  The pipeline calls each analyzer once per frame.
    """

    @abstractmethod
    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        ...


# ─────────────────────────────────────────────────────────────────────
#  5-A  Helmet Non-compliance
# ─────────────────────────────────────────────────────────────────────

class HelmetAnalyzer(ViolationAnalyzer):
    """Motorcycle crop → run helmet classifier → flag NO_HELMET.

    Spatial assumption
    ------------------
    • Person centres that fall within a motorcycle's expanded bounding
      box (1.15× height) are considered *riders* of that motorcycle.
    • The *topmost* rider crop (head region = top 35 % of person bbox)
      is fed to the secondary helmet model.
    """

    def __init__(self, helmet_model_path: str) -> None:
        self._model = YOLO(helmet_model_path)
        self._already_flagged: Set[int] = set()  # tracker_ids

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: sv.Detections,
        traffic_light: TrafficLightState,
        camera_cfg: CameraConfig,
    ) -> List[ViolationEvent]:
        events: List[ViolationEvent] = []

        moto_mask = np.isin(detections.class_id, list(TWO_WHEELER_IDS))
        person_mask = detections.class_id == CLASS_PERSON

        moto_dets = detections[moto_mask]
        person_dets = detections[person_mask]

        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        # Person centres: shape (P, 2)
        person_cx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) / 2
        person_cy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) / 2

        for m_idx in range(len(moto_dets)):
            tid = (
                int(moto_dets.tracker_id[m_idx])
                if moto_dets.tracker_id is not None
                else -1
            )
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            # Expand vertically to catch riders above saddle
            m_height = my2 - my1
            expanded_top = my1 - 0.15 * m_height

            # Find persons whose centre lies inside expanded moto box
            inside = (
                (person_cx >= mx1)
                & (person_cx <= mx2)
                & (person_cy >= expanded_top)
                & (person_cy <= my2)
            )
            rider_indices = np.where(inside)[0]
            if len(rider_indices) == 0:
                continue

            # Take the topmost rider (smallest y1) for head crop
            top_idx = rider_indices[
                int(np.argmin(person_dets.xyxy[rider_indices, 1]))
            ]
            px1, py1, px2, py2 = person_dets.xyxy[top_idx].astype(int)
            head_bottom = int(py1 + 0.35 * (py2 - py1))
            head_crop = frame[
                max(py1, 0): max(head_bottom, 1),
                max(px1, 0): max(px2, 1),
            ]
            if head_crop.size == 0:
                continue

            # Run secondary helmet classifier
            results = self._model(head_crop, verbose=False)[0]
            sec_dets = sv.Detections.from_ultralytics(results)

            no_helmet_mask = (
                (sec_dets.class_id == NO_HELMET_CLASS)
                & (sec_dets.confidence >= HELMET_CONF_THRESHOLD)
            )
            if np.any(no_helmet_mask):
                best_conf = float(np.max(sec_dets.confidence[no_helmet_mask]))
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=camera_cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.HELMET_NONCOMPLIANCE.name,
                        tracker_id=tid,
                        vehicle_class_id=int(moto_dets.class_id[m_idx]),
                        confidence=best_conf,
                        bbox_xyxy=tuple(moto_dets.xyxy[m_idx].tolist()),
                        extra={"rider_count": int(len(rider_indices))},
                    )
                )
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-B  Seatbelt Non-compliance
# ─────────────────────────────────────────────────────────────────────

class SeatbeltAnalyzer(ViolationAnalyzer):
    """Car/Truck → extract windshield ROI → run seatbelt classifier.

    Spatial assumption
    ------------------
    • Windshield ROI = fractional sub-rect of the vehicle bounding box,
      governed by `CameraConfig.windshield_*_frac` parameters.
    • Only the *driver-side* crop is analysed (left 50 % of windshield
      ROI for LHD traffic; configurable).
    """

    def __init__(self, seatbelt_model_path: str) -> None:
        self._model = YOLO(seatbelt_model_path)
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

        four_w_mask = np.isin(detections.class_id, list(FOUR_WHEELER_IDS))
        car_dets = detections[four_w_mask]
        if len(car_dets) == 0:
            return events

        cfg = camera_cfg
        for c_idx in range(len(car_dets)):
            tid = (
                int(car_dets.tracker_id[c_idx])
                if car_dets.tracker_id is not None
                else -1
            )
            if tid in self._already_flagged:
                continue

            x1, y1, x2, y2 = car_dets.xyxy[c_idx].astype(int)
            w, h = x2 - x1, y2 - y1

            # Windshield sub-crop
            ws_x1 = x1 + int(cfg.windshield_left_frac * w)
            ws_x2 = x1 + int(cfg.windshield_right_frac * w)
            ws_y1 = y1 + int(cfg.windshield_top_frac * h)
            ws_y2 = y1 + int(cfg.windshield_bottom_frac * h)

            ws_crop = frame[
                max(ws_y1, 0): max(ws_y2, 1),
                max(ws_x1, 0): max(ws_x2, 1),
            ]
            if ws_crop.size == 0:
                continue

            results = self._model(ws_crop, verbose=False)[0]
            sec_dets = sv.Detections.from_ultralytics(results)

            no_belt_mask = (
                (sec_dets.class_id == NO_SEATBELT_CLASS)
                & (sec_dets.confidence >= SEATBELT_CONF_THRESHOLD)
            )
            if np.any(no_belt_mask):
                best_conf = float(np.max(sec_dets.confidence[no_belt_mask]))
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.SEATBELT_NONCOMPLIANCE.name,
                        tracker_id=tid,
                        vehicle_class_id=int(car_dets.class_id[c_idx]),
                        confidence=best_conf,
                        bbox_xyxy=tuple(car_dets.xyxy[c_idx].tolist()),
                    )
                )
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-C  Triple Riding
# ─────────────────────────────────────────────────────────────────────

class TripleRidingAnalyzer(ViolationAnalyzer):
    """Count person-centres inside each motorcycle tracker's bbox.

    Spatial assumption
    ------------------
    • A person whose bbox centroid falls within the motorcycle's
      vertically-expanded bbox (1.20× original height upward) is
      counted as a rider.
    • If rider_count ≥ TRIPLE_RIDE_MIN_PERSONS → violation.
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

        moto_mask = detections.class_id == CLASS_MOTORCYCLE
        person_mask = detections.class_id == CLASS_PERSON

        moto_dets = detections[moto_mask]
        person_dets = detections[person_mask]
        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        person_cx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) / 2
        person_cy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) / 2

        for m_idx in range(len(moto_dets)):
            tid = (
                int(moto_dets.tracker_id[m_idx])
                if moto_dets.tracker_id is not None
                else -1
            )
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            m_height = my2 - my1
            expanded_top = my1 - 0.20 * m_height

            inside = (
                (person_cx >= mx1)
                & (person_cx <= mx2)
                & (person_cy >= expanded_top)
                & (person_cy <= my2)
            )
            rider_count = int(np.sum(inside))

            if rider_count >= TRIPLE_RIDE_MIN_PERSONS:
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=camera_cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.TRIPLE_RIDING.name,
                        tracker_id=tid,
                        vehicle_class_id=CLASS_MOTORCYCLE,
                        confidence=1.0,  # deterministic count
                        bbox_xyxy=tuple(moto_dets.xyxy[m_idx].tolist()),
                        extra={"rider_count": rider_count},
                    )
                )
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-D  Wrong-Side Driving
# ─────────────────────────────────────────────────────────────────────

class WrongSideAnalyzer(ViolationAnalyzer):
    """Vector-cosine comparison against the legal flow direction.

    Spatial assumption
    ------------------
    • For each tracked vehicle we maintain a velocity vector computed
      as (current_centre − previous_centre).
    • The dot product with `camera_cfg.legal_flow_vector` yields cos θ.
    • If cos θ ≤ WRONG_SIDE_COSINE_THRESHOLD (≈ −0.5 → angle > 120°),
      the vehicle is travelling *against* the legal flow.
    • A minimum displacement of 15 px between frames avoids noise from
      stationary or jittering detections.
    """

    _MIN_DISPLACEMENT_PX: Final[float] = 15.0

    def __init__(self) -> None:
        # tracker_id → (last_cx, last_cy)
        self._prev_centres: Dict[int, Tuple[float, float]] = {}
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

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0 or veh_dets.tracker_id is None:
            return events

        legal_vec = camera_cfg.legal_flow_vector.astype(np.float64)
        legal_norm = np.linalg.norm(legal_vec)
        if legal_norm < 1e-6:
            return events
        legal_unit = legal_vec / legal_norm

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            cx = float((veh_dets.xyxy[v_idx, 0] + veh_dets.xyxy[v_idx, 2]) / 2)
            cy = float((veh_dets.xyxy[v_idx, 1] + veh_dets.xyxy[v_idx, 3]) / 2)

            if tid in self._prev_centres:
                px, py = self._prev_centres[tid]
                dx, dy = cx - px, cy - py
                disp = np.hypot(dx, dy)

                if disp >= self._MIN_DISPLACEMENT_PX and tid not in self._already_flagged:
                    move_unit = np.array([dx, dy]) / disp
                    cos_theta = float(np.dot(move_unit, legal_unit))

                    if cos_theta <= WRONG_SIDE_COSINE_THRESHOLD:
                        self._already_flagged.add(tid)
                        events.append(
                            ViolationEvent(
                                camera_id=camera_cfg.camera_id,
                                frame_index=frame_index,
                                violation_type=ViolationType.WRONG_SIDE_DRIVING.name,
                                tracker_id=tid,
                                vehicle_class_id=int(veh_dets.class_id[v_idx]),
                                confidence=abs(cos_theta),
                                bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                                extra={
                                    "cos_theta": round(cos_theta, 4),
                                    "displacement_px": round(disp, 1),
                                },
                            )
                        )

            self._prev_centres[tid] = (cx, cy)
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-E  Stop-Line Violation
# ─────────────────────────────────────────────────────────────────────

class StopLineAnalyzer(ViolationAnalyzer):
    """PolygonZone trigger: vehicle enters stop zone AFTER red onset.

    Spatial assumption
    ------------------
    • `stop_line_polygon` defines a narrow polygon just *behind* the
      painted stop line (on the approach side).
    • A vehicle is violating if it FIRST appears inside this polygon
      while the traffic light is RED.
    • Vehicles that were already inside the zone before red are
      excluded via `_inside_before_red`.
    """

    def __init__(self) -> None:
        self._zone: sv.PolygonZone | None = None
        self._inside_before_red: Set[int] = set()
        self._was_red: bool = False
        self._already_flagged: Set[int] = set()
        self._known_in_zone: Set[int] = set()

    def _ensure_zone(self, camera_cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(
                polygon=camera_cfg.stop_line_polygon,
            )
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
        zone = self._ensure_zone(camera_cfg)
        is_red = traffic_light == TrafficLightState.RED

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0 or veh_dets.tracker_id is None:
            self._was_red = is_red
            return events

        in_zone_mask: np.ndarray = zone.trigger(veh_dets)  # bool array
        current_in_zone: Set[int] = set()

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            if in_zone_mask[v_idx]:
                current_in_zone.add(tid)

        # Transition: not-red → red — snapshot who's already in zone
        if is_red and not self._was_red:
            self._inside_before_red = set(current_in_zone)

        if is_red:
            new_entrants = current_in_zone - self._known_in_zone - self._inside_before_red
            for tid in new_entrants:
                if tid in self._already_flagged:
                    continue
                # Find detection index for this tracker_id
                v_idx = int(np.where(veh_dets.tracker_id == tid)[0][0])
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=camera_cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.STOP_LINE_VIOLATION.name,
                        tracker_id=tid,
                        vehicle_class_id=int(veh_dets.class_id[v_idx]),
                        confidence=float(
                            veh_dets.confidence[v_idx]
                            if veh_dets.confidence is not None
                            else 1.0
                        ),
                        bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                    )
                )

        self._known_in_zone = current_in_zone
        self._was_red = is_red
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-F  Red-Light Violation
# ─────────────────────────────────────────────────────────────────────

class RedLightAnalyzer(ViolationAnalyzer):
    """LineZone crossing trigger WHILE traffic light is red.

    Spatial assumption
    ------------------
    • `intersection_entry_line_{start,end}` defines a line at the
      *entry edge* of the intersection (beyond the stop line).
    • Crossing this line *inward* while RED → violation.
    • `crossed_in` from `sv.LineZone.trigger()` indicates objects that
      moved from outside → inside relative to the line's normal.
    """

    def __init__(self) -> None:
        self._line_zone: sv.LineZone | None = None
        self._already_flagged: Set[int] = set()

    def _ensure_line_zone(self, camera_cfg: CameraConfig) -> sv.LineZone:
        if self._line_zone is None:
            self._line_zone = sv.LineZone(
                start=camera_cfg.intersection_entry_line_start,
                end=camera_cfg.intersection_entry_line_end,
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
        events: List[ViolationEvent] = []
        line_zone = self._ensure_line_zone(camera_cfg)
        is_red = traffic_light == TrafficLightState.RED

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0 or veh_dets.tracker_id is None:
            return events

        crossed_in, _crossed_out = line_zone.trigger(detections=veh_dets)

        if not is_red:
            return events

        for v_idx in range(len(veh_dets)):
            if not crossed_in[v_idx]:
                continue
            tid = int(veh_dets.tracker_id[v_idx])
            if tid in self._already_flagged:
                continue
            self._already_flagged.add(tid)
            events.append(
                ViolationEvent(
                    camera_id=camera_cfg.camera_id,
                    frame_index=frame_index,
                    violation_type=ViolationType.RED_LIGHT_VIOLATION.name,
                    tracker_id=tid,
                    vehicle_class_id=int(veh_dets.class_id[v_idx]),
                    confidence=float(
                        veh_dets.confidence[v_idx]
                        if veh_dets.confidence is not None
                        else 1.0
                    ),
                    bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                )
            )
        return events


# ─────────────────────────────────────────────────────────────────────
#  5-G  Illegal Parking
# ─────────────────────────────────────────────────────────────────────

class IllegalParkingAnalyzer(ViolationAnalyzer):
    """PolygonZone dwell-counter: vehicle stationary beyond threshold.

    Spatial assumption
    ------------------
    • `no_parking_polygon` outlines a no-stopping / no-parking zone.
    • We maintain a per-tracker frame counter that increments each
      frame the vehicle's centre remains inside the polygon AND the
      vehicle's displacement from its first-seen position is < 20 px
      (i.e., effectively stationary).
    • Counter ≥ ILLEGAL_PARKING_DWELL_FRAMES (~10 s @ 30 fps) → flag.
    """

    _STATIONARY_RADIUS_PX: Final[float] = 20.0

    def __init__(self) -> None:
        self._zone: sv.PolygonZone | None = None
        # tracker_id → (first_cx, first_cy, frame_count)
        self._dwell: Dict[int, Tuple[float, float, int]] = {}
        self._already_flagged: Set[int] = set()

    def _ensure_zone(self, camera_cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(
                polygon=camera_cfg.no_parking_polygon,
            )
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
        zone = self._ensure_zone(camera_cfg)

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0 or veh_dets.tracker_id is None:
            return events

        in_zone_mask: np.ndarray = zone.trigger(veh_dets)
        active_tids: Set[int] = set()

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            active_tids.add(tid)
            cx = float((veh_dets.xyxy[v_idx, 0] + veh_dets.xyxy[v_idx, 2]) / 2)
            cy = float((veh_dets.xyxy[v_idx, 1] + veh_dets.xyxy[v_idx, 3]) / 2)

            if not in_zone_mask[v_idx]:
                # Left the zone → reset
                self._dwell.pop(tid, None)
                continue

            if tid not in self._dwell:
                self._dwell[tid] = (cx, cy, 1)
                continue

            first_cx, first_cy, count = self._dwell[tid]
            displacement = np.hypot(cx - first_cx, cy - first_cy)

            if displacement > self._STATIONARY_RADIUS_PX:
                # Moved significantly → reset anchor
                self._dwell[tid] = (cx, cy, 1)
                continue

            count += 1
            self._dwell[tid] = (first_cx, first_cy, count)

            if count >= ILLEGAL_PARKING_DWELL_FRAMES and tid not in self._already_flagged:
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=camera_cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.ILLEGAL_PARKING.name,
                        tracker_id=tid,
                        vehicle_class_id=int(veh_dets.class_id[v_idx]),
                        confidence=1.0,
                        bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                        extra={"dwell_frames": count},
                    )
                )

        # Prune trackers that disappeared
        stale = set(self._dwell.keys()) - active_tids
        for tid in stale:
            self._dwell.pop(tid, None)

        return events


# ═══════════════════════════════════════════════════════════════════════
#  §6  ANNOTATION OVERLAY BUILDER
# ═══════════════════════════════════════════════════════════════════════

class AnnotationOverlay:
    """Composites bounding boxes, labels, zones, and violation markers
    onto the frame for the output video and live preview."""

    def __init__(self) -> None:
        self._box_annotator = sv.BoxAnnotator(
            thickness=2,
        )
        self._label_annotator = sv.LabelAnnotator(
            text_thickness=1,
            text_scale=0.5,
        )
        self._trace_annotator = sv.TraceAnnotator(
            thickness=1,
            trace_length=60,
        )

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        violations: List[ViolationEvent],
        traffic_light: TrafficLightState,
    ) -> np.ndarray:
        """Return a copy of *frame* with all overlays rendered."""
        annotated = frame.copy()

        # ── Bounding boxes + labels ──────────────────────────────────
        labels = self._build_labels(detections)
        annotated = self._box_annotator.annotate(
            scene=annotated, detections=detections
        )
        annotated = self._label_annotator.annotate(
            scene=annotated, detections=detections, labels=labels
        )
        annotated = self._trace_annotator.annotate(
            scene=annotated, detections=detections
        )

        # ── Traffic light status pill ────────────────────────────────
        colour_map = {
            TrafficLightState.RED: (0, 0, 255),
            TrafficLightState.YELLOW: (0, 255, 255),
            TrafficLightState.GREEN: (0, 255, 0),
            TrafficLightState.UNKNOWN: (128, 128, 128),
        }
        cv2.circle(annotated, (30, 30), 18, colour_map[traffic_light], -1)
        cv2.putText(
            annotated,
            traffic_light.value.upper(),
            (55, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour_map[traffic_light],
            2,
        )

        # ── Violation flash markers ──────────────────────────────────
        for v in violations:
            x1, y1, x2, y2 = [int(c) for c in v.bbox_xyxy]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                annotated,
                v.violation_type,
                (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        return annotated

    @staticmethod
    def _build_labels(detections: sv.Detections) -> List[str]:
        labels: List[str] = []
        for i in range(len(detections)):
            cls_id = int(detections.class_id[i]) if detections.class_id is not None else -1
            conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0
            tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            labels.append(f"#{tid} cls={cls_id} {conf:.2f}")
        return labels


# ═══════════════════════════════════════════════════════════════════════
#  §7  MAIN PIPELINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════

class TrafficEnforcementPipeline:
    """Top-level orchestrator wiring model → tracker → analyzers → sinks.

    Lifecycle
    ---------
    1. `__init__`  — loads models, builds zones, registers analyzers.
    2. `run()`     — calls `sv.process_video` with `self._frame_callback`.
    3. `_frame_callback` — the per-frame hotpath (must stay < 33 ms for
       30 fps real-time on RTX 4050).
    """

    def __init__(
        self,
        primary_model_path: str,
        camera_cfg: CameraConfig,
        output_video_path: str,
        log_dir: str = "./logs",
        evidence_dir: str = "./evidence",
        helmet_model_path: str | None = None,
        seatbelt_model_path: str | None = None,
    ) -> None:
        # ── Models ───────────────────────────────────────────────────
        self._primary_model = YOLO(primary_model_path)
        self._camera_cfg = camera_cfg
        self._output_video_path = output_video_path

        # ── Tracker ──────────────────────────────────────────────────
        self._tracker = sv.ByteTrack(
            track_activation_threshold=DEFAULT_CONF_THRESHOLD,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )

        # ── Traffic light oracle ─────────────────────────────────────
        self._tl_oracle = TrafficLightOracle()

        # ── Violation analyzers ──────────────────────────────────────
        self._analyzers: List[ViolationAnalyzer] = []

        if helmet_model_path is not None:
            self._analyzers.append(HelmetAnalyzer(helmet_model_path))
        if seatbelt_model_path is not None:
            self._analyzers.append(SeatbeltAnalyzer(seatbelt_model_path))

        self._analyzers.extend([
            TripleRidingAnalyzer(),
            WrongSideAnalyzer(),
            StopLineAnalyzer(),
            RedLightAnalyzer(),
            IllegalParkingAnalyzer(),
        ])

        # ── Sinks ────────────────────────────────────────────────────
        self._logger = StructuredJSONLogger(log_dir, camera_cfg.camera_id)
        self._saver = ThreadedImageSaver(evidence_dir)
        self._overlay = AnnotationOverlay()

        # ── Counters ─────────────────────────────────────────────────
        self._frame_count: int = 0
        self._violation_counts: Dict[str, int] = {
            v.name: 0 for v in ViolationType
        }

    # ── Public entry point ───────────────────────────────────────────
    def run(self) -> None:
        """Process the source video end-to-end."""
        sv.process_video(
            source_path=self._camera_cfg.source_path,
            target_path=self._output_video_path,
            callback=self._frame_callback,
        )
        self._saver.shutdown()
        self._print_summary()

    # ── Per-frame hotpath ────────────────────────────────────────────
    def _frame_callback(self, frame: np.ndarray, index: int) -> np.ndarray:
        """Called by `sv.process_video` for every frame.

        Returns
        -------
        np.ndarray
            Annotated frame (BGR) to be written to the output video.
        """
        self._frame_count = index

        # ① Primary inference
        results = self._primary_model(
            frame,
            conf=DEFAULT_CONF_THRESHOLD,
            verbose=False,
        )[0]
        raw_detections = sv.Detections.from_ultralytics(results)

        # ② Traffic light state — MUST run on raw_detections BEFORE
        #    ByteTrack, because ByteTrack strips static objects like
        #    traffic lights that never receive a tracker_id.
        tl_state = self._tl_oracle.infer_state(frame, raw_detections)

        # ③ Tracking (only trackable objects survive)
        tracked_detections = self._tracker.update_with_detections(
            raw_detections
        )

        # ④ Run all violation analyzers on tracked detections
        all_violations: List[ViolationEvent] = []
        for analyzer in self._analyzers:
            violations = analyzer.analyze(
                frame=frame,
                frame_index=index,
                detections=tracked_detections,
                traffic_light=tl_state,
                camera_cfg=self._camera_cfg,
            )
            all_violations.extend(violations)

        # ⑤ Emit events → logger + evidence saver
        f_h, f_w = frame.shape[:2]
        for event in all_violations:
            self._logger.log_event(event)
            self._violation_counts[event.violation_type] = (
                self._violation_counts.get(event.violation_type, 0) + 1
            )

            # Crop the violating vehicle for evidence (pixel-clamped)
            x1, y1, x2, y2 = [int(c) for c in event.bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(f_w, x2), min(f_h, y2)
            crop = frame[y1:y2, x1:x2]
            self._saver.enqueue(event, frame, crop if crop.size > 0 else None)

        # ⑥ Annotate and return
        annotated = self._overlay.draw(
            frame, tracked_detections, all_violations, tl_state
        )
        return annotated

    # ── Summary ──────────────────────────────────────────────────────
    def _print_summary(self) -> None:
        print("\n" + "═" * 60)
        print("  ENFORCEMENT SESSION SUMMARY")
        print("═" * 60)
        print(f"  Camera      : {self._camera_cfg.camera_id}")
        print(f"  Frames      : {self._frame_count}")
        print(f"  Source      : {self._camera_cfg.source_path}")
        print("  ─────────────────────────────────────")
        for vtype, count in self._violation_counts.items():
            print(f"  {vtype:<30s} : {count}")
        print("═" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════
#  §8  CONFIGURATION LOADER & ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

def load_camera_config(config_path: str) -> CameraConfig:
    """Load a CameraConfig from a JSON file on disk.

    Expected JSON schema::

        {
            "camera_id": "CAM_INT_01",
            "source_path": "./videos/intersection_01.mp4",
            "resolution": [1920, 1080],
            "stop_line_polygon": [[400,700],[600,700],[600,750],[400,750]],
            "intersection_entry_line_start": [0, 800],
            "intersection_entry_line_end": [1920, 800],
            "legal_flow_vector": [1.0, 0.0],
            "no_parking_polygon": [[100,500],[300,500],[300,600],[100,600]],
            "windshield_top_frac": 0.0,
            "windshield_bottom_frac": 0.40,
            "windshield_left_frac": 0.15,
            "windshield_right_frac": 0.85
        }
    """
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = json.load(fh)

    return CameraConfig(
        camera_id=raw["camera_id"],
        source_path=raw["source_path"],
        resolution=tuple(raw["resolution"]),
        stop_line_polygon=np.array(raw["stop_line_polygon"], dtype=np.int32),
        intersection_entry_line_start=sv.Point(
            *raw["intersection_entry_line_start"]
        ),
        intersection_entry_line_end=sv.Point(
            *raw["intersection_entry_line_end"]
        ),
        legal_flow_vector=np.array(raw["legal_flow_vector"], dtype=np.float64),
        no_parking_polygon=np.array(raw["no_parking_polygon"], dtype=np.int32),
        windshield_top_frac=raw.get("windshield_top_frac", 0.0),
        windshield_bottom_frac=raw.get("windshield_bottom_frac", 0.40),
        windshield_left_frac=raw.get("windshield_left_frac", 0.15),
        windshield_right_frac=raw.get("windshield_right_frac", 0.85),
    )


def main() -> None:
    """CLI entry point — wire everything together and run."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Traffic Enforcement — Edge Computing Pipeline"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to camera config JSON file",
    )
    parser.add_argument(
        "--model", type=str, default="yolo11m.pt",
        help="Path to primary YOLO11m weights",
    )
    parser.add_argument(
        "--helmet-model", type=str, default=None,
        help="Path to secondary helmet classifier weights",
    )
    parser.add_argument(
        "--seatbelt-model", type=str, default=None,
        help="Path to secondary seatbelt classifier weights",
    )
    parser.add_argument(
        "--output", type=str, default="./output/enforced.mp4",
        help="Output annotated video path",
    )
    parser.add_argument(
        "--log-dir", type=str, default="./logs",
        help="Directory for structured JSONL violation logs",
    )
    parser.add_argument(
        "--evidence-dir", type=str, default="./evidence",
        help="Directory for violation evidence images",
    )
    args = parser.parse_args()

    camera_cfg = load_camera_config(args.config)

    pipeline = TrafficEnforcementPipeline(
        primary_model_path=args.model,
        camera_cfg=camera_cfg,
        output_video_path=args.output,
        log_dir=args.log_dir,
        evidence_dir=args.evidence_dir,
        helmet_model_path=args.helmet_model,
        seatbelt_model_path=args.seatbelt_model,
    )

    print(f"[BOOT] Camera: {camera_cfg.camera_id}")
    print(f"[BOOT] Source: {camera_cfg.source_path}")
    print(f"[BOOT] Analyzers registered: {len(pipeline._analyzers)}")
    print(f"[BOOT] Starting enforcement pipeline…\n")

    pipeline.run()


if __name__ == "__main__":
    main()
