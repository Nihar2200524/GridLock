"""
traffic_enforcement_implemented.py
==================================
Edge-computing traffic enforcement system — Fully Implemented Phase 2.

Hardware target  : NVIDIA RTX 4050 Laptop GPU
Primary model    : YOLO11m (vehicles + persons) via ultralytics
Tracking         : ByteTrack via supervision
Secondary logic  : Cascaded ROI crops for micro-attribute classification
Violations       : 7 types (see ViolationType enum)

Author : Senior Machine Learning Engineer (Phase 2 Implementation)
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
    Dict,
    Final,
    List,
    Optional,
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

CLASS_PERSON: Final[int] = 0
CLASS_BICYCLE: Final[int] = 1
CLASS_CAR: Final[int] = 2
CLASS_MOTORCYCLE: Final[int] = 3
CLASS_BUS: Final[int] = 5
CLASS_TRUCK: Final[int] = 7
CLASS_TRAFFIC_LIGHT: Final[int] = 9

VEHICLE_CLASS_IDS: Final[Set[int]] = {CLASS_CAR, CLASS_MOTORCYCLE, CLASS_BUS, CLASS_TRUCK}
FOUR_WHEELER_IDS: Final[Set[int]] = {CLASS_CAR, CLASS_BUS, CLASS_TRUCK}
TWO_WHEELER_IDS: Final[Set[int]] = {CLASS_MOTORCYCLE, CLASS_BICYCLE}

HELMET_CLASS: Final[int] = 0
NO_HELMET_CLASS: Final[int] = 1
SEATBELT_CLASS: Final[int] = 0
NO_SEATBELT_CLASS: Final[int] = 1

DEFAULT_CONF_THRESHOLD: Final[float] = 0.35
HELMET_CONF_THRESHOLD: Final[float] = 0.40
SEATBELT_CONF_THRESHOLD: Final[float] = 0.40
TRIPLE_RIDE_MIN_PERSONS: Final[int] = 3
ILLEGAL_PARKING_DWELL_FRAMES: Final[int] = 300   
WRONG_SIDE_COSINE_THRESHOLD: Final[float] = -0.5  


class ViolationType(Enum):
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
    camera_id: str
    source_path: str
    resolution: Tuple[int, int]                
    stop_line_polygon: np.ndarray              
    intersection_entry_line_start: sv.Point    
    intersection_entry_line_end: sv.Point
    legal_flow_vector: np.ndarray              
    no_parking_polygon: np.ndarray             
    windshield_top_frac: float = 0.0           
    windshield_bottom_frac: float = 0.40       
    windshield_left_frac: float = 0.15
    windshield_right_frac: float = 0.85


@dataclass(slots=True)
class ViolationEvent:
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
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
    def __init__(self, log_dir: str, camera_id: str) -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        date_tag = datetime.now().strftime("%Y%m%d")
        self._log_path = self._log_dir / f"violations_{camera_id}_{date_tag}.jsonl"
        self._lock = threading.Lock()

        self._logger = logging.getLogger(f"enforcement.{camera_id}")
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("[%(asctime)s] %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
            self._logger.addHandler(handler)

    def log_event(self, event: ViolationEvent) -> None:
        line = event.to_json() + "\n"
        with self._lock:
            with open(self._log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        self._logger.info("VIOLATION %s tracker=%d conf=%.2f", event.violation_type, event.tracker_id, event.confidence)


# ═══════════════════════════════════════════════════════════════════════
#  §3  MULTI-THREADED IMAGE SAVER
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class _SaveJob:
    event: ViolationEvent
    frame: np.ndarray       
    crop: np.ndarray | None 


class ThreadedImageSaver:
    def __init__(self, output_dir: str, max_queue_size: int = 256, jpeg_quality: int = 92) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[_SaveJob | None] = queue.Queue(maxsize=max_queue_size)
        self._jpeg_quality = jpeg_quality
        self._thread = threading.Thread(target=self._drain_loop, daemon=True, name="img-saver")
        self._thread.start()

    def enqueue(self, event: ViolationEvent, frame: np.ndarray, crop: np.ndarray | None = None) -> None:
        try:
            self._queue.put_nowait(_SaveJob(event=event, frame=frame, crop=crop))
        except queue.Full:
            pass  

    def shutdown(self) -> None:
        self._queue.put(None)  
        self._thread.join(timeout=10.0)

    def _drain_loop(self) -> None:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        while True:
            job = self._queue.get()
            if job is None:
                break
            sub = self._output_dir / job.event.violation_type
            sub.mkdir(parents=True, exist_ok=True)
            stem = f"{job.event.event_id}_{job.event.tracker_id}"
            cv2.imwrite(str(sub / f"{stem}_full.jpg"), job.frame, encode_params)
            if job.crop is not None:
                cv2.imwrite(str(sub / f"{stem}_crop.jpg"), job.crop, encode_params)


# ═══════════════════════════════════════════════════════════════════════
#  §4  TRAFFIC LIGHT STATE ORACLE
# ═══════════════════════════════════════════════════════════════════════

class TrafficLightState(Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


class TrafficLightOracle:
    _RED_LOWER_1 = np.array([0, 100, 100], dtype=np.uint8)
    _RED_UPPER_1 = np.array([10, 255, 255], dtype=np.uint8)
    _RED_LOWER_2 = np.array([160, 100, 100], dtype=np.uint8)
    _RED_UPPER_2 = np.array([179, 255, 255], dtype=np.uint8)
    _YELLOW_LOWER = np.array([15, 100, 100], dtype=np.uint8)
    _YELLOW_UPPER = np.array([35, 255, 255], dtype=np.uint8)
    _GREEN_LOWER = np.array([40, 80, 80], dtype=np.uint8)
    _GREEN_UPPER = np.array([90, 255, 255], dtype=np.uint8)

    def infer_state(self, frame: np.ndarray, detections: sv.Detections) -> TrafficLightState:
        if detections.class_id is None or len(detections) == 0:
            return TrafficLightState.UNKNOWN

        tl_mask = detections.class_id == CLASS_TRAFFIC_LIGHT
        tl_dets = detections[tl_mask]
        if len(tl_dets) == 0:
            return TrafficLightState.UNKNOWN

        areas = (tl_dets.xyxy[:, 2] - tl_dets.xyxy[:, 0]) * (tl_dets.xyxy[:, 3] - tl_dets.xyxy[:, 1])
        idx = int(np.argmax(areas))
        x1, y1, x2, y2 = tl_dets.xyxy[idx].astype(int)
        
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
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
        if scores[best] < 50.0:  
            return TrafficLightState.UNKNOWN
        return best


# ═══════════════════════════════════════════════════════════════════════
#  §5  ABSTRACT VIOLATION ANALYZER + CONCRETE IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════

class ViolationAnalyzer(ABC):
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


class HelmetAnalyzer(ViolationAnalyzer):
    def __init__(self, helmet_model_path: str) -> None:
        self._model = YOLO(helmet_model_path)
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

        moto_mask = np.isin(detections.class_id, list(TWO_WHEELER_IDS))
        person_mask = detections.class_id == CLASS_PERSON

        moto_dets = detections[moto_mask]
        person_dets = detections[person_mask]

        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        person_cx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) / 2
        person_cy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) / 2
        f_h, f_w = frame.shape[:2]

        for m_idx in range(len(moto_dets)):
            tid = int(moto_dets.tracker_id[m_idx]) if moto_dets.tracker_id is not None else -1
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            m_height = my2 - my1
            expanded_top = my1 - 0.15 * m_height

            inside = (person_cx >= mx1) & (person_cx <= mx2) & (person_cy >= expanded_top) & (person_cy <= my2)
            rider_indices = np.where(inside)[0]
            if len(rider_indices) == 0:
                continue

            top_idx = rider_indices[int(np.argmin(person_dets.xyxy[rider_indices, 1]))]
            px1, py1, px2, py2 = person_dets.xyxy[top_idx].astype(int)
            head_bottom = int(py1 + 0.35 * (py2 - py1))
            
            px1, py1, px2, head_bottom = max(0, px1), max(0, py1), min(f_w, px2), min(f_h, head_bottom)
            head_crop = frame[py1:max(head_bottom, py1 + 1), px1:px2]
            if head_crop.size == 0:
                continue

            results = self._model(head_crop, verbose=False)[0]
            sec_dets = sv.Detections.from_ultralytics(results)
            if sec_dets.class_id is None or len(sec_dets) == 0:
                continue

            no_helmet_mask = (sec_dets.class_id == NO_HELMET_CLASS) & (sec_dets.confidence >= HELMET_CONF_THRESHOLD)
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


class SeatbeltAnalyzer(ViolationAnalyzer):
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
        if detections.class_id is None or len(detections) == 0:
            return events

        four_w_mask = np.isin(detections.class_id, list(FOUR_WHEELER_IDS))
        car_dets = detections[four_w_mask]
        if len(car_dets) == 0:
            return events

        cfg = camera_cfg
        f_h, f_w = frame.shape[:2]

        for c_idx in range(len(car_dets)):
            tid = int(car_dets.tracker_id[c_idx]) if car_dets.tracker_id is not None else -1
            if tid in self._already_flagged:
                continue

            x1, y1, x2, y2 = car_dets.xyxy[c_idx].astype(int)
            w, h = x2 - x1, y2 - y1

            ws_x1 = max(0, x1 + int(cfg.windshield_left_frac * w))
            ws_x2 = min(f_w, x1 + int(cfg.windshield_right_frac * w))
            ws_y1 = max(0, y1 + int(cfg.windshield_top_frac * h))
            ws_y2 = min(f_h, y1 + int(cfg.windshield_bottom_frac * h))

            ws_crop = frame[ws_y1:max(ws_y2, ws_y1 + 1), ws_x1:ws_x2]
            if ws_crop.size == 0:
                continue

            results = self._model(ws_crop, verbose=False)[0]
            sec_dets = sv.Detections.from_ultralytics(results)
            if sec_dets.class_id is None or len(sec_dets) == 0:
                continue

            no_belt_mask = (sec_dets.class_id == NO_SEATBELT_CLASS) & (sec_dets.confidence >= SEATBELT_CONF_THRESHOLD)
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


class TripleRidingAnalyzer(ViolationAnalyzer):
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

        moto_mask = detections.class_id == CLASS_MOTORCYCLE
        person_mask = detections.class_id == CLASS_PERSON

        moto_dets = detections[moto_mask]
        person_dets = detections[person_mask]
        if len(moto_dets) == 0 or len(person_dets) == 0:
            return events

        person_cx = (person_dets.xyxy[:, 0] + person_dets.xyxy[:, 2]) / 2
        person_cy = (person_dets.xyxy[:, 1] + person_dets.xyxy[:, 3]) / 2

        for m_idx in range(len(moto_dets)):
            tid = int(moto_dets.tracker_id[m_idx]) if moto_dets.tracker_id is not None else -1
            if tid in self._already_flagged:
                continue

            mx1, my1, mx2, my2 = moto_dets.xyxy[m_idx]
            m_height = my2 - my1
            expanded_top = my1 - 0.20 * m_height

            inside = (person_cx >= mx1) & (person_cx <= mx2) & (person_cy >= expanded_top) & (person_cy <= my2)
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
                        confidence=1.0,  
                        bbox_xyxy=tuple(moto_dets.xyxy[m_idx].tolist()),
                        extra={"rider_count": rider_count},
                    )
                )
        return events


class WrongSideAnalyzer(ViolationAnalyzer):
    _MIN_DISPLACEMENT_PX: Final[float] = 15.0

    def __init__(self) -> None:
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
        if detections.class_id is None or len(detections) == 0 or detections.tracker_id is None:
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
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


class StopLineAnalyzer(ViolationAnalyzer):
    def __init__(self) -> None:
        self._zone: sv.PolygonZone | None = None
        self._inside_before_red: Set[int] = set()
        self._was_red: bool = False
        self._already_flagged: Set[int] = set()
        self._known_in_zone: Set[int] = set()

    def _ensure_zone(self, camera_cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(polygon=camera_cfg.stop_line_polygon)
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

        if detections.class_id is None or len(detections) == 0 or detections.tracker_id is None:
            self._was_red = is_red
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            self._was_red = is_red
            return events

        in_zone_mask: np.ndarray = zone.trigger(veh_dets)  
        current_in_zone: Set[int] = set()

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            if in_zone_mask[v_idx]:
                current_in_zone.add(tid)

        if is_red and not self._was_red:
            self._inside_before_red = set(current_in_zone)

        if is_red:
            new_entrants = current_in_zone - self._known_in_zone - self._inside_before_red
            for tid in new_entrants:
                if tid in self._already_flagged:
                    continue
                v_indices = np.where(veh_dets.tracker_id == tid)[0]
                if len(v_indices) == 0:
                    continue
                v_idx = int(v_indices[0])
                self._already_flagged.add(tid)
                events.append(
                    ViolationEvent(
                        camera_id=camera_cfg.camera_id,
                        frame_index=frame_index,
                        violation_type=ViolationType.STOP_LINE_VIOLATION.name,
                        tracker_id=tid,
                        vehicle_class_id=int(veh_dets.class_id[v_idx]),
                        confidence=float(veh_dets.confidence[v_idx] if veh_dets.confidence is not None else 1.0),
                        bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                    )
                )

        self._known_in_zone = current_in_zone
        self._was_red = is_red
        return events


class RedLightAnalyzer(ViolationAnalyzer):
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

        if detections.class_id is None or len(detections) == 0 or detections.tracker_id is None:
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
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
                    confidence=float(veh_dets.confidence[v_idx] if veh_dets.confidence is not None else 1.0),
                    bbox_xyxy=tuple(veh_dets.xyxy[v_idx].tolist()),
                )
            )
        return events


class IllegalParkingAnalyzer(ViolationAnalyzer):
    _STATIONARY_RADIUS_PX: Final[float] = 20.0

    def __init__(self) -> None:
        self._zone: sv.PolygonZone | None = None
        self._dwell: Dict[int, Tuple[float, float, int]] = {}
        self._already_flagged: Set[int] = set()

    def _ensure_zone(self, camera_cfg: CameraConfig) -> sv.PolygonZone:
        if self._zone is None:
            self._zone = sv.PolygonZone(polygon=camera_cfg.no_parking_polygon)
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

        if detections.class_id is None or len(detections) == 0 or detections.tracker_id is None:
            return events

        veh_mask = np.isin(detections.class_id, list(VEHICLE_CLASS_IDS))
        veh_dets = detections[veh_mask]
        if len(veh_dets) == 0:
            return events

        in_zone_mask: np.ndarray = zone.trigger(veh_dets)
        active_tids: Set[int] = set()

        for v_idx in range(len(veh_dets)):
            tid = int(veh_dets.tracker_id[v_idx])
            active_tids.add(tid)
            cx = float((veh_dets.xyxy[v_idx, 0] + veh_dets.xyxy[v_idx, 2]) / 2)
            cy = float((veh_dets.xyxy[v_idx, 1] + veh_dets.xyxy[v_idx, 3]) / 2)

            if not in_zone_mask[v_idx]:
                self._dwell.pop(tid, None)
                continue

            if tid not in self._dwell:
                self._dwell[tid] = (cx, cy, 1)
                continue

            first_cx, first_cy, count = self._dwell[tid]
            displacement = np.hypot(cx - first_cx, cy - first_cy)

            if displacement > self._STATIONARY_RADIUS_PX:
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

        stale = set(self._dwell.keys()) - active_tids
        for tid in stale:
            self._dwell.pop(tid, None)

        return events


# ═══════════════════════════════════════════════════════════════════════
#  §6  ANNOTATION OVERLAY BUILDER
# ═══════════════════════════════════════════════════════════════════════

class AnnotationOverlay:
    def __init__(self) -> None:
        self._box_annotator = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        self._trace_annotator = sv.TraceAnnotator(thickness=1, trace_length=60)

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        violations: List[ViolationEvent],
        traffic_light: TrafficLightState,
    ) -> np.ndarray:
        annotated = frame.copy()

        labels = self._build_labels(detections)
        annotated = self._box_annotator.annotate(scene=annotated, detections=detections)
        annotated = self._label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
        annotated = self._trace_annotator.annotate(scene=annotated, detections=detections)

        colour_map = {
            TrafficLightState.RED: (0, 0, 255),
            TrafficLightState.YELLOW: (0, 255, 255),
            TrafficLightState.GREEN: (0, 255, 0),
            TrafficLightState.UNKNOWN: (128, 128, 128),
        }
        cv2.circle(annotated, (30, 30), 18, colour_map[traffic_light], -1)
        cv2.putText(annotated, traffic_light.value.upper(), (55, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour_map[traffic_light], 2)

        for v in violations:
            x1, y1, x2, y2 = [int(c) for c in v.bbox_xyxy]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(annotated, v.violation_type, (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return annotated

    @staticmethod
    def _build_labels(detections: sv.Detections) -> List[str]:
        labels: List[str] = []
        if detections.class_id is None:
            return labels
        for i in range(len(detections)):
            cls_id = int(detections.class_id[i])
            conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0
            tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            labels.append(f"#{tid} cls={cls_id} {conf:.2f}")
        return labels


# ═══════════════════════════════════════════════════════════════════════
#  §7  MAIN PIPELINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════

class TrafficEnforcementPipeline:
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
        self._primary_model = YOLO(primary_model_path)
        self._camera_cfg = camera_cfg
        self._output_video_path = output_video_path

        self._tracker = sv.ByteTrack(
            track_activation_threshold=DEFAULT_CONF_THRESHOLD,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )

        self._tl_oracle = TrafficLightOracle()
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

        self._logger = StructuredJSONLogger(log_dir, camera_cfg.camera_id)
        self._saver = ThreadedImageSaver(evidence_dir)
        self._overlay = AnnotationOverlay()

        self._frame_count: int = 0
        self._violation_counts: Dict[str, int] = {v.name: 0 for v in ViolationType}

    def run(self) -> None:
        sv.process_video(
            source_path=self._camera_cfg.source_path,
            target_path=self._output_video_path,
            callback=self._frame_callback,
        )
        self._saver.shutdown()
        self._print_summary()

    def _frame_callback(self, frame: np.ndarray, index: int) -> np.ndarray:
        self._frame_count = index

        results = self._primary_model(frame, conf=DEFAULT_CONF_THRESHOLD, verbose=False)[0]
        raw_detections = sv.Detections.from_ultralytics(results)

        # Bug Fix: Infer light phase from raw detections before ByteTrack filtering
        tl_state = self._tl_oracle.infer_state(frame, raw_detections)

        # Update and track remaining targets
        tracked_detections = self._tracker.update_with_detections(raw_detections)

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

        f_h, f_w = frame.shape[:2]
        for event in all_violations:
            self._logger.log_event(event)
            self._violation_counts[event.violation_type] = self._violation_counts.get(event.violation_type, 0) + 1

            x1, y1, x2, y2 = [int(c) for c in event.bbox_xyxy]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(f_w, x2), min(f_h, y2)
            crop = frame[y1:y2, x1:x2]
            self._saver.enqueue(event, frame, crop if crop.size > 0 else None)

        annotated = self._overlay.draw(frame, tracked_detections, all_violations, tl_state)
        return annotated

    def _print_summary(self) -> None:
        print("\n" + "═" * 60)
        print("  ENFORCEMENT SESSION SUMMARY")
        print("═" * 60)
        print(f"  Camera : {self._camera_cfg.camera_id}")
        print(f"  Frames : {self._frame_count}")
        print(f"  Source : {self._camera_cfg.source_path}")
        print("  ─────────────────────────────────────")
        for vtype, count in self._violation_counts.items():
            print(f" {vtype:<30s} : {count}")
        print("═" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════
#  §8  CONFIGURATION LOADER & ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

def load_camera_config(config_path: str) -> CameraConfig:
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = json.load(fh)

    return CameraConfig(
        camera_id=raw["camera_id"],
        source_path=raw["source_path"],
        resolution=tuple(raw["resolution"]),
        stop_line_polygon=np.array(raw["stop_line_polygon"], dtype=np.int32),
        intersection_entry_line_start=sv.Point(*raw["intersection_entry_line_start"]),
        intersection_entry_line_end=sv.Point(*raw["intersection_entry_line_end"]),
        legal_flow_vector=np.array(raw["legal_flow_vector"], dtype=np.float64),
        no_parking_polygon=np.array(raw["no_parking_polygon"], dtype=np.int32),
        windshield_top_frac=raw.get("windshield_top_frac", 0.0),
        windshield_bottom_frac=raw.get("windshield_bottom_frac", 0.40),
        windshield_left_frac=raw.get("windshield_left_frac", 0.15),
        windshield_right_frac=raw.get("windshield_right_frac", 0.85),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Traffic Enforcement — Edge Computing Pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to camera config JSON file")
    parser.add_argument("--model", type=str, default="yolo11m.pt", help="Path to primary YOLO11m weights")
    parser.add_argument("--helmet-model", type=str, default=None, help="Path to secondary helmet classifier weights")
    parser.add_argument("--seatbelt-model", type=str, default=None, help="Path to secondary seatbelt classifier weights")
    parser.add_argument("--output", type=str, default="./output/enforced.mp4", help="Output annotated video path")
    parser.add_argument("--log-dir", type=str, default="./logs", help="Directory for structured JSONL violation logs")
    parser.add_argument("--evidence-dir", type=str, default="./evidence", help="Directory for violation evidence images")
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