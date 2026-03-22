"""Detection engine using YOLO and polygon danger-zone checks."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


class DetectionEngine:
    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        camera_ids: Optional[List[int]] = None,
        zone_manager=None,
        mode_controller=None,
        incident_engine=None,
        alert_system=None,
        logger=None,
        confidence_threshold: float = 0.4,
    ):
        self.camera_ids = camera_ids or [0]
        self.primary_camera_id = self.camera_ids[0]
        self.cap = cv2.VideoCapture(self.primary_camera_id)

        self.model = YOLO(model_path)
        self.zone_manager = zone_manager
        self.mode_controller = mode_controller
        self.incident_engine = incident_engine
        self.alert_system = alert_system
        self.logger = logger
        self.confidence_threshold = confidence_threshold

        self.running = False
        self._lock = threading.Lock()

        self.last_detections: List[Dict] = []
        self.last_frame = None
        self.last_danger = False
        self.last_time = time.time()

        self.default_zone = np.array(
            [[200, 200], [500, 200], [500, 400], [200, 400]],
            np.int32,
        )

    def start(self):
        """Background loop for continuous processing."""
        self.running = True
        while self.running:
            frame, danger = self.process_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            if self.alert_system and danger:
                count = sum(1 for d in self.last_detections if d.get("label") == "person" and d.get("danger"))
                if count > 0:
                    self.alert_system.trigger_violation(self.primary_camera_id, count)

            time.sleep(0.03)

    def stop(self):
        self.running = False
        self.release()

    def _is_in_zone(self, x: int, y: int) -> bool:
        if self.zone_manager:
            zones = self.zone_manager.get_zones(self.primary_camera_id)
            if zones:
                return self.zone_manager.point_in_zone(x, y, zones)
        return cv2.pointPolygonTest(self.default_zone, (int(x), int(y)), False) >= 0

    def process_frame(self) -> Tuple[Optional[np.ndarray], bool]:
        ret, frame = self.cap.read()
        if not ret:
            return None, False

        frame = cv2.resize(frame, (640, 480))
        results = self.model(frame, verbose=False)[0]

        detections: List[Dict] = []
        danger = False
        maintenance_warning = False
        current_mode = getattr(self.mode_controller, "current_mode", "NORMAL")
        maintenance_mode = current_mode == "MAINTENANCE"

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue

                label = self.model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                in_zone = self._is_in_zone(cx, cy)
                is_person_in_zone = label == "person" and in_zone
                is_danger = is_person_in_zone and not maintenance_mode
                is_maintenance_warning = is_person_in_zone and maintenance_mode
                danger = danger or is_danger
                maintenance_warning = maintenance_warning or is_maintenance_warning

                detections.append(
                    {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "label": label,
                        "confidence": conf,
                        "danger": is_danger,
                        "maintenance_warning": is_maintenance_warning,
                        "in_zone": in_zone,
                    }
                )

                if is_danger:
                    color = (0, 0, 255)
                elif is_maintenance_warning:
                    color = (0, 255, 255)
                else:
                    color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        if self.zone_manager and self.zone_manager.get_zones(self.primary_camera_id):
            for zone in self.zone_manager.get_zones(self.primary_camera_id):
                poly = np.array(zone["polygon"], dtype=np.int32)
                cv2.polylines(frame, [poly], True, (255, 0, 0), 2)
            else:
                cv2.polylines(frame, [self.default_zone], True, (255, 0, 0), 2)

            if danger:
                cv2.putText(frame, "DANGER!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            elif maintenance_warning:
                cv2.putText(frame, "MAINTENANCE WARNING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            with self._lock:
                self.last_detections = detections
                self.last_frame = frame
                self.last_danger = danger
            self.last_time = time.time()

        return frame, danger

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "detections": list(self.last_detections),
                "danger": self.last_danger,
                "timestamp": self.last_time,
            }

    def release(self):
        if self.cap is not None:
            self.cap.release()