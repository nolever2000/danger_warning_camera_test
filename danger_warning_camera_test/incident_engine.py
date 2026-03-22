"""Incident detection aggregation from sensors + optional vision models."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

INCIDENT_TYPES = {
    "fire": {"priority": 10, "label": "FIRE / SMOKE DETECTED"},
    "spark": {"priority": 9, "label": "ELECTRICAL SPARK"},
    "no_ppe": {"priority": 7, "label": "PPE VIOLATION - NO HELMET"},
    "anomaly": {"priority": 5, "label": "ANOMALY DETECTED"},
}


@dataclass
class Incident:
    type: str
    label: str
    camera_id: int
    confidence: float
    sensor: str
    timestamp: float


class IncidentEngine:
    def __init__(self, alert_system, logger):
        self.alert_sys = alert_system
        self.logger = logger
        self.running = False

        self.fire_model = None
        self.ppe_model = None

        self._incidents: List[Incident] = []
        self._lock = threading.Lock()
        self._last_trigger_at: Dict[Tuple[str, int], float] = {}
        self.cooldown_sec = 3.0

    def start(self):
        self.running = True
        try:
            self.fire_model = YOLO("models/fire_smoke.pt")
        except Exception as exc:
            self.logger.logger.warning("[IncidentEngine] fire model unavailable: %s", exc)

        try:
            self.ppe_model = YOLO("models/ppe_helmet.pt")
        except Exception as exc:
            self.logger.logger.warning("[IncidentEngine] ppe model unavailable: %s", exc)

    def list_incidents(self) -> List[Incident]:
        with self._lock:
            return list(self._incidents)

    def analyze_frame(
        self,
        frame: np.ndarray,
        cam_id: int,
        ir_temp: float = 0.0,
        uv_level: float = 0.0,
        smoke_ppm: float = 0.0,
    ):
        incidents: List[Incident] = []
        now = time.time()

        if ir_temp > 80.0:
            incidents.append(
                Incident(
                    type="fire",
                    label="FIRE / SMOKE DETECTED",
                    camera_id=cam_id,
                    confidence=min(0.99, ir_temp / 120),
                    sensor="IR SENSOR",
                    timestamp=time.time(),
                )
            )

        if uv_level > 0.5:
            incidents.append(
                Incident(
                    type="spark",
                    label="ELECTRICAL SPARK",
                    camera_id=cam_id,
                    confidence=min(0.99, uv_level / 2.0),
                    sensor="UV SENSOR",
                    timestamp=time.time(),
                )
            )

        if smoke_ppm > 50.0:
            incidents.append(
                Incident(
                    type="fire",
                    label="SMOKE DETECTED",
                    camera_id=cam_id,
                    confidence=min(0.99, smoke_ppm / 200),
                    sensor="SMOKE SENSOR",
                    timestamp=time.time(),
                )
            )

        if self.fire_model is not None and frame is not None:
            results = self.fire_model(frame, conf=0.4, verbose=False)
            for result in results:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls == 0:
                        incidents.append(
                            Incident(
                                type="fire",
                                label="FIRE DETECTED (VISION)",
                                camera_id=cam_id,
                                confidence=conf,
                                sensor="CAMERA AI",
                                timestamp=time.time(),
                            )
                        )

                        if frame is not None:
                            spark_conf = self._detect_spark_from_frame(frame)
                            if spark_conf > 0:
                                incidents.append(
                                    Incident(
                                        type="spark",
                                        label="SPARK DETECTED (VISION)",
                                        camera_id=cam_id,
                                        confidence=spark_conf,
                                        sensor="CAMERA AI",
                                        timestamp=now,
                                    )
                                )

                        if incidents:
                            top = max(incidents, key=lambda i: INCIDENT_TYPES.get(i.type, {}).get("priority", 0))
                            key = (top.type, top.camera_id)
                            last = self._last_trigger_at.get(key, 0.0)
                            if now - last >= self.cooldown_sec:
                                self._last_trigger_at[key] = now
                                self._trigger_incident(top, frame)

                    def _detect_spark_from_frame(self, frame: np.ndarray) -> float:
                        """Simple bright-spot heuristic for electrical sparks."""
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        # very bright and saturated pixels often match spark flashes
                        mask = cv2.inRange(hsv, (10, 120, 230), (40, 255, 255))
                        mask = cv2.medianBlur(mask, 3)
                        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        small_hotspots = [cv2.contourArea(c) for c in cnts if 2 <= cv2.contourArea(c) <= 60]
                        if not small_hotspots:
                            return 0.0

                        hotspot_score = min(0.99, (len(small_hotspots) / 10.0) + (max(small_hotspots) / 120.0))
                        return round(float(hotspot_score), 2)

    def _trigger_incident(self, incident: Incident, frame: np.ndarray):
        with self._lock:
            self._incidents.append(incident)

        self.alert_sys.trigger_incident(incident)
        self.logger.log_incident(incident, frame)