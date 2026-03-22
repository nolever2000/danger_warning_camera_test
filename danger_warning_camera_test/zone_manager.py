"""Zone management utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


class ZoneManager:
    def __init__(self, config_path: str):
        self.zones: Dict[int, List[dict]] = {}
        self._load_config(config_path)

    def _load_config(self, path: str):
        try:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
            for cam in cfg.get("cameras", []):
                self.zones[cam["id"]] = cam.get("zones", [])
        except FileNotFoundError:
            # Default zones for 640x480 streams.
            self.zones = {
                0: [{"id": "Z-A", "polygon": [[160, 120], [480, 120], [480, 360], [160, 360]]}],
                1: [{"id": "Z-B", "polygon": [[180, 130], [460, 130], [460, 350], [180, 350]]}],
            }

    def save_config(self, path: str):
        data = {"cameras": [{"id": cam_id, "zones": zones} for cam_id, zones in self.zones.items()]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_zones(self, cam_id: int) -> List[dict]:
        return self.zones.get(cam_id, [])

    def point_in_zone(self, x: int, y: int, zones: List[dict]) -> bool:
        for zone in zones:
            poly = np.array(zone["polygon"], dtype=np.float32)
            result = cv2.pointPolygonTest(poly, (float(x), float(y)), False)
            if result >= 0:
                return True
        return False

    def persons_in_any_zone(self, cam_id: int, detections) -> int:
        zones = self.get_zones(cam_id)
        count = 0
        for detection in detections:
            if isinstance(detection, dict):
                in_zone = bool(detection.get("in_zone") or detection.get("danger"))
            else:
                in_zone = bool(getattr(detection, "in_zone", False))
            if in_zone:
                count += 1
        return count
