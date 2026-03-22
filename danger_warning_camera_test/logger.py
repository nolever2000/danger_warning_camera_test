"""Logging utilities for safety events."""

from __future__ import annotations

import logging
import os
from datetime import datetime


class SafetyLogger:
    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"safety_log_{datetime.now().strftime('%Y%m%d')}.log")

        self.logger = logging.getLogger("SafetyLogger")
        self.logger.setLevel(logging.DEBUG)

        if not self.logger.handlers:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def log_violation(self, cam_id: int, violations, frame):
        self.logger.warning(
            "Zone violation detected on camera %s: %s persons.",
            cam_id,
            len(violations),
        )

    def log_incident(self, incident, frame):
        self.logger.error(
            "Incident %s detected on camera %s.",
            getattr(incident, "label", "UNKNOWN"),
            getattr(incident, "camera_id", "NA"),
        )