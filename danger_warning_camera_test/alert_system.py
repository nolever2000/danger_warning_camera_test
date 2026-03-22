"""Alerting primitives for local buzzer/relay and remote webhook notifications."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import requests

try:
    import RPi.GPIO as GPIO

    GPIO_AVAILABLE = True
except ImportError:  # pragma: no cover - dev environments usually don't have GPIO
    GPIO_AVAILABLE = False


class AlertSystem:
    def __init__(
        self,
        relay_pin: int,
        buzzer_pin: int,
        logger,
        webhook_url: Optional[str] = None,
        request_timeout: float = 3.0,
    ):
        self.relay_pin = relay_pin
        self.buzzer_pin = buzzer_pin
        self.logger = logger
        self.webhook_url = webhook_url
        self.request_timeout = request_timeout

        self._active = False
        self._lock = threading.Lock()

        if GPIO_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(relay_pin, GPIO.OUT, initial=GPIO.HIGH)  # NC relay
            GPIO.setup(buzzer_pin, GPIO.OUT, initial=GPIO.LOW)

    def trigger_violation(self, cam_id: int, count: int):
        """Zone violation — short buzzer + remote alert."""
        message = f"{count} person(s) in danger zone"
        self._activate_estop()
        self._buzz(pattern=[(0.2, 0.1)] * 3)
        self._send_remote_alert("ZONE_VIOLATION", cam_id, message)

    def trigger_incident(self, incident):
        """Full incident — E-Stop + longer alarm + remote alert."""
        incident_label = getattr(incident, "label", str(incident))
        cam_id = getattr(incident, "camera_id", -1)
        confidence = getattr(incident, "confidence", None)

        self._activate_estop()
        self._activate_light(True)
        self._buzz(pattern=[(0.5, 0.2)] * 5)

        suffix = ""
        if confidence is not None:
            suffix = f" (confidence={confidence:.2f})"
        self._send_remote_alert("INCIDENT", cam_id, f"{incident_label}{suffix}")

    def reset(self):
        with self._lock:
            self._active = False
            if GPIO_AVAILABLE:
                GPIO.output(self.relay_pin, GPIO.HIGH)
                GPIO.output(self.buzzer_pin, GPIO.LOW)

    def _activate_estop(self):
        with self._lock:
            self._active = True
            if GPIO_AVAILABLE:
                GPIO.output(self.relay_pin, GPIO.LOW)

    def _activate_light(self, on: bool):
        # Placeholder for stack-light integration.
        self.logger.logger.info("Stack light set to %s", "ON" if on else "OFF")

    def _buzz(self, pattern):
        for on_sec, off_sec in pattern:
            if GPIO_AVAILABLE:
                GPIO.output(self.buzzer_pin, GPIO.HIGH)
            time.sleep(on_sec)
            if GPIO_AVAILABLE:
                GPIO.output(self.buzzer_pin, GPIO.LOW)
            time.sleep(off_sec)

    def _send_remote_alert(self, event_type: str, cam_id: int, message: str):
        payload: Dict[str, Any] = {
            "event": event_type,
            "camera_id": cam_id,
            "message": message,
            "timestamp": time.time(),
        }

        self.logger.logger.warning("[%s] cam=%s %s", event_type, cam_id, message)

        if not self.webhook_url:
            return

        try:
            requests.post(
                self.webhook_url,
                json=payload,
                timeout=self.request_timeout,
            )
        except Exception as exc:  # pragma: no cover - network/hook may not exist
            self.logger.logger.error("Failed to send webhook alert: %s", exc)