"""Operational mode transitions for safety system."""

from __future__ import annotations

import threading


class ModeController:
    NORMAL = "NORMAL"
    MAINTENANCE = "MAINTENANCE"
    INCIDENT = "INCIDENT"

    def __init__(self, zone_manager, alert_system):
        self.current_mode = self.NORMAL
        self.zone_mgr = zone_manager
        self.alert_sys = alert_system
        self._lock = threading.Lock()
        self._callbacks = []

    def register_callback(self, fn):
        self._callbacks.append(fn)

    def _notify(self, old, new):
        for fn in self._callbacks:
            try:
                fn(old, new)
            except Exception:
                pass

    def enter_maintenance(self, persons_in_zone: int) -> dict:
        with self._lock:
            if self.current_mode == self.INCIDENT:
                return {"success": False, "reason": "Cannot enter MAINTENANCE during INCIDENT"}
            if persons_in_zone > 0:
                return {
                    "success": False,
                    "reason": f"{persons_in_zone} person(s) in zone. Clear zone first.",
                }
            old = self.current_mode
            self.current_mode = self.MAINTENANCE
            self._notify(old, self.MAINTENANCE)
            return {"success": True, "mode": self.MAINTENANCE}

    def exit_maintenance(self) -> dict:
        with self._lock:
            if self.current_mode != self.MAINTENANCE:
                return {"success": False, "reason": "Not in MAINTENANCE mode"}
            old = self.current_mode
            self.current_mode = self.NORMAL
            self._notify(old, self.NORMAL)
            return {"success": True, "mode": self.NORMAL}

    def enter_incident(self, incident) -> dict:
        with self._lock:
            old = self.current_mode
            self.current_mode = self.INCIDENT
            self._notify(old, self.INCIDENT)
            self.alert_sys.trigger_incident(incident)
            return {"success": True, "mode": self.INCIDENT}

    def reset_incident(self) -> dict:
        with self._lock:
            if self.current_mode != self.INCIDENT:
                return {"success": False, "reason": "No active incident"}
            old = self.current_mode
            self.current_mode = self.NORMAL
            self.alert_sys.reset()
            self._notify(old, self.NORMAL)
            return {"success": True, "mode": self.NORMAL}