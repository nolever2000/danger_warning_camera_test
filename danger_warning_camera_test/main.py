"""Application entrypoint for danger warning camera."""

from __future__ import annotations

import threading
from pathlib import Path

import uvicorn

from alert_system import AlertSystem
from api_server import create_app
from detection_engine import DetectionEngine
from incident_engine import IncidentEngine
from logger import SafetyLogger
from mode_controller import ModeController
from zone_manager import ZoneManager

BASE_DIR = Path(__file__).resolve().parent


def build_components():
    logger = SafetyLogger(log_dir=str(BASE_DIR / "logs"))
    alert_sys = AlertSystem(relay_pin=14, buzzer_pin=15, logger=logger)
    zone_mgr = ZoneManager(config_path=str(BASE_DIR / "config" / "zones.json"))
    mode_ctrl = ModeController(zone_manager=zone_mgr, alert_system=alert_sys)
    inc_eng = IncidentEngine(alert_system=alert_sys, logger=logger)

    det_eng = DetectionEngine(
        model_path=str(BASE_DIR / "models" / "yolov8n.pt"),
        zone_manager=zone_mgr,
        mode_controller=mode_ctrl,
        incident_engine=inc_eng,
        alert_system=alert_sys,
        logger=logger,
        camera_ids=[0],
    )

    return logger, alert_sys, mode_ctrl, inc_eng, det_eng


def main():
    logger, alert_sys, mode_ctrl, inc_eng, det_eng = build_components()

    app = create_app(
        detection_engine=det_eng,
        mode_controller=mode_ctrl,
        logger=logger,
        alert_system=alert_sys,
    )

    threading.Thread(target=inc_eng.start, daemon=True).start()

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
