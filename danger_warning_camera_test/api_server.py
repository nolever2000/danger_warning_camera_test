"""FastAPI application for industrial operations monitoring screen."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List

import cv2
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from detection_engine import DetectionEngine

BASE_DIR = Path(__file__).resolve().parent


def create_app(
    detection_engine: DetectionEngine | None = None,
    mode_controller=None,
    logger=None,
    alert_system=None,
) -> FastAPI:
    engine = detection_engine or DetectionEngine(model_path=str(BASE_DIR / "models" / "yolov8n.pt"))

    app = FastAPI(title="Factory Safety Monitor", version="2.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    runtime: Dict[str, Any] = {
        "alarm_active": False,
        "emergency_stop": False,
        "active_camera": engine.primary_camera_id,
        "layout": "2x2",
        "max_events": 100,
        "events": deque(maxlen=100),
        "danger_consecutive_frames": 0,
        "danger_start": None,
        "last_detection_latency_ms": 0.0,
        "mode": getattr(mode_controller, "current_mode", "NORMAL"),
    }

    def now_ts() -> float:
        return time.time()

    def build_event(event_type: str, severity: str, snapshot: Dict[str, Any], note: str = "") -> Dict[str, Any]:
        ts = now_ts()
        event = {
            "id": f"evt-{int(ts * 1000)}",
            "timestamp": ts,
            "camera": runtime["active_camera"],
            "zone": "Z-A",
            "event_type": event_type,
            "severity": severity,
            "note": note,
            "dwell_time": snapshot.get("dwell_time", 0.0),
            "tracked_objects": len(snapshot.get("detections", [])),
            "inside_zone": sum(1 for d in snapshot.get("detections", []) if d.get("danger")),
            "thumbnail": "/video",
            "acknowledged": False,
        }
        return event

    def append_event(event_type: str, severity: str, snapshot: Dict[str, Any], note: str = ""):
        event = build_event(event_type, severity, snapshot, note)
        runtime["events"].appendleft(event)
        return event

    def update_violation_state(snapshot: Dict[str, Any]):
        danger = snapshot.get("danger", False)
        if danger:
            runtime["danger_consecutive_frames"] += 1
            if runtime["danger_start"] is None:
                runtime["danger_start"] = now_ts()
        else:
            runtime["danger_consecutive_frames"] = 0
            runtime["danger_start"] = None

        dwell_time = 0.0
        if runtime["danger_start"] is not None:
            dwell_time = now_ts() - runtime["danger_start"]
        snapshot["dwell_time"] = dwell_time

        # Anti-false-alarm: need 5 consecutive frames before intrusion event.
        if runtime["danger_consecutive_frames"] == 5:
            append_event("intrusion", "danger", snapshot, "Object entered danger ROI")

        # Dwell violation if object remains in zone for > 2s
        if danger and dwell_time > 2.0:
            recent = next((e for e in runtime["events"] if e["event_type"] == "dwell_violation"), None)
            if not recent or now_ts() - recent["timestamp"] > 2.0:
                append_event("dwell_violation", "danger", snapshot, f"Dwell {dwell_time:.1f}s")

    def collect_snapshot() -> Dict[str, Any]:
        start = time.perf_counter()
        frame, frame_danger = engine.process_frame()
        snap = engine.snapshot()
        snap["danger"] = frame_danger if frame is not None else snap.get("danger", False)
        snap["timestamp"] = now_ts()
        snap["mode"] = runtime["mode"]

        in_zone_count = sum(1 for d in snap.get("detections", []) if d.get("in_zone"))
        maintenance_zone_warning = runtime["mode"] == "MAINTENANCE" and in_zone_count > 0
        snap["maintenance_warning"] = maintenance_zone_warning
        update_violation_state(snap)

        elapsed = (time.perf_counter() - start) * 1000
        runtime["last_detection_latency_ms"] = round(elapsed, 2)

        tracked = len(snap.get("detections", []))
        inside = in_zone_count

        if runtime["danger_consecutive_frames"] >= 3 and not snap["danger"]:
            append_event("line_cross", "warning", snap, "Object exited danger ROI")

        if maintenance_zone_warning:
            recent = next((e for e in runtime["events"] if e["event_type"] == "maintenance_presence"), None)
            if not recent or now_ts() - recent["timestamp"] > 2.0:
                append_event("maintenance_presence", "warning", snap, "Person in zone during MAINTENANCE")

        if frame is not None and getattr(engine, "incident_engine", None) is not None:
            before_count = len(engine.incident_engine.list_incidents())
            engine.incident_engine.analyze_frame(frame=frame, cam_id=runtime["active_camera"])
            incidents = engine.incident_engine.list_incidents()
            if len(incidents) > before_count:
                latest = incidents[-1]
                append_event(
                    event_type=latest.type,
                    severity="danger",
                    snapshot=snap,
                    note=f"{latest.label} via {latest.sensor}",
                )

        snap["metrics"] = {
            "tracked_objects": tracked,
            "inside_zone": inside,
            "max_dwell_time": round(snap.get("dwell_time", 0.0), 2),
            "active_camera": runtime["active_camera"],
            "fps": round(1000 / max(runtime["last_detection_latency_ms"], 1), 1),
            "latency_ms": runtime["last_detection_latency_ms"],
        }
        return snap

    def zone_status(snapshot: Dict[str, Any]) -> str:
        if runtime["emergency_stop"]:
            return "VIOLATION"
        if snapshot.get("danger"):
            return "VIOLATION"
        if snapshot.get("maintenance_warning"):
            return "WARNING"
        if snapshot.get("detections"):
            return "WARNING"
        return "SAFE"

    def generate_frames():
        while True:
            frame, _ = engine.process_frame()
            if frame is None:
                continue

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

    @app.get("/video")
    def video_feed():
        return StreamingResponse(
            generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @app.get("/detections")
    def get_detections():
        return collect_snapshot()

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                snap = collect_snapshot()
                snap["zone_status"] = zone_status(snap)
                snap["mode"] = runtime["mode"]
                snap["alarm_active"] = runtime["alarm_active"]
                snap["emergency_stop"] = runtime["emergency_stop"]
                await ws.send_json(snap)
                await asyncio.sleep(0.06)
        except Exception:
            await ws.close()

    @app.get("/status")
    def get_status():
        snap = engine.snapshot()
        health = {
            "edge_ai": "RUNNING",
            "cameras": "ONLINE" if snap.get("timestamp") else "UNKNOWN",
            "plc_scada": "CONNECTED",
        }

        system_status = "RUNNING"
        if runtime["emergency_stop"]:
            system_status = "ERROR"
        elif snap.get("danger"):
            system_status = "WARNING"

        return {
            "name": "FACTORY SAFETY MONITOR",
            "system_status": system_status,
            "mode": runtime["mode"],
            "connections": health,
            "alarm_active": runtime["alarm_active"],
            "emergency_stop": runtime["emergency_stop"],
            "layout": runtime["layout"],
            "active_camera": runtime["active_camera"],
            "last_timestamp": snap.get("timestamp"),
        }

    @app.get("/system/health")
    def get_system_health():
        snap = engine.snapshot()
        return {
            "camera_status": "ONLINE" if snap.get("timestamp") else "OFFLINE",
            "ai_engine": "RUNNING",
            "tracking": "ACTIVE" if snap.get("detections") else "LOST",
            "alert_system": "CONNECTED" if alert_system else "SIMULATION",
            "performance": {
                "fps": round(1000 / max(runtime["last_detection_latency_ms"], 1), 1),
                "latency_ms": runtime["last_detection_latency_ms"],
                "gpu_usage": "N/A",
                "cpu_usage": "N/A",
            },
        }

    @app.get("/events")
    def list_events(limit: int = 20):
        events: Deque[Dict[str, Any]] = runtime["events"]
        return {"events": list(events)[: max(1, min(limit, 100))]}

    @app.post("/control/mode")
    def set_mode(payload: Dict[str, Any]):
        mode = str(payload.get("mode", "NORMAL")).upper()
        if mode not in {"NORMAL", "INCIDENT", "MAINTENANCE"}:
            return {"ok": False, "reason": "invalid_mode"}

        if mode_controller:
            if mode == "INCIDENT":
                result = mode_controller.enter_incident("manual")
            elif mode == "MAINTENANCE":
                snap = engine.snapshot()
                persons_in_zone = sum(1 for d in snap.get("detections", []) if d.get("in_zone"))
                result = mode_controller.enter_maintenance(persons_in_zone=persons_in_zone)
            else:
                if getattr(mode_controller, "current_mode", "NORMAL") == "MAINTENANCE":
                    result = mode_controller.exit_maintenance()
                else:
                    result = mode_controller.reset_incident()
            if not result.get("success", False):
                return {"ok": False, "reason": result.get("reason", "mode_change_failed")}

        runtime["mode"] = mode

        return {"ok": True, "mode": runtime["mode"]}

    @app.post("/control/alarm")
    def set_alarm(payload: Dict[str, Any]):
        action = str(payload.get("action", "activate")).lower()
        runtime["alarm_active"] = action == "activate"
        if action == "disable" and alert_system:
            alert_system.reset()
        return {"ok": True, "alarm_active": runtime["alarm_active"]}

    @app.post("/control/ack")
    def ack_event(payload: Dict[str, Any]):
        event_id = payload.get("event_id")
        for event in runtime["events"]:
            if event["id"] == event_id:
                event["acknowledged"] = True
                return {"ok": True, "event": event}
        return {"ok": False, "reason": "event_not_found"}

    @app.post("/control/emergency_stop")
    def emergency_stop(payload: Dict[str, Any]):
        enabled = bool(payload.get("enabled", True))
        runtime["emergency_stop"] = enabled
        runtime["alarm_active"] = enabled
        runtime["mode"] = "INCIDENT" if enabled else "NORMAL"
        if enabled and alert_system:
            alert_system.trigger_incident("EMERGENCY STOP")
        if not enabled and alert_system:
            alert_system.reset()
        return {"ok": True, "emergency_stop": enabled}

    @app.post("/control/layout")
    def set_layout(payload: Dict[str, Any]):
        layout = payload.get("layout", "2x2")
        runtime["layout"] = layout
        return {"ok": True, "layout": runtime["layout"]}

    @app.get("/zones")
    def get_zones(cam: int = 0):
        if not getattr(engine, "zone_manager", None):
            return {"ok": False, "reason": "zone_manager_unavailable"}
        return {"ok": True, "camera_id": cam, "zones": engine.zone_manager.get_zones(cam)}

    @app.post("/zones")
    def set_zones(payload: Dict[str, Any]):
        if not getattr(engine, "zone_manager", None):
            return {"ok": False, "reason": "zone_manager_unavailable"}

        cam_id = int(payload.get("camera_id", runtime["active_camera"]))
        polygon = payload.get("polygon") or []
        if len(polygon) < 3:
            return {"ok": False, "reason": "polygon_requires_3_points"}

        zone_id = str(payload.get("zone_id", "Z-A"))
        engine.zone_manager.zones[cam_id] = [{"id": zone_id, "polygon": polygon}]
        engine.zone_manager.save_config(str(BASE_DIR / "config" / "zones.json"))
        return {"ok": True, "camera_id": cam_id, "zones": engine.zone_manager.get_zones(cam_id)}

    static_dir = BASE_DIR / "static"
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    @app.on_event("shutdown")
    def shutdown_event():
        engine.release()

    return app


app = create_app()
