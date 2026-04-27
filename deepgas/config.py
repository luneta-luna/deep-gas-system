from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class InputConfig:
    source: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 20


@dataclass
class DetectionConfig:
    min_area_px: int = 450
    background_history: int = 500
    background_threshold: int = 18
    learning_rate: float = -1
    blur_kernel: int = 5
    optical_flow_min_magnitude: float = 0.35
    severity_area_warning: int = 1500
    severity_area_emergency: int = 6000
    smoothing_window: int = 8


@dataclass
class ZoneConfig:
    name: str
    polygon: list[tuple[int, int]]
    severity_boost: str = "emergency"


@dataclass
class GeofenceConfig:
    zones: list[ZoneConfig] = field(default_factory=list)


@dataclass
class MqttConfig:
    enabled: bool = False
    host: str = "localhost"
    port: int = 1883
    topic: str = "deepgas/alerts"
    client_id: str = "deepgas-mvp"
    username: str | None = None
    password: str | None = None


@dataclass
class TelemetryConfig:
    mqtt: MqttConfig = field(default_factory=MqttConfig)


@dataclass
class UiConfig:
    preview: bool = True
    draw_debug: bool = True


@dataclass
class ReportingConfig:
    enabled: bool = True
    report_path: str = "reports/latest_report.md"
    events_path: str = "reports/latest_events.jsonl"
    csv_path: str = "reports/latest_events.csv"
    summary_path: str = "reports/latest_summary.json"
    charts_dir: str = "reports/latest_charts"
    runs_dir: str = "reports/runs"
    archive_runs: bool = True
    title: str = "DeepGas Simulation Report"


@dataclass
class AppConfig:
    input: InputConfig = field(default_factory=InputConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    geofence: GeofenceConfig = field(default_factory=GeofenceConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AppConfig(
        input=_build_input(raw.get("input", {})),
        detection=DetectionConfig(**raw.get("detection", {})),
        geofence=_build_geofence(raw.get("geofence", {})),
        telemetry=_build_telemetry(raw.get("telemetry", {})),
        ui=UiConfig(**raw.get("ui", {})),
        reporting=ReportingConfig(**raw.get("reporting", {})),
    )


def _build_input(raw: dict[str, Any]) -> InputConfig:
    source = raw.get("source", 0)
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    return InputConfig(
        source=source,
        width=int(raw.get("width", 640)),
        height=int(raw.get("height", 480)),
        fps=int(raw.get("fps", 20)),
    )


def _build_geofence(raw: dict[str, Any]) -> GeofenceConfig:
    zones = []
    for zone in raw.get("zones", []):
        polygon = [tuple(point) for point in zone.get("polygon", [])]
        zones.append(
            ZoneConfig(
                name=zone["name"],
                polygon=polygon,
                severity_boost=zone.get("severity_boost", "emergency"),
            )
        )
    return GeofenceConfig(zones=zones)


def _build_telemetry(raw: dict[str, Any]) -> TelemetryConfig:
    mqtt_raw = raw.get("mqtt", {})
    return TelemetryConfig(mqtt=MqttConfig(**mqtt_raw))
