from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cv2

from deepgas.config import load_config
from deepgas.detection import ThermalLeakDetector
from deepgas.geofence import Geofence


def synthetic_frame(index: int) -> np.ndarray:
    frame = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(frame, (80, 90), (220, 360), 42, -1)
    cv2.rectangle(frame, (300, 120), (370, 420), 58, -1)

    center = (160 + index * 9, 240 + index * 2)
    cv2.circle(frame, center, 34 + index // 2, 180, -1)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def main() -> None:
    config = load_config("config/default.yaml")
    config.detection.min_area_px = 150
    config.detection.optical_flow_min_magnitude = 0.01

    detector = ThermalLeakDetector(config.detection, Geofence(config.geofence))
    alerts = []

    for index in range(28):
        alert, _ = detector.detect(synthetic_frame(index))
        if alert is not None:
            alerts.append(alert)

    if not alerts:
        raise SystemExit("Smoke test failed: no synthetic leak alert was produced.")

    latest = alerts[-1]
    print(
        "Smoke test passed:",
        f"severity={latest.severity}",
        f"area={latest.area_px:.1f}",
        f"centroid={latest.centroid}",
    )


if __name__ == "__main__":
    main()
