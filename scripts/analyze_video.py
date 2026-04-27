from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from deepgas.alerting import SEVERITY_ORDER
from deepgas.config import load_config
from deepgas.detection import ThermalLeakDetector
from deepgas.geofence import Geofence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a video with the DeepGas detector.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML configuration.")
    parser.add_argument("--source", default="samples/synthetic-leak.mp4", help="Video path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    detector = ThermalLeakDetector(config.detection, Geofence(config.geofence))
    capture = cv2.VideoCapture(args.source)

    if not capture.isOpened():
        raise SystemExit(f"Unable to open video: {args.source}")

    frames = 0
    alerts = 0
    first_alert_frame = None
    severity_counts = {"notice": 0, "warning": 0, "emergency": 0}
    max_severity = "none"
    last_alert = None

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        frames += 1
        alert, _ = detector.detect(frame)
        if alert is None:
            continue

        alerts += 1
        if first_alert_frame is None:
            first_alert_frame = frames
        severity_counts[alert.severity] += 1
        last_alert = alert
        if SEVERITY_ORDER[alert.severity] > SEVERITY_ORDER[max_severity]:
            max_severity = alert.severity

    capture.release()

    if alerts == 0:
        raise SystemExit(f"No alerts detected in {frames} frames.")

    print(
        "Video analysis passed:",
        f"frames={frames}",
        f"alerts={alerts}",
        f"first_alert_frame={first_alert_frame}",
        f"max_severity={max_severity}",
        f"severity_counts={severity_counts}",
        f"last_centroid={last_alert.centroid if last_alert else '-'}",
    )


if __name__ == "__main__":
    main()
