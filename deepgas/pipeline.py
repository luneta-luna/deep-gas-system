from __future__ import annotations

import logging

import cv2

from deepgas.alerting import LeakAlert
from deepgas.config import AppConfig
from deepgas.detection import ThermalLeakDetector
from deepgas.geofence import Geofence
from deepgas.reporting import ReportRecorder
from deepgas.telemetry import MqttTelemetry

LOGGER = logging.getLogger(__name__)


class DeepGasPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.geofence = Geofence(config.geofence)
        self.detector = ThermalLeakDetector(config.detection, self.geofence)
        self.telemetry = MqttTelemetry(config.telemetry.mqtt)
        self.reporter = ReportRecorder(config.reporting, config.input.source)

    def run(self) -> None:
        capture = cv2.VideoCapture(self.config.input.source)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.input.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.input.height)
        capture.set(cv2.CAP_PROP_FPS, self.config.input.fps)

        if not capture.isOpened():
            raise RuntimeError(f"Unable to open input source: {self.config.input.source}")

        self.telemetry.connect()
        LOGGER.info("DeepGas pipeline started")

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    LOGGER.info("Input stream ended")
                    break

                alert, mask = self.detector.detect(frame)
                if alert:
                    self._handle_alert(alert)

                if self.config.ui.preview:
                    display = self._draw_debug(frame.copy(), mask, alert)
                    cv2.imshow("DeepGas", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            capture.release()
            self.telemetry.close()
            self.reporter.close()
            if self.config.ui.preview:
                cv2.destroyAllWindows()

    def _handle_alert(self, alert: LeakAlert) -> None:
        LOGGER.warning(
            "Leak %s area=%.1f centroid=%s flow=%.2f zones=%s",
            alert.severity,
            alert.area_px,
            alert.centroid,
            alert.flow_magnitude,
            ",".join(alert.zones) or "-",
        )
        self.telemetry.publish(alert)
        self.reporter.record(alert)

    def _draw_debug(self, frame, mask, alert: LeakAlert | None):
        if self.config.ui.draw_debug:
            self.geofence.draw(frame)

        if alert:
            x, y, w, h = alert.bbox
            color = (0, 0, 255) if alert.severity == "emergency" else (0, 255, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(frame, alert.centroid, 4, color, -1)
            cv2.putText(
                frame,
                f"{alert.severity.upper()} area={alert.area_px:.0f}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        if self.config.ui.draw_debug:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            return cv2.addWeighted(frame, 0.8, mask_bgr, 0.2, 0)
        return frame
