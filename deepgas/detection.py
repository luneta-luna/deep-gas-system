from __future__ import annotations

import time

import cv2
import numpy as np

from deepgas.alerting import LeakAlert, MovingAverage, max_severity
from deepgas.config import DetectionConfig
from deepgas.geofence import Geofence


class ThermalLeakDetector:
    def __init__(self, config: DetectionConfig, geofence: Geofence) -> None:
        self.config = config
        self.geofence = geofence
        self.background = cv2.createBackgroundSubtractorMOG2(
            history=config.background_history,
            varThreshold=config.background_threshold,
            detectShadows=False,
        )
        self.area_average = MovingAverage(config.smoothing_window)
        self.previous_gray: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> tuple[LeakAlert | None, np.ndarray]:
        gray = self._to_gray(frame)
        gray = self._blur(gray)

        mask = self.background.apply(gray, learningRate=self.config.learning_rate)
        mask = self._clean_mask(mask)

        contour = self._largest_contour(mask)
        flow_magnitude = self._flow_magnitude(gray, mask)
        self.previous_gray = gray

        if contour is None:
            return None, mask

        area = cv2.contourArea(contour)
        smoothed_area = self.area_average.update(area)
        if smoothed_area < self.config.min_area_px:
            return None, mask

        if flow_magnitude < self.config.optical_flow_min_magnitude:
            return None, mask

        x, y, w, h = cv2.boundingRect(contour)
        centroid = (x + w // 2, y + h // 2)
        zones = self.geofence.matching_zones(centroid)
        severity = self._severity(smoothed_area)

        for zone in zones:
            severity = max_severity(severity, zone.severity_boost)

        alert = LeakAlert(
            timestamp=time.time(),
            severity=severity,
            area_px=smoothed_area,
            bbox=(x, y, w, h),
            centroid=centroid,
            flow_magnitude=flow_magnitude,
            zones=[zone.name for zone in zones],
        )
        return alert, mask

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _blur(self, gray: np.ndarray) -> np.ndarray:
        kernel = self.config.blur_kernel
        if kernel <= 1:
            return gray
        if kernel % 2 == 0:
            kernel += 1
        return cv2.GaussianBlur(gray, (kernel, kernel), 0)

    def _clean_mask(self, mask: np.ndarray) -> np.ndarray:
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)

    def _largest_contour(self, mask: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    def _flow_magnitude(self, gray: np.ndarray, mask: np.ndarray) -> float:
        if self.previous_gray is None:
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            self.previous_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        active = magnitude[mask > 0]
        if active.size == 0:
            return 0.0
        return float(np.mean(active))

    def _severity(self, area_px: float) -> str:
        if area_px >= self.config.severity_area_emergency:
            return "emergency"
        if area_px >= self.config.severity_area_warning:
            return "warning"
        return "notice"

