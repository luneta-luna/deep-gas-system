from __future__ import annotations

import cv2
import numpy as np

from deepgas.config import GeofenceConfig, ZoneConfig


class Geofence:
    def __init__(self, config: GeofenceConfig) -> None:
        self.zones = config.zones

    def matching_zones(self, point: tuple[int, int]) -> list[ZoneConfig]:
        matches = []
        for zone in self.zones:
            contour = np.array(zone.polygon, dtype=np.int32)
            if cv2.pointPolygonTest(contour, point, False) >= 0:
                matches.append(zone)
        return matches

    def draw(self, frame: np.ndarray) -> None:
        for zone in self.zones:
            contour = np.array(zone.polygon, dtype=np.int32)
            cv2.polylines(frame, [contour], isClosed=True, color=(0, 165, 255), thickness=2)
            if zone.polygon:
                cv2.putText(
                    frame,
                    zone.name,
                    zone.polygon[0],
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    1,
                    cv2.LINE_AA,
                )

