from __future__ import annotations

from collections import deque
from dataclasses import dataclass


SEVERITY_ORDER = {
    "none": 0,
    "notice": 1,
    "warning": 2,
    "emergency": 3,
}


@dataclass(frozen=True)
class LeakAlert:
    timestamp: float
    severity: str
    area_px: float
    bbox: tuple[int, int, int, int]
    centroid: tuple[int, int]
    flow_magnitude: float
    zones: list[str]


class MovingAverage:
    def __init__(self, size: int) -> None:
        self.values: deque[float] = deque(maxlen=max(1, size))

    def update(self, value: float) -> float:
        self.values.append(value)
        return sum(self.values) / len(self.values)


def max_severity(left: str, right: str) -> str:
    return left if SEVERITY_ORDER[left] >= SEVERITY_ORDER[right] else right

