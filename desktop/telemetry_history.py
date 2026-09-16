"""Bounded in-memory telemetry history for the desktop graph."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TelemetrySample:
    timestamp: float
    temperature_c: float
    power_w: float
    utilization_percent: float
    memory_clock_mhz: float
    power_limit_w: float


class TelemetryHistory:
    """Keep a bounded, validated sequence of samples for UI rendering."""

    def __init__(self, max_samples: int = 120) -> None:
        if max_samples < 2:
            raise ValueError("telemetry history requires at least two samples")
        self._samples: deque[TelemetrySample] = deque(maxlen=max_samples)

    def append(self, timestamp: float, temperature_c: float, power_w: float,
               utilization_percent: float, memory_clock_mhz: float,
               power_limit_w: float) -> TelemetrySample:
        values = (
            timestamp, temperature_c, power_w, utilization_percent,
            memory_clock_mhz, power_limit_w,
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in values):
            raise ValueError("telemetry graph values must be finite numbers")
        if (timestamp < 0 or temperature_c < -10 or power_w < 0
                or memory_clock_mhz < 0 or power_limit_w <= 0):
            raise ValueError("telemetry graph values are outside their valid range")
        if utilization_percent < 0 or utilization_percent > 100:
            raise ValueError("GPU utilization must be between 0 and 100 percent")
        sample = TelemetrySample(
            float(timestamp), float(temperature_c), float(power_w),
            float(utilization_percent), float(memory_clock_mhz), float(power_limit_w),
        )
        self._samples.append(sample)
        return sample

    def snapshot(self) -> tuple[TelemetrySample, ...]:
        return tuple(self._samples)

    def __len__(self) -> int:
        return len(self._samples)
