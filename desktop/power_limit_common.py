"""Shared safety policy for the RTX power-limit desktop application."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Callable


try:
    from gpu_power_test import (
        DEFAULT_MAX_TEMPERATURE_C,
        GPUInfo,
        MAX_COOLDOWN_TEMPERATURE_C,
        MAX_IDLE_POWER_W,
        MAX_IDLE_UTILIZATION_PERCENT,
        SafetyError,
        active_compute_processes,
        parse_number,
        query_gpu,
        sensor_row,
        validate_hardware_guardrails,
        validate_live_sensors,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_power_test import (  # type: ignore[no-redef]
        DEFAULT_MAX_TEMPERATURE_C,
        GPUInfo,
        MAX_COOLDOWN_TEMPERATURE_C,
        MAX_IDLE_POWER_W,
        MAX_IDLE_UTILIZATION_PERCENT,
        SafetyError,
        active_compute_processes,
        parse_number,
        query_gpu,
        sensor_row,
        validate_hardware_guardrails,
        validate_live_sensors,
    )


def safe_ceiling(info: GPUInfo) -> float:
    """Return the driver's factory ceiling for the desktop control."""
    # The desktop control may select the full factory/default limit. The
    # minimum remains the driver-reported minimum; don't use the current
    # limit here because that would prevent raising a limit after lowering it.
    return min(info.max_limit_w, info.default_limit_w)


def validate_desktop_limit(info: GPUInfo, watts: float) -> float:
    """Validate a requested limit independently of the currently applied cap."""
    if isinstance(watts, bool) or not isinstance(watts, (int, float)) or not math.isfinite(watts):
        raise SafetyError("power limit must be a finite number")
    ceiling = safe_ceiling(info)
    if watts < info.min_limit_w or watts > ceiling:
        raise SafetyError(
            f"allowed range is {info.min_limit_w:g}..{ceiling:g} W "
            "(driver minimum through the driver's factory ceiling)"
        )
    return float(watts)


def preflight_power_change(
    info: GPUInfo,
    samples: int = 3,
    delay: float = 1.0,
    reader: Callable[[str], dict[str, str]] = sensor_row,
) -> list[dict[str, str]]:
    """Require three safe, idle samples immediately before a limit change."""
    if samples != 3:
        raise SafetyError("desktop power changes require exactly three preflight samples")
    current = query_gpu(info.index)
    if current.uuid != info.uuid:
        raise SafetyError("GPU identity changed before power-limit preflight")
    readings = []
    for position in range(samples):
        processes = active_compute_processes(info.uuid)
        if processes:
            raise SafetyError("active compute processes prevent a power-limit change")
        row = reader(info.uuid)
        temperature, power = validate_live_sensors(row, info.uuid)
        validate_hardware_guardrails(row, DEFAULT_MAX_TEMPERATURE_C, current.current_limit_w)
        utilization = parse_number(row["utilization.gpu"], "utilization.gpu")
        if temperature > MAX_COOLDOWN_TEMPERATURE_C:
            raise SafetyError(f"GPU temperature is too high: {temperature:g} C")
        if power > MAX_IDLE_POWER_W:
            raise SafetyError(f"GPU idle power is too high: {power:g} W")
        if utilization > MAX_IDLE_UTILIZATION_PERCENT:
            raise SafetyError(f"GPU utilization is too high: {utilization:g}%")
        readings.append(row)
        if position + 1 < samples:
            time.sleep(delay)
    return readings


def final_power_change_check(info: GPUInfo) -> GPUInfo:
    """Repeat identity, process, and sensor checks immediately before a driver write."""
    current = query_gpu(info.index)
    if current.uuid != info.uuid or abs(current.current_limit_w - info.current_limit_w) > 1.0:
        raise SafetyError("GPU identity or power limit changed after preflight")
    if active_compute_processes(info.uuid):
        raise SafetyError("active compute processes appeared after preflight")
    row = sensor_row(info.uuid)
    temperature, power = validate_live_sensors(row, info.uuid)
    validate_hardware_guardrails(row, DEFAULT_MAX_TEMPERATURE_C, current.current_limit_w)
    utilization = parse_number(row["utilization.gpu"], "utilization.gpu")
    if temperature > MAX_COOLDOWN_TEMPERATURE_C:
        raise SafetyError(f"GPU temperature rose after preflight: {temperature:g} C")
    if power > MAX_IDLE_POWER_W:
        raise SafetyError(f"GPU power rose after preflight: {power:g} W")
    if utilization > MAX_IDLE_UTILIZATION_PERCENT:
        raise SafetyError(f"GPU utilization rose after preflight: {utilization:g}%")
    return current


def validate_helper_payload(info: GPUInfo, target: float, payload: object,
                            leased: bool) -> dict[str, object]:
    """Validate every untrusted field returned by the privileged helper."""
    if not isinstance(payload, dict):
        raise SafetyError("helper returned a non-object response")
    required = ("gpu_uuid", "previous_limit_w", "applied_limit_w", "changed")
    if any(field not in payload for field in required):
        raise SafetyError("helper response is missing required fields")
    if payload["gpu_uuid"] != info.uuid or not isinstance(payload["changed"], bool):
        raise SafetyError("helper response identity or state is invalid")
    for field in ("previous_limit_w", "applied_limit_w"):
        value = payload[field]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))):
            raise SafetyError(f"helper response {field} is invalid")
    previous = float(payload["previous_limit_w"])
    applied = float(payload["applied_limit_w"])
    if not info.min_limit_w <= previous <= info.max_limit_w:
        raise SafetyError("helper response previous limit is outside the driver range")
    if abs(applied - target) > 1.0:
        raise SafetyError("helper response does not match the requested limit")
    if leased and payload.get("phase") != "applied":
        raise SafetyError("helper did not establish a temporary lease")
    return payload
