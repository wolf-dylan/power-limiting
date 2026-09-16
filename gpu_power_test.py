#!/usr/bin/env python3
"""Fail-closed RTX 6000 power-limit test controller."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence


SUPPORTED_NAME = re.compile(r"(?:NVIDIA\s+)?(?:RTX\s+6000\s+Ada|RTX\s+PRO\s+6000)", re.IGNORECASE)
HARD_MAX_TEMPERATURE_C = 80.0
DEFAULT_MAX_TEMPERATURE_C = 75.0
MIN_THERMAL_MARGIN_C = 10.0
STRICT_FACTORY_POWER_FRACTION = 0.90
MAX_IDLE_POWER_W = 100.0
MAX_IDLE_UTILIZATION_PERCENT = 10.0
MAX_COOLDOWN_TEMPERATURE_C = 50.0
MAX_TEST_DURATION_SECONDS = 600.0
MAX_TOTAL_WORKLOAD_SECONDS = 1800.0
MAX_TEST_POINTS = 8
MIN_FREE_OUTPUT_BYTES = 100 * 1024 * 1024
POWER_EXCESS_FRACTION = 0.05
POWER_EXCESS_FLOOR_W = 5.0
WORKLOAD_EXIT_GRACE_SECONDS = 30.0
MAX_POINT_TELEMETRY_BYTES = 100 * 1024 * 1024
PROCESS_TERM_GRACE_SECONDS = 3.0
PROCESS_KILL_GRACE_SECONDS = 2.0
QUERY_FIELDS = (
    "timestamp,index,uuid,name,pstate,temperature.gpu,temperature.gpu.tlimit,temperature.memory,"
    "power.draw,power.limit,enforced.power.limit,clocks.sm,clocks.mem,utilization.gpu,"
    "utilization.memory,memory.used,memory.total,fan.speed,"
    "clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown,"
    "clocks_event_reasons.sw_thermal_slowdown"
)
CSV_COLUMNS = QUERY_FIELDS.split(",")


class SafetyError(RuntimeError):
    """Raised when a test cannot proceed safely."""


class HardwareGuardrailError(SafetyError):
    """Raised for a live reading that requires an immediate stop."""


class WorkloadTerminationError(SafetyError):
    """Raised when the complete workload process group cannot be confirmed stopped."""


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    uuid: str
    min_limit_w: float
    max_limit_w: float
    default_limit_w: float
    current_limit_w: float


def run_command(args: Sequence[str], timeout: float = 15) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SafetyError(f"command failed: {args[0]}: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise SafetyError(f"{' '.join(args)} failed: {detail}")
    return result.stdout.strip()


def parse_number(value: str, field: str) -> float:
    cleaned = value.strip()
    if cleaned in {"", "N/A", "[Not Supported]", "[N/A]"}:
        raise SafetyError(f"required field {field} is unavailable")
    try:
        number = float(cleaned)
    except ValueError as exc:
        raise SafetyError(f"invalid numeric value for {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise SafetyError(f"non-finite value for {field}")
    return number


def query_gpu(gpu: int) -> GPUInfo:
    fields = "index,name,uuid,power.min_limit,power.max_limit,power.default_limit,power.limit"
    output = run_command([
        "nvidia-smi", f"--id={gpu}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"
    ])
    rows = list(csv.reader(output.splitlines()))
    if len(rows) != 1 or len(rows[0]) != 7:
        raise SafetyError("expected exactly one GPU from nvidia-smi")
    row = [item.strip() for item in rows[0]]
    index_number = parse_number(row[0], "index")
    if not index_number.is_integer():
        raise SafetyError("nvidia-smi returned a non-integer GPU index")
    info = GPUInfo(
        index=int(index_number), name=row[1], uuid=row[2],
        min_limit_w=parse_number(row[3], "power.min_limit"),
        max_limit_w=parse_number(row[4], "power.max_limit"),
        default_limit_w=parse_number(row[5], "power.default_limit"),
        current_limit_w=parse_number(row[6], "power.limit"),
    )
    validate_gpu(info)
    return info


def validate_gpu(info: GPUInfo) -> None:
    if not SUPPORTED_NAME.search(info.name):
        raise SafetyError(f"unsupported GPU {info.name!r}; expected RTX 6000 Ada or RTX PRO 6000")
    if not info.uuid.startswith("GPU-"):
        raise SafetyError("nvidia-smi returned an invalid GPU UUID")
    if not (0 < info.min_limit_w <= info.default_limit_w <= info.max_limit_w):
        raise SafetyError("driver reported an inconsistent power-limit range")
    if not (info.min_limit_w <= info.current_limit_w <= info.max_limit_w):
        raise SafetyError("current power limit is outside the driver-reported range")


def validate_limits(info: GPUInfo, limits: Sequence[float]) -> list[float]:
    if not limits:
        raise SafetyError("at least one power limit is required")
    strict_fraction_ceiling = max(info.min_limit_w, info.default_limit_w * STRICT_FACTORY_POWER_FRACTION)
    safe_ceiling = min(info.current_limit_w, strict_fraction_ceiling)
    checked: list[float] = []
    for limit in limits:
        if not math.isfinite(limit):
            raise SafetyError("power limits must be finite")
        if limit < info.min_limit_w or limit > safe_ceiling:
            raise SafetyError(
                f"{limit:g} W is unsafe for this plan; allowed range is "
                f"{info.min_limit_w:g}..{safe_ceiling:g} W (strict 90% factory ceiling, "
                "never above the pre-existing limit)"
            )
        if limit not in checked:
            checked.append(limit)
    return sorted(checked)


def set_power_limit(uuid: str, watts: float) -> None:
    run_command(["nvidia-smi", f"--id={uuid}", f"--power-limit={watts:g}"])


def sensor_row(uuid: str) -> dict[str, str]:
    output = run_command([
        "nvidia-smi", f"--id={uuid}", f"--query-gpu={QUERY_FIELDS}",
        "--format=csv,noheader,nounits",
    ], timeout=3)
    rows = list(csv.reader(output.splitlines()))
    if len(rows) != 1 or len(rows[0]) != len(CSV_COLUMNS):
        raise SafetyError("incomplete or ambiguous sensor response")
    return dict(zip(CSV_COLUMNS, (value.strip() for value in rows[0])))


def validate_live_sensors(row: dict[str, str], expected_uuid: str) -> tuple[float, float]:
    if row["uuid"] != expected_uuid:
        raise SafetyError("GPU identity changed while monitoring")
    temperature = parse_number(row["temperature.gpu"], "temperature.gpu")
    power_draw = parse_number(row["power.draw"], "power.draw")
    parse_number(row["power.limit"], "power.limit")
    parse_number(row["enforced.power.limit"], "enforced.power.limit")
    parse_number(row["temperature.gpu.tlimit"], "temperature.gpu.tlimit")
    parse_number(row["utilization.gpu"], "utilization.gpu")
    parse_number(row["memory.used"], "memory.used")
    if temperature < -10 or power_draw < 0:
        raise SafetyError("sensor returned an implausible value")
    return temperature, power_draw


def validate_hardware_guardrails(row: dict[str, str], max_temperature: float,
                                 expected_limit: float) -> None:
    temperature = parse_number(row["temperature.gpu"], "temperature.gpu")
    thermal_margin = parse_number(row["temperature.gpu.tlimit"], "temperature.gpu.tlimit")
    driver_max_operating = temperature + thermal_margin
    if max_temperature > driver_max_operating - MIN_THERMAL_MARGIN_C:
        raise HardwareGuardrailError(
            f"configured cutoff {max_temperature:g} C lacks a {MIN_THERMAL_MARGIN_C:g} C "
            f"margin to the driver-reported {driver_max_operating:g} C operating threshold"
        )
    requested = parse_number(row["power.limit"], "power.limit")
    enforced = parse_number(row["enforced.power.limit"], "enforced.power.limit")
    if abs(requested - expected_limit) > 1.0:
        raise HardwareGuardrailError(
            f"power limit changed during test: reported {requested:g} W, expected {expected_limit:g} W"
        )
    if enforced > expected_limit + 1.0:
        raise HardwareGuardrailError(
            f"enforced power ceiling {enforced:g} W exceeds requested {expected_limit:g} W"
        )
    for field in (
        "clocks_event_reasons.hw_thermal_slowdown",
        "clocks_event_reasons.hw_power_brake_slowdown",
        "clocks_event_reasons.sw_thermal_slowdown",
    ):
        state = row[field].strip().lower()
        if state != "not active":
            raise HardwareGuardrailError(f"unsafe clock event {field}: {row[field]}")
    fan = parse_number(row["fan.speed"], "fan.speed")
    if temperature >= 60 and fan <= 0:
        raise HardwareGuardrailError("fan reports 0% at elevated GPU temperature")


def active_compute_processes(uuid: str) -> list[dict[str, str]]:
    fields = ("gpu_uuid", "pid", "process_name", "used_memory")
    output = run_command([
        "nvidia-smi", f"--query-compute-apps={','.join(fields)}", "--format=csv,noheader,nounits"
    ], timeout=3)
    if not output:
        return []
    rows = []
    for raw in csv.reader(output.splitlines()):
        if len(raw) != len(fields):
            raise SafetyError("ambiguous compute-process response")
        row = dict(zip(fields, (value.strip() for value in raw)))
        if row["gpu_uuid"] == uuid:
            rows.append(row)
    return rows


def require_idle_exclusive_gpu(
    info: GPUInfo,
    max_temperature: float,
    events: "EventLog",
    samples: int = 3,
    cancel_event: Optional[threading.Event] = None,
    overall_deadline: Optional[float] = None,
) -> None:
    current = query_gpu(info.index)
    if current.uuid != info.uuid:
        raise SafetyError("GPU identity changed before idle preflight")
    for sample in range(samples):
        if cancel_event is not None and cancel_event.is_set():
            raise SafetyError("benchmark cancelled during idle preflight")
        if overall_deadline is not None and time.monotonic() >= overall_deadline:
            raise SafetyError("benchmark reached its overall safety timeout during idle preflight")
        processes = active_compute_processes(info.uuid)
        if processes:
            details = ", ".join(f"PID {item['pid']} ({item['process_name']})" for item in processes)
            raise SafetyError(f"GPU has active compute processes: {details}")
        row = sensor_row(info.uuid)
        temperature, power = validate_live_sensors(row, info.uuid)
        validate_hardware_guardrails(row, max_temperature, current.current_limit_w)
        utilization = parse_number(row["utilization.gpu"], "utilization.gpu")
        if temperature > MAX_COOLDOWN_TEMPERATURE_C:
            raise SafetyError(f"preflight GPU temperature is too high: {temperature:g} C")
        if power > MAX_IDLE_POWER_W:
            raise SafetyError(f"preflight GPU power is too high: {power:g} W")
        if utilization > MAX_IDLE_UTILIZATION_PERCENT:
            raise SafetyError(f"preflight GPU utilization is too high: {utilization:g}%")
        events.write("idle_preflight_sample", sample=sample + 1, temperature_c=temperature,
                     power_w=power, utilization_percent=utilization)
        if sample + 1 < samples:
            if cancel_event is not None:
                cancel_event.wait(1)
            else:
                time.sleep(1)


def require_output_capacity(path: Path) -> None:
    candidate = path.resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    free = shutil.disk_usage(candidate).free
    if free < MIN_FREE_OUTPUT_BYTES:
        raise SafetyError(
            f"output filesystem has only {free / 1024 / 1024:.1f} MiB free; "
            f"at least {MIN_FREE_OUTPUT_BYTES / 1024 / 1024:.0f} MiB is required"
        )


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def write(self, event: str, **details: object) -> None:
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def best_effort_event(event_log: EventLog, event: str, **details: object) -> None:
    """Record cleanup diagnostics without allowing log failure to alter cleanup."""
    try:
        event_log.write(event, **details)
    except Exception:
        pass


class Monitor(threading.Thread):
    def __init__(self, uuid: str, csv_path: Path, event_log: EventLog, stop: threading.Event,
                 interval: float, max_temperature: float, expected_limit: float,
                 reader: Callable[[str], dict[str, str]] = sensor_row,
                 enforce_exclusive: bool = False):
        super().__init__(daemon=True)
        self.uuid = uuid
        self.csv_path = csv_path
        self.event_log = event_log
        self.stop_event = stop
        self.interval = interval
        self.max_temperature = max_temperature
        self.expected_limit = expected_limit
        self.reader = reader
        self.enforce_exclusive = enforce_exclusive
        self.expected_compute_pgid: Optional[int] = None
        self._compute_process_lock = threading.Lock()
        self.failure: Optional[str] = None
        # Set after either one safe sample is flushed to the log or startup has failed.
        self.ready = threading.Event()

    def set_expected_compute_pid(self, pid: int) -> None:
        # Workloads are launched in a new session, so the launcher PID is also
        # the process-group ID. Profilers such as ncu execute the CUDA workload
        # as a child in that same group; allow those children without allowing
        # unrelated GPU work.
        self.expected_compute_pgid = pid

    def begin_compute_process_launch(self) -> None:
        """Exclude monitor process checks until a new process group is registered."""
        self._compute_process_lock.acquire()

    def finish_compute_process_launch(self, pid: int) -> None:
        self.expected_compute_pgid = pid
        self._compute_process_lock.release()

    def cancel_compute_process_launch(self) -> None:
        self._compute_process_lock.release()

    def _expected_compute_process(self, process: dict[str, str]) -> bool:
        if self.expected_compute_pgid is None:
            return False
        try:
            pid = int(process.get("pid", ""))
            return pid > 0 and os.getpgid(pid) == self.expected_compute_pgid
        except (OSError, TypeError, ValueError):
            return False

    def _unexpected_compute_processes(self) -> list[dict[str, str]]:
        with self._compute_process_lock:
            return [
                process for process in active_compute_processes(self.uuid)
                if not self._expected_compute_process(process)
            ]

    def run(self) -> None:
        consecutive_power_excess = 0
        sample_count = 0
        try:
            with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                handle.flush()
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    try:
                        row = self.reader(self.uuid)
                        temperature, power_draw = validate_live_sensors(row, self.uuid)
                        validate_hardware_guardrails(row, self.max_temperature, self.expected_limit)
                        if temperature >= self.max_temperature:
                            raise HardwareGuardrailError(
                                f"GPU temperature {temperature:g} C reached cutoff {self.max_temperature:g} C"
                            )
                        power_tolerance = max(POWER_EXCESS_FLOOR_W,
                                              self.expected_limit * POWER_EXCESS_FRACTION)
                        if power_draw > self.expected_limit + power_tolerance:
                            consecutive_power_excess += 1
                            if consecutive_power_excess >= 2:
                                raise HardwareGuardrailError(
                                    f"sustained power draw {power_draw:g} W exceeds guarded ceiling for "
                                    f"{self.expected_limit:g} W limit"
                                )
                        else:
                            consecutive_power_excess = 0
                        if self.enforce_exclusive:
                            unexpected = self._unexpected_compute_processes()
                            if unexpected:
                                details = ", ".join(
                                    f"PID {process.get('pid', '?')} "
                                    f"({process.get('process_name', '?')})"
                                    for process in unexpected
                                )
                                raise HardwareGuardrailError(
                                    f"unexpected compute process appeared during workload: {details}"
                                )
                        if handle.tell() >= MAX_POINT_TELEMETRY_BYTES:
                            raise SafetyError("point telemetry reached its 100 MiB safety limit")
                        if sample_count % 120 == 0:
                            require_output_capacity(self.csv_path.parent)
                        writer.writerow(row)
                        handle.flush()
                        sample_count += 1
                        self.ready.set()
                    except Exception as exc:  # watchdog converts reader/logging errors into a safe stop
                        message = str(exc)
                        try:
                            self.event_log.write("sensor_error", error=message,
                                                 consecutive=1)
                        except Exception as log_exc:
                            self.failure = f"event logging failed: {log_exc}"
                            self.stop_event.set()
                            break
                        self.failure = message
                        self.stop_event.set()
                        break
                    self.stop_event.wait(max(0.0, self.interval - (time.monotonic() - started)))
        except Exception as exc:
            self.failure = f"telemetry logger failed: {exc}"
            self.stop_event.set()
            try:
                self.event_log.write("telemetry_logger_failed", error=str(exc))
            except Exception:
                pass
        finally:
            self.ready.set()


def wait_until_cool(
    uuid: str,
    maximum: float,
    timeout: float,
    events: EventLog,
    cancel_event: Optional[threading.Event] = None,
    overall_deadline: Optional[float] = None,
) -> None:
    cooldown_deadline = time.monotonic() + timeout
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise SafetyError("benchmark cancelled during cooldown")
        if overall_deadline is not None and time.monotonic() >= overall_deadline:
            raise SafetyError("benchmark reached its overall safety timeout during cooldown")
        row = sensor_row(uuid)
        temperature, power = validate_live_sensors(row, uuid)
        utilization = parse_number(row["utilization.gpu"], "utilization.gpu")
        if (temperature <= maximum and power <= MAX_IDLE_POWER_W
                and utilization <= MAX_IDLE_UTILIZATION_PERCENT):
            return
        if time.monotonic() >= cooldown_deadline:
            raise SafetyError(
                f"GPU did not cool below {maximum:g} C and return to idle before timeout"
            )
        events.write(
            "cooling",
            temperature_c=temperature,
            target_c=maximum,
            power_w=power,
            target_power_w=MAX_IDLE_POWER_W,
            utilization_percent=utilization,
            target_utilization_percent=MAX_IDLE_UTILIZATION_PERCENT,
        )
        wait_seconds = 5.0
        if overall_deadline is not None:
            wait_seconds = min(wait_seconds, max(0.0, overall_deadline - time.monotonic()))
        if cancel_event is not None:
            cancel_event.wait(wait_seconds)
        else:
            time.sleep(wait_seconds)


def _process_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                content = (entry / "stat").read_text(encoding="ascii")
                fields = content[content.rfind(")") + 2:].split()
                state = fields[0]
                process_group = int(fields[2])
            except (FileNotFoundError, PermissionError, IndexError, ValueError):
                continue
            if process_group == pgid and state != "Z":
                return True
        return False
    except OSError:
        # If /proc cannot be inspected, preserve the conservative killpg result.
        return True


def terminate_process(process: subprocess.Popen[str]) -> None:
    """Terminate the entire new-session workload group and verify it is gone."""
    try:
        pgid = process.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            if process.poll() is None:
                process.wait(timeout=2)
            return
        deadline = time.monotonic() + PROCESS_TERM_GRACE_SECONDS
        while _process_group_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _process_group_exists(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise WorkloadTerminationError(
                    "workload leader did not exit after SIGKILL"
                ) from exc
        deadline = time.monotonic() + PROCESS_KILL_GRACE_SECONDS
        while _process_group_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _process_group_exists(pgid):
            raise WorkloadTerminationError("workload process group remains alive after SIGKILL")
    except WorkloadTerminationError:
        raise
    except Exception as exc:
        raise WorkloadTerminationError(
            f"could not verify workload process-group termination: {exc}"
        ) from exc


def workload_environment(uuid: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = uuid
    return environment


def validate_workload_result(path: Path, expected_mode: str) -> dict[str, object]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyError(f"invalid workload result: {exc}") from exc
    required = ("mode", "device_name", "iterations", "elapsed_seconds", "tflops", "checksum", "finite")
    if not isinstance(result, dict) or any(field not in result for field in required):
        raise SafetyError("workload result is missing required fields")
    if (result["mode"] != expected_mode or not isinstance(result["device_name"], str)
            or not SUPPORTED_NAME.search(result["device_name"])):
        raise SafetyError("workload result identity or mode mismatch")
    iterations = result["iterations"]
    measurements = [result[field] for field in ("elapsed_seconds", "tflops", "checksum")]
    if (not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   for value in measurements)):
        raise SafetyError("workload result contains non-numeric measurements")
    numeric = [float(iterations), *(float(value) for value in measurements)]
    if not all(math.isfinite(value) for value in numeric) or numeric[1] <= 0 or numeric[2] <= 0:
        raise SafetyError("workload result contains invalid measurements")
    if result["finite"] is not True:
        raise SafetyError("workload result failed its finite-value check")
    return result


def summarize_workload_sensors(telemetry_path: Path, result: dict[str, object],
                               power_limit_w: float) -> dict[str, object]:
    """Summarize the samples recorded alongside one workload result.

    The raw CSV remains the source of truth. These derived values make each
    result directly comparable across power limits without hiding the samples
    used to calculate them.
    """
    if (isinstance(power_limit_w, bool) or not math.isfinite(power_limit_w)
            or power_limit_w <= 0):
        raise SafetyError("power limit must be a positive finite number")
    try:
        with telemetry_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise SafetyError(f"workload telemetry cannot be read: {exc}") from exc
    if not rows:
        raise SafetyError("workload telemetry contains no samples")

    powers = [parse_number(row["power.draw"], "power.draw") for row in rows]
    temperatures = [parse_number(row["temperature.gpu"], "temperature.gpu") for row in rows]
    utilizations = [parse_number(row["utilization.gpu"], "utilization.gpu") for row in rows]
    average_power = sum(powers) / len(powers)
    average_utilization = sum(utilizations) / len(utilizations)
    tflops = float(result["tflops"])
    return {
        "sensor_samples": len(rows),
        "average_power_w": average_power,
        "peak_power_w": max(powers),
        "average_temperature_c": sum(temperatures) / len(temperatures),
        "peak_temperature_c": max(temperatures),
        "average_gpu_utilization_percent": average_utilization,
        "power_limit_w": power_limit_w,
        "average_power_fraction_of_limit": average_power / power_limit_w,
        # TFLOPS/W measures energy efficiency; TFLOPS per 100 W makes scaling
        # between the selected limits easier to read.
        "tflops_per_watt": tflops / average_power if average_power > 0 else None,
        "tflops_per_100w_of_limit": tflops * 100.0 / power_limit_w,
    }


def write_workload_summary(point_dir: Path, result: dict[str, object],
                           power_limit_w: float) -> dict[str, object]:
    """Attach sensor-derived performance metrics to workload.json."""
    summary = summarize_workload_sensors(point_dir / "telemetry.csv", result, power_limit_w)
    enriched = {**result, **summary}
    (point_dir / "workload.json").write_text(
        json.dumps(enriched, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (point_dir / "sensor_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def verify_applied_limit(gpu: int, expected: float, expected_uuid: str) -> GPUInfo:
    current = query_gpu(gpu)
    if current.uuid != expected_uuid:
        raise SafetyError("GPU identity changed after applying power limit")
    if abs(current.current_limit_w - expected) > 1.0:
        raise SafetyError(f"driver reports {current.current_limit_w:g} W, expected {expected:g} W")
    return current


def run_workload_point(
    info: GPUInfo,
    limit: float,
    workload: str,
    args: argparse.Namespace,
    point_dir: Path,
    events: EventLog,
    *,
    apply_power_limit: bool,
    workload_binary: Optional[Path] = None,
    profile_binary: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
    overall_deadline: Optional[float] = None,
) -> None:
    """Run and monitor one workload at either a new or already-applied limit."""
    if overall_deadline is not None and not math.isfinite(overall_deadline):
        raise SafetyError("overall benchmark deadline must be finite")
    point_dir.mkdir(parents=True, exist_ok=False)
    wait_until_cool(
        info.uuid,
        args.cooldown_temperature,
        args.cooldown_timeout,
        events,
        cancel_event=cancel_event,
        overall_deadline=overall_deadline,
    )
    if cancel_event is not None and cancel_event.is_set():
        raise SafetyError("benchmark cancelled before idle preflight")
    if overall_deadline is not None and time.monotonic() >= overall_deadline:
        raise SafetyError("benchmark reached its overall safety timeout before idle preflight")
    require_idle_exclusive_gpu(
        info,
        args.max_temperature,
        events,
        cancel_event=cancel_event,
        overall_deadline=overall_deadline,
    )
    if cancel_event is not None and cancel_event.is_set():
        raise SafetyError("benchmark cancelled before launch")
    if overall_deadline is not None and time.monotonic() >= overall_deadline:
        raise SafetyError("benchmark reached its overall safety timeout before launch")
    if apply_power_limit:
        set_power_limit(info.uuid, limit)
    verify_applied_limit(info.index, limit, info.uuid)
    events.write(
        "power_limit_applied" if apply_power_limit else "power_limit_verified",
        watts=limit,
        workload=workload,
    )

    stop = threading.Event()
    monitor = Monitor(info.uuid, point_dir / "telemetry.csv", events, stop,
                      args.sample_interval, args.max_temperature, limit,
                      enforce_exclusive=True)
    binary = workload_binary or Path(__file__).parent / "workloads" / "gemm_workload"
    workload_command = [
        str(binary),
        "--mode", workload, "--gpu-index", "0", "--duration", str(args.duration),
        "--matrix-size", str(args.matrix_size), "--precision", args.precision,
        "--output", str(point_dir / "workload.json"),
    ]
    if profile_binary is not None:
        if not profile_binary.is_file() or not os.access(profile_binary, os.X_OK):
            raise SafetyError("Nsight Compute CLI is not installed or executable")
        command = [
            # The benchmark launches two initialization kernels before its
            # repeated GEMM. Skip those so the report describes the workload,
            # then collect only one full replay instead of every iteration.
            str(profile_binary), "--set", "full", "--launch-skip", "2",
            "--launch-count", "1",
            "--target-processes", "all",
            "--export", str(point_dir / f"{workload}.ncu-rep"), "--force-overwrite",
            *workload_command,
        ]
    else:
        command = workload_command
    process: Optional[subprocess.Popen[str]] = None
    with (point_dir / "workload.stdout.log").open("w", encoding="utf-8") as stdout, \
         (point_dir / "workload.stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            monitor.start()
            ready_deadline = time.monotonic() + 20
            while not monitor.ready.wait(timeout=0.25):
                if cancel_event is not None and cancel_event.is_set():
                    raise SafetyError("benchmark cancelled during monitor startup")
                if overall_deadline is not None and time.monotonic() >= overall_deadline:
                    raise SafetyError(
                        "benchmark reached its overall safety timeout during monitor startup"
                    )
                if time.monotonic() >= ready_deadline:
                    raise SafetyError(
                        "sensor monitor did not produce an initial sample within 20 seconds"
                    )
            if monitor.failure or stop.is_set():
                raise SafetyError(monitor.failure or "sensor monitor stopped during startup")
            processes = active_compute_processes(info.uuid)
            if processes:
                details = ", ".join(f"PID {item['pid']} ({item['process_name']})" for item in processes)
                raise SafetyError(f"GPU acquired by another compute process before launch: {details}")
            if monitor.failure or stop.is_set():
                raise SafetyError(monitor.failure or "sensor monitor stopped before workload launch")
            if cancel_event is not None and cancel_event.is_set():
                raise SafetyError("benchmark cancelled immediately before launch")
            if overall_deadline is not None and time.monotonic() >= overall_deadline:
                raise SafetyError("benchmark reached its overall safety timeout before launch")
            old_mask = None
            monitor.begin_compute_process_launch()
            registration_open = True
            try:
                if hasattr(signal, "pthread_sigmask"):
                    old_mask = signal.pthread_sigmask(
                        signal.SIG_BLOCK, (signal.SIGINT, signal.SIGTERM)
                    )
                process = subprocess.Popen(
                    command, stdout=stdout, stderr=stderr, text=True, start_new_session=True,
                    env=workload_environment(info.uuid),
                )
                monitor.finish_compute_process_launch(process.pid)
                registration_open = False
            finally:
                if registration_open:
                    monitor.cancel_compute_process_launch()
                if old_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            workload_deadline = time.monotonic() + args.duration + WORKLOAD_EXIT_GRACE_SECONDS
            while process.poll() is None and not stop.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    raise SafetyError("benchmark cancelled by emergency stop")
                now = time.monotonic()
                if now >= workload_deadline:
                    raise SafetyError("workload exceeded its duration and exit grace period")
                if overall_deadline is not None and now >= overall_deadline:
                    raise SafetyError("benchmark reached its overall safety timeout")
                stop.wait(0.25)
            if stop.is_set():
                terminate_process(process)
            return_code = process.wait()
        finally:
            stop.set()
            cleanup_error = None
            if process is not None:
                try:
                    terminate_process(process)
                except Exception as exc:
                    cleanup_error = exc
            if monitor.ident is not None:
                monitor.join(timeout=max(5.0, args.sample_interval * 2))
            if cleanup_error is not None:
                raise cleanup_error
    if monitor.is_alive():
        raise SafetyError("sensor monitor did not stop")
    if monitor.failure:
        raise SafetyError(monitor.failure)
    if return_code != 0:
        raise SafetyError(f"{workload} workload failed with exit code {return_code}")
    result = validate_workload_result(point_dir / "workload.json", workload)
    summary = write_workload_summary(point_dir, result, limit)
    events.write(
        "workload_metrics",
        workload=workload,
        average_power_w=summary["average_power_w"],
        average_power_fraction_of_limit=summary["average_power_fraction_of_limit"],
        tflops_per_watt=summary["tflops_per_watt"],
        tflops_per_100w_of_limit=summary["tflops_per_100w_of_limit"],
    )
    events.write("test_point_complete", watts=limit, workload=workload)


def run_point(info: GPUInfo, limit: float, workload: str, args: argparse.Namespace,
              point_dir: Path, events: EventLog) -> None:
    run_workload_point(
        info,
        limit,
        workload,
        args,
        point_dir,
        events,
        apply_power_limit=True,
    )


def parse_limits(text: str) -> list[float]:
    try:
        return [float(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("power limits must be comma-separated numbers") from exc


def parse_workloads(text: str) -> list[str]:
    values = [item.strip().lower() for item in text.split(",") if item.strip()]
    if not values or any(item not in {"cuda", "tensor"} for item in values):
        raise argparse.ArgumentTypeError("workloads must be cuda, tensor, or cuda,tensor")
    return list(dict.fromkeys(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="validate and display one GPU")
    probe.add_argument("--gpu", type=int, required=True)
    run = sub.add_parser("run", help="run guarded power-limit test points")
    run.add_argument("--gpu", type=int, required=True)
    run.add_argument("--power-limits", type=parse_limits, required=True)
    run.add_argument("--workloads", type=parse_workloads, default=["cuda", "tensor"])
    run.add_argument("--duration", type=float, default=120)
    run.add_argument("--matrix-size", type=int, default=4096)
    run.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    run.add_argument("--sample-interval", type=float, default=0.5)
    run.add_argument("--max-temperature", type=float, default=DEFAULT_MAX_TEMPERATURE_C)
    run.add_argument("--cooldown-temperature", type=float, default=45)
    run.add_argument("--cooldown-timeout", type=float, default=600)
    run.add_argument("--output-dir", type=Path, default=Path("results"))
    run.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    numeric_values = (
        args.duration,
        args.sample_interval,
        args.max_temperature,
        args.cooldown_temperature,
        args.cooldown_timeout,
    )
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in numeric_values):
        raise SafetyError("all numeric test settings must be finite numbers")
    if args.duration < 10 or args.duration > MAX_TEST_DURATION_SECONDS:
        raise SafetyError(f"duration must be 10..{MAX_TEST_DURATION_SECONDS:g} s")
    if args.sample_interval < 0.2 or args.sample_interval > 1.0:
        raise SafetyError("sample interval must be 0.2..1.0 s")
    if args.matrix_size < 256 or args.matrix_size > 8192:
        raise SafetyError("matrix size must be between 256 and 8192")
    if not (30 <= args.max_temperature <= HARD_MAX_TEMPERATURE_C):
        raise SafetyError(f"max temperature must be 30..{HARD_MAX_TEMPERATURE_C:g} C")
    if not (0 <= args.cooldown_temperature <= MAX_COOLDOWN_TEMPERATURE_C and
            args.cooldown_temperature < args.max_temperature):
        raise SafetyError(
            f"cooldown temperature must be below max temperature and no higher than "
            f"{MAX_COOLDOWN_TEMPERATURE_C:g} C"
        )
    if args.cooldown_timeout < 30 or args.cooldown_timeout > 3600:
        raise SafetyError("cooldown timeout must be 30..3600 s")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        info = query_gpu(args.gpu)
        if args.command == "probe":
            print(json.dumps(asdict(info), indent=2))
            row = sensor_row(info.uuid)
            temperature, power = validate_live_sensors(row, info.uuid)
            print(json.dumps({"temperature_c": temperature, "power_draw_w": power}, indent=2))
            return 0

        validate_args(args)
        limits = validate_limits(info, args.power_limits)
        point_count = len(limits) * len(args.workloads)
        if point_count > MAX_TEST_POINTS:
            raise SafetyError(f"test plan has {point_count} points; maximum is {MAX_TEST_POINTS}")
        if point_count * args.duration > MAX_TOTAL_WORKLOAD_SECONDS:
            raise SafetyError(
                f"test plan has {point_count * args.duration:g} workload-seconds; "
                f"maximum is {MAX_TOTAL_WORKLOAD_SECONDS:g}"
            )
        plan = {"gpu": asdict(info), "limits_w": limits, "workloads": args.workloads,
                "duration_s": args.duration, "max_temperature_c": args.max_temperature,
                "strict_power_ceiling_w": min(
                    info.current_limit_w,
                    max(info.min_limit_w, info.default_limit_w * STRICT_FACTORY_POWER_FRACTION),
                )}
        if args.dry_run:
            row = sensor_row(info.uuid)
            validate_live_sensors(row, info.uuid)
            validate_hardware_guardrails(row, args.max_temperature, info.current_limit_w)
            print(json.dumps({"dry_run": True, "validated_plan": plan}, indent=2))
            return 0

        if hasattr(os, "geteuid") and os.geteuid() != 0:
            raise SafetyError(
                "live power-limit tests require administrator privileges on this host; "
                "rerun the validated command with sudo"
            )
        workload_binary = Path(__file__).parent / "workloads" / "gemm_workload"
        if not workload_binary.is_file() or not os.access(workload_binary, os.X_OK):
            raise SafetyError("native workload is not built; run `make` before a live test")
        require_output_capacity(args.output_dir)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = args.output_dir.resolve() / f"run-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        events = EventLog(run_dir / "events.jsonl")
        events.write("run_started", pid=os.getpid(), original_limit_w=info.current_limit_w)

        received_signal: Optional[int] = None

        def request_stop(signum: int, _frame: object) -> None:
            nonlocal received_signal
            # Avoid file IO and locks in a signal handler; the normal abort path logs it.
            if received_signal is not None:
                return
            received_signal = signum
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise KeyboardInterrupt

        previous_sigint = signal.getsignal(signal.SIGINT)
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        failure: Optional[BaseException] = None
        power_limit_may_have_changed = False
        restore_failure: Optional[Exception] = None
        try:
            try:
                for limit in limits:
                    for workload in args.workloads:
                        point = run_dir / f"{limit:g}W-{workload}"
                        # Mark before the call: a tool can apply a setting yet fail while reporting it.
                        power_limit_may_have_changed = True
                        run_point(info, limit, workload, args, point, events)
            except BaseException as exc:
                failure = exc
                best_effort_event(events, "run_aborted", error=str(exc), signal=received_signal)
            finally:
                # Once workloads are stopped, do not allow another signal to interrupt restoration.
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                if power_limit_may_have_changed:
                    if isinstance(failure, WorkloadTerminationError):
                        restore_failure = SafetyError(
                            "workload process group is not confirmed stopped; refusing to raise "
                            "the power limit until it is stopped"
                        )
                        best_effort_event(
                            events, "CRITICAL_restore_deferred", error=str(restore_failure)
                        )
                    else:
                        try:
                            current = verify_applied_limit(info.index, info.current_limit_w, info.uuid)
                        except Exception:
                            try:
                                set_power_limit(info.uuid, info.current_limit_w)
                                verify_applied_limit(info.index, info.current_limit_w, info.uuid)
                            except Exception as restore_exc:
                                restore_failure = restore_exc
                                best_effort_event(
                                    events, "CRITICAL_restore_failed", error=str(restore_exc)
                                )
                            else:
                                best_effort_event(
                                    events, "original_power_limit_restored",
                                    watts=info.current_limit_w,
                                )
                        else:
                            best_effort_event(
                                events, "original_power_limit_already_set",
                                watts=current.current_limit_w,
                            )
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            signal.signal(signal.SIGTERM, previous_sigterm)
        if restore_failure is not None:
            print(f"CRITICAL: could not verify power-limit restoration: {restore_failure}", file=sys.stderr)
            return 3
        if failure:
            raise SafetyError(str(failure))
        events.write("run_complete")
        print(f"Results: {run_dir}")
        return 0
    except (SafetyError, KeyboardInterrupt, OSError) as exc:
        print(f"SAFE STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
