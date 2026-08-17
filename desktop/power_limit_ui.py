#!/usr/bin/python3
"""GTK desktop control and telemetry logger for guarded RTX power limits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import select
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk  # noqa: E402

from power_limit_common import (
    DEFAULT_MAX_TEMPERATURE_C,
    SafetyError,
    parse_number,
    query_gpu,
    safe_ceiling,
    sensor_row,
    validate_desktop_limit,
    validate_helper_payload,
    validate_hardware_guardrails,
    validate_live_sensors,
)
from gpu_power_test import (
    CSV_COLUMNS,
    EventLog,
    require_output_capacity,
    run_workload_point,
)


HELPER = Path("/usr/libexec/rtx-power-limiting/power_limit_helper.py")
BENCHMARK = Path("/usr/libexec/rtx-power-limiting/gemm_workload")
REFRESH_SECONDS = 1
MAX_SESSION_LOG_BYTES = 100 * 1024 * 1024
BENCHMARK_DURATION_SECONDS = 60
BENCHMARK_MATRIX_SIZE = 4096
BENCHMARK_OVERALL_TIMEOUT_SECONDS = 300
BENCHMARK_LEASE_SECONDS = 360
CONTROL_LEASE_SECONDS = 900
LEASE_RESTORE_WAIT_SECONDS = 1020
HELPER_START_TIMEOUT_SECONDS = 120


class SessionLog:
    def __init__(self) -> None:
        state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        root = state_home / "rtx-power-limiter"
        require_output_capacity(root)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.directory = root / stamp
        self.directory.mkdir(parents=True, exist_ok=False)
        self.telemetry_path = self.directory / "telemetry.csv"
        self.events_path = self.directory / "events.jsonl"
        self.lock = threading.Lock()
        self.sample_count = 0
        with self.telemetry_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=CSV_COLUMNS).writeheader()

    def sensor(self, row: dict[str, str]) -> None:
        with self.lock:
            if self.telemetry_path.stat().st_size >= MAX_SESSION_LOG_BYTES:
                raise SafetyError("session telemetry reached its 100 MiB safety limit")
            if self.sample_count % 60 == 0:
                require_output_capacity(self.directory)
            with self.telemetry_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writerow(row)
                handle.flush()
            self.sample_count += 1

    def event(self, event: str, **details: object) -> None:
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with self.lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()


class PowerLimitWindow(Gtk.Window):
    def __init__(self, gpu_index: int):
        super().__init__(title="RTX Power Limiter")
        self.gpu_index = gpu_index
        self.info = None
        self.refreshing = False
        self.applying = False
        self.benchmarking = False
        self.lease_active = False
        self.benchmark_stop = threading.Event()
        self.lease_release = threading.Event()
        self.lease_restored = threading.Event()
        self.lease_result = None
        self.lease_error = None
        self.closing = False
        self.log = SessionLog()
        self.log.event("application_started", gpu_index=gpu_index)

        self.set_border_width(18)
        self.set_default_size(660, 480)
        self.connect("destroy", self._on_destroy)
        self.connect("delete-event", self._on_delete)

        grid = Gtk.Grid(column_spacing=14, row_spacing=12)
        self.add(grid)
        self.labels: dict[str, Gtk.Label] = {}
        for row, (key, title) in enumerate((
            ("gpu", "GPU"), ("temperature", "Temperature"), ("power", "Power draw"),
            ("utilization", "GPU utilization"), ("limit", "Current limit"),
            ("range", "Allowed UI range"), ("log", "Session log"),
        )):
            heading = Gtk.Label(label=title, xalign=0)
            heading.get_style_context().add_class("dim-label")
            value = Gtk.Label(label="Waiting for telemetry…", xalign=0)
            value.set_selectable(key == "log")
            grid.attach(heading, 0, row, 1, 1)
            grid.attach(value, 1, row, 3, 1)
            self.labels[key] = value

        control_row = len(self.labels)
        grid.attach(Gtk.Label(label="Requested limit", xalign=0), 0, control_row, 1, 1)
        self.adjustment = Gtk.Adjustment(
            value=300, lower=150, upper=540,
            step_increment=5, page_increment=25, page_size=0,
        )
        self.watts = Gtk.SpinButton(adjustment=self.adjustment, climb_rate=5, digits=0)
        self.watts.set_numeric(True)
        grid.attach(self.watts, 1, control_row, 1, 1)
        grid.attach(Gtk.Label(label="W", xalign=0), 2, control_row, 1, 1)

        presets = Gtk.Box(spacing=6)
        self.preset_buttons = []
        for title, fraction in (("Low", 0.50), ("Balanced", 0.67), ("Max safe", 0.90)):
            button = Gtk.Button(label=title)
            button.connect("clicked", self._preset, fraction)
            presets.pack_start(button, False, False, 0)
            self.preset_buttons.append(button)
        grid.attach(presets, 1, control_row + 1, 3, 1)

        self.benchmark_toggle = Gtk.CheckButton(
            label="Run CUDA and tensor benchmarks after applying (60 seconds each)"
        )
        self.benchmark_toggle.set_sensitive(BENCHMARK.is_file() and os.access(BENCHMARK, os.X_OK))
        self.benchmark_toggle.connect("toggled", self._benchmark_toggled)
        if not self.benchmark_toggle.get_sensitive():
            self.benchmark_toggle.set_tooltip_text(
                "The benchmark is not installed. Build with make, then rerun the installer."
            )
        grid.attach(self.benchmark_toggle, 1, control_row + 2, 3, 1)

        grid.attach(Gtk.Label(label="Benchmark folder", xalign=0), 0, control_row + 3, 1, 1)
        self.benchmark_folder = Gtk.FileChooserButton(
            title="Choose benchmark results folder",
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        self.benchmark_folder.set_filename(str(Path.home()))
        self.benchmark_folder.set_sensitive(False)
        grid.attach(self.benchmark_folder, 1, control_row + 3, 3, 1)

        self.apply_button = Gtk.Button(label="Apply power limit")
        self.apply_button.set_sensitive(False)
        self.apply_button.connect("clicked", self._confirm_apply)
        grid.attach(self.apply_button, 1, control_row + 4, 1, 1)

        self.stop_button = Gtk.Button(label="Emergency stop benchmark")
        self.stop_button.set_sensitive(False)
        self.stop_button.connect("clicked", self._emergency_stop)
        grid.attach(self.stop_button, 2, control_row + 4, 2, 1)

        self.status = Gtk.Label(label="Starting fail-closed telemetry checks…", xalign=0)
        self.status.set_line_wrap(True)
        grid.attach(self.status, 0, control_row + 5, 4, 1)
        self.labels["log"].set_text(str(self.log.directory))

        GLib.timeout_add_seconds(REFRESH_SECONDS, self._schedule_refresh)
        self._schedule_refresh()

    def _on_destroy(self, *_args: object) -> None:
        self.benchmark_stop.set()
        self.lease_release.set()
        try:
            self.log.event("application_closed")
        except Exception:
            pass
        Gtk.main_quit()

    def _on_delete(self, *_args: object) -> bool:
        if not self.benchmarking and not self.applying and not self.lease_active:
            return False
        self.closing = True
        self.benchmark_stop.set()
        self.lease_release.set()
        self.stop_button.set_sensitive(False)
        self.status.set_text(
            "Finishing the guarded operation and restoring any temporary limit before exit…"
        )
        return True

    def _emergency_stop(self, _button: Gtk.Button) -> None:
        if not self.benchmarking and not self.lease_active:
            return
        if self.lease_error and not self.applying and not self.benchmarking:
            self.status.set_text("Retrying root-owned power-limit recovery…")
            self.stop_button.set_sensitive(False)
            threading.Thread(target=self._recover_worker, daemon=True).start()
            return
        self.benchmark_stop.set()
        self.lease_release.set()
        self.stop_button.set_sensitive(False)
        self.status.set_text("Stop requested. Terminating any workload and restoring power limit…")
        try:
            self.log.event("benchmark_emergency_stop_requested")
        except Exception:
            pass

    def _preset(self, _button: Gtk.Button, fraction: float) -> None:
        if self.info is None:
            return
        target = max(self.info.min_limit_w, self.info.default_limit_w * fraction)
        self.watts.set_value(min(target, safe_ceiling(self.info)))

    def _benchmark_toggled(self, button: Gtk.CheckButton) -> None:
        self.benchmark_folder.set_sensitive(
            button.get_active() and not self.applying and not self.benchmarking
        )

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.watts.set_sensitive(enabled)
        for button in self.preset_buttons:
            button.set_sensitive(enabled)
        benchmark_available = BENCHMARK.is_file() and os.access(BENCHMARK, os.X_OK)
        self.benchmark_toggle.set_sensitive(enabled and benchmark_available)
        self.benchmark_folder.set_sensitive(
            enabled and benchmark_available and self.benchmark_toggle.get_active()
        )

    def _schedule_refresh(self) -> bool:
        if self.refreshing or self.applying or self.benchmarking:
            return True
        self.refreshing = True
        threading.Thread(target=self._refresh_worker, daemon=True).start()
        return True

    def _refresh_worker(self) -> None:
        try:
            info = query_gpu(self.gpu_index)
            row = sensor_row(info.uuid)
            temperature, power = validate_live_sensors(row, info.uuid)
            validate_hardware_guardrails(row, DEFAULT_MAX_TEMPERATURE_C, info.current_limit_w)
            utilization = parse_number(row["utilization.gpu"], "utilization.gpu")
            self.log.sensor(row)
            GLib.idle_add(self._show_snapshot, info, temperature, power, utilization)
        except Exception as exc:
            try:
                self.log.event("telemetry_rejected", error=str(exc))
            except Exception:
                pass
            GLib.idle_add(self._show_failure, str(exc))

    def _show_snapshot(self, info, temperature: float, power: float, utilization: float) -> bool:
        first = self.info is None
        self.info = info
        ceiling = safe_ceiling(info)
        self.labels["gpu"].set_text(f"{info.name} (GPU {info.index})")
        self.labels["temperature"].set_text(f"{temperature:.0f} °C")
        self.labels["power"].set_text(f"{power:.1f} W")
        self.labels["utilization"].set_text(f"{utilization:.0f}%")
        self.labels["limit"].set_text(f"{info.current_limit_w:.0f} W")
        self.labels["range"].set_text(f"{info.min_limit_w:.0f}–{ceiling:.0f} W")
        self.adjustment.set_lower(info.min_limit_w)
        self.adjustment.set_upper(ceiling)
        if first:
            self.watts.set_value(min(info.current_limit_w, ceiling))
        if not self.applying and not self.benchmarking and not self.lease_active and not self.closing:
            self.status.set_text(
                "Sensors healthy. Changes require three idle samples and administrator approval."
            )
            self._set_controls_enabled(True)
            self.apply_button.set_sensitive(HELPER.is_file())
        self.refreshing = False
        return False

    def _show_failure(self, message: str) -> bool:
        if self.applying or self.benchmarking or self.lease_active or self.closing:
            self.refreshing = False
            return False
        self.status.set_text(f"SAFE STOP: {message}")
        self.apply_button.set_sensitive(False)
        self.refreshing = False
        return False

    def _confirm_apply(self, _button: Gtk.Button) -> None:
        if self.info is None:
            return
        benchmark_requested = self.benchmark_toggle.get_active()
        output_root = None
        try:
            target = validate_desktop_limit(self.info, self.watts.get_value())
            if benchmark_requested:
                selected = self.benchmark_folder.get_filename()
                if not selected:
                    raise SafetyError("choose an existing folder for benchmark results")
                try:
                    output_root = Path(selected).resolve(strict=True)
                except OSError as exc:
                    raise SafetyError(f"benchmark folder cannot be resolved safely: {exc}") from exc
                if not output_root.is_dir() or not os.access(output_root, os.W_OK):
                    raise SafetyError("benchmark folder is not a writable directory")
                require_output_capacity(output_root)
        except SafetyError as exc:
            self._show_dialog("Request rejected", str(exc), Gtk.MessageType.ERROR)
            return
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.CANCEL,
            text=f"Apply a {target:g} W limit to GPU {self.info.index}?",
        )
        dialog.format_secondary_text(
            "The helper will reject the change unless the card is cool, idle, exclusive, and all "
            "required sensors are healthy. The UI never permits more than 90% of factory power. "
            "The original limit is recorded by a root watchdog and will be restored on stop, "
            "window close, or the automatic lease timeout."
        )
        dialog.add_button("Apply", Gtk.ResponseType.OK)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            try:
                self.log.event("limit_change_cancelled", requested_w=target)
            except Exception:
                pass
            return
        benchmark_root = output_root
        request_info = self.info
        self.applying = True
        self.benchmark_stop.clear()
        self.lease_release.clear()
        self.lease_restored.clear()
        self.lease_result = None
        self.lease_error = None
        self._set_controls_enabled(False)
        self.apply_button.set_sensitive(False)
        self.status.set_text("Running three-sample safety preflight…")
        threading.Thread(
            target=self._apply_worker,
            args=(target, request_info, benchmark_requested, benchmark_root),
            daemon=True,
        ).start()

    def _apply_worker(self, target: float, info, benchmark_requested: bool,
                      benchmark_root) -> None:
        command = [
            "pkexec", str(HELPER), "--gpu-index", str(info.index),
            "--expected-uuid", info.uuid, "--watts", f"{target:g}",
        ]
        applied_response = False
        try:
            lease_seconds = (
                BENCHMARK_LEASE_SECONDS if benchmark_requested else CONTROL_LEASE_SECONDS
            )
            command.extend(["--lease-seconds", str(lease_seconds)])
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert process.stdin is not None and process.stdout is not None
            first_line = self._read_helper_first_line(process)
            if not first_line:
                _, stderr = process.communicate()
                raise SafetyError(stderr.strip() or "authorization or lease helper failed")
            try:
                payload = validate_helper_payload(
                    info, target, json.loads(first_line), leased=True
                )
            except Exception:
                try:
                    process.stdin.write("release\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                process.communicate()
                raise
            try:
                self.log.event("temporary_limit_lease_started", **payload)
            except Exception:
                pass
            applied_response = True
            GLib.idle_add(self._apply_complete, payload, benchmark_root)

            while process.poll() is None and not self.lease_release.wait(0.25):
                pass
            if process.poll() is None:
                try:
                    process.stdin.write("release\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
            remainder, stderr = process.communicate()
            if process.returncode != 0:
                raise SafetyError(
                    stderr.strip() or remainder.strip() or "temporary lease helper failed"
                )
            lines = [line for line in remainder.splitlines() if line.strip()]
            if not lines:
                # No changed setting means the helper returned its applied/restored response
                # as the first and only line.
                if payload.get("changed") is False and payload.get("restored") is True:
                    restored = payload
                else:
                    raise SafetyError("lease helper did not verify restoration")
            else:
                restored = json.loads(lines[-1])
            if not isinstance(restored, dict) or restored.get("restored") is not True:
                raise SafetyError("lease helper did not verify restoration")
            verified = query_gpu(info.index)
            previous = float(payload["previous_limit_w"])
            if verified.uuid != info.uuid or abs(verified.current_limit_w - previous) > 1.0:
                raise SafetyError("driver did not retain the recorded original power limit")
            self.lease_result = restored
            if (benchmark_requested and payload.get("leased") is True
                    and restored.get("reason") != "released by desktop application"):
                self.benchmark_stop.set()
            self.lease_restored.set()
            try:
                self.log.event("temporary_limit_lease_restored", **restored)
            except Exception:
                pass
            if not benchmark_requested:
                GLib.idle_add(self._temporary_limit_restored, previous)
        except Exception as exc:
            self.lease_error = str(exc)
            self.benchmark_stop.set()
            self.lease_restored.set()
            try:
                self.log.event("limit_change_failed", requested_w=target, error=str(exc))
            except Exception:
                pass
            if applied_response and not benchmark_requested:
                GLib.idle_add(self._temporary_limit_failed, str(exc))
            elif not applied_response:
                GLib.idle_add(self._apply_failed, str(exc))

    def _read_helper_first_line(self, process: subprocess.Popen[str]) -> str:
        """Wait boundedly for authorization/preflight while allowing a safe close request."""
        assert process.stdout is not None
        deadline = time.monotonic() + HELPER_START_TIMEOUT_SECONDS
        while True:
            if process.poll() is not None:
                return process.stdout.readline()
            readable, _, _ = select.select([process.stdout], [], [], 0.25)
            if readable:
                return process.stdout.readline()
            if self.lease_release.is_set() or time.monotonic() >= deadline:
                reason = (
                    "operation cancelled before the helper confirmed a power-limit change"
                    if self.lease_release.is_set()
                    else "authorization or safety preflight exceeded its 120-second timeout"
                )
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    threading.Thread(target=process.wait, daemon=True).start()
                    raise SafetyError(
                        f"CRITICAL: {reason}; helper termination is still pending"
                    )
                raise SafetyError(reason)

    def _apply_complete(self, payload: dict[str, object], benchmark_root) -> bool:
        self.applying = False
        applied = float(payload["applied_limit_w"])
        self.lease_active = payload.get("leased") is True
        if benchmark_root is not None:
            self.benchmarking = True
            self.apply_button.set_sensitive(False)
            self.stop_button.set_sensitive(True)
            self.status.set_text("Power limit verified. Running CUDA benchmark…")
            threading.Thread(
                target=self._benchmark_worker,
                args=(applied, float(payload["previous_limit_w"]), benchmark_root),
                daemon=True,
            ).start()
            return False
        if self.lease_active:
            self.stop_button.set_label("Restore previous limit now")
            self.stop_button.set_sensitive(True)
            self.status.set_text(
                f"Temporary {applied:g} W limit active; it will restore automatically "
                f"within {CONTROL_LEASE_SECONDS // 60} minutes."
            )
        else:
            self.status.set_text(f"Power limit already {applied:g} W; no temporary change needed.")
            self._set_controls_enabled(True)
        if self.closing:
            self.lease_release.set()
            if not self.lease_active:
                self.destroy()
            return False
        self._schedule_refresh()
        return False

    def _temporary_limit_restored(self, previous: float) -> bool:
        self.applying = False
        self.lease_active = False
        self.stop_button.set_sensitive(False)
        self.stop_button.set_label("Emergency stop benchmark")
        self._set_controls_enabled(True)
        self.status.set_text(f"Verified restoration of the previous {previous:g} W limit.")
        if self.closing:
            self.destroy()
            return False
        self._schedule_refresh()
        return False

    def _temporary_limit_failed(self, message: str) -> bool:
        self.applying = False
        self.lease_active = True
        self.lease_error = message
        self.stop_button.set_label("Retry restoration")
        self.stop_button.set_sensitive(True)
        self._set_controls_enabled(False)
        detail = (
            f"CRITICAL: temporary limit cleanup could not be verified: {message}. "
            "Check nvidia-smi immediately; the root recovery record was retained."
        )
        self.status.set_text(detail)
        if not self.closing:
            self._show_dialog(
                "Power-limit restoration needs attention", detail, Gtk.MessageType.ERROR
            )
        else:
            self.destroy()
        return False

    def _recover_worker(self) -> None:
        try:
            process = subprocess.run(
                ["pkexec", str(HELPER), "--gpu-index", str(self.gpu_index),
                 "--expected-uuid", self.info.uuid, "--recover"],
                capture_output=True, text=True, timeout=180, check=False,
            )
            if process.returncode != 0:
                raise SafetyError(process.stderr.strip() or "root recovery failed")
            payload = json.loads(process.stdout.splitlines()[-1])
            if payload.get("restored") is not True:
                raise SafetyError("root recovery did not verify restoration")
            verified = query_gpu(self.gpu_index)
            expected = float(payload["applied_limit_w"])
            if verified.uuid != self.info.uuid or abs(verified.current_limit_w - expected) > 1.0:
                raise SafetyError("driver did not verify the recovered power limit")
            self.lease_error = None
            GLib.idle_add(self._temporary_limit_restored, expected)
        except Exception as exc:
            self.lease_error = str(exc)
            GLib.idle_add(self._temporary_limit_failed, str(exc))

    def _benchmark_worker(self, applied: float, previous: float, output_root: Path) -> None:
        failure = None
        run_dir = None
        try:
            if not BENCHMARK.is_file() or not os.access(BENCHMARK, os.X_OK):
                raise SafetyError("native benchmark is not installed")
            if (not output_root.is_dir() or not os.access(output_root, os.W_OK)
                    or output_root.resolve(strict=True) != output_root):
                raise SafetyError("benchmark output folder changed or is no longer writable")
            require_output_capacity(output_root)
            info = query_gpu(self.gpu_index)
            if self.info is None or info.uuid != self.info.uuid:
                raise SafetyError("GPU identity changed before benchmark")
            if abs(info.current_limit_w - applied) > 1.0:
                raise SafetyError(
                    f"power limit changed before benchmark: {info.current_limit_w:g} W"
                )

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            run_dir = output_root.resolve() / f"rtx-benchmark-{stamp}"
            run_dir.mkdir(parents=True, exist_ok=False)
            plan = {
                "gpu_index": info.index,
                "gpu_name": info.name,
                "gpu_uuid": info.uuid,
                "power_limit_w": applied,
                "workloads": ["cuda", "tensor"],
                "duration_seconds_each": BENCHMARK_DURATION_SECONDS,
                "matrix_size": BENCHMARK_MATRIX_SIZE,
                "tensor_precision": "fp16",
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(plan, indent=2) + "\n", encoding="utf-8"
            )
            events = EventLog(run_dir / "events.jsonl")
            events.write("desktop_benchmark_started", power_limit_w=applied)
            args = SimpleNamespace(
                duration=BENCHMARK_DURATION_SECONDS,
                matrix_size=BENCHMARK_MATRIX_SIZE,
                precision="fp16",
                sample_interval=0.5,
                max_temperature=DEFAULT_MAX_TEMPERATURE_C,
                cooldown_temperature=45,
                cooldown_timeout=120,
            )
            deadline = time.monotonic() + BENCHMARK_OVERALL_TIMEOUT_SECONDS
            for workload in ("cuda", "tensor"):
                GLib.idle_add(self._show_benchmark_stage, workload)
                run_workload_point(
                    info,
                    applied,
                    workload,
                    args,
                    run_dir / f"{applied:g}W-{workload}",
                    events,
                    apply_power_limit=False,
                    workload_binary=BENCHMARK,
                    cancel_event=self.benchmark_stop,
                    overall_deadline=deadline,
                )
            events.write("desktop_benchmark_complete")
        except Exception as exc:
            failure = exc
            try:
                self.log.event("benchmark_failed", error=str(exc))
            except Exception:
                pass
        finally:
            GLib.idle_add(self._show_restoring_limit, previous)
            self.lease_release.set()
            if not self.lease_restored.wait(LEASE_RESTORE_WAIT_SECONDS):
                self.lease_error = "lease helper did not complete restoration before its deadline"
            if self.lease_error:
                restore_error = SafetyError(
                    f"CRITICAL: benchmark stopped but the previous {previous:g} W limit "
                    f"could not be verified/restored: {self.lease_error}. "
                    "Check with nvidia-smi immediately; the root recovery record was retained."
                )
                failure = restore_error if failure is None else SafetyError(
                    f"{failure}; {restore_error}"
                )
                try:
                    self.log.event("CRITICAL_benchmark_restore_failed", error=self.lease_error)
                except Exception:
                    pass

        if failure is None:
            assert run_dir is not None
            try:
                self.log.event("benchmark_complete", output_directory=str(run_dir))
            except Exception:
                pass
            GLib.idle_add(self._benchmark_complete, str(run_dir), previous)
        else:
            GLib.idle_add(self._benchmark_failed, str(failure))

    def _show_benchmark_stage(self, workload: str) -> bool:
        self.status.set_text(f"Running {workload} benchmark with safety monitoring…")
        return False

    def _show_restoring_limit(self, previous: float) -> bool:
        self.stop_button.set_sensitive(False)
        self.status.set_text(f"Benchmark stopped. Restoring the previous {previous:g} W limit…")
        return False

    def _benchmark_complete(self, directory: str, previous: float) -> bool:
        self.benchmarking = False
        self.lease_active = False
        self.stop_button.set_sensitive(False)
        self._set_controls_enabled(True)
        self.status.set_text(
            f"Benchmark complete; restored {previous:g} W. Results: {directory}"
        )
        if self.closing:
            self.destroy()
            return False
        self._schedule_refresh()
        return False

    def _benchmark_failed(self, message: str) -> bool:
        self.benchmarking = False
        self.lease_active = False
        self.stop_button.set_sensitive(False)
        critical = "CRITICAL" in message
        self._set_controls_enabled(not critical)
        if not self.closing:
            self._show_dialog(
                "Power-limit restoration needs attention" if critical else "Benchmark stopped safely",
                message,
                Gtk.MessageType.ERROR,
            )
        self.status.set_text(message if critical else f"Benchmark stopped safely: {message}")
        if self.closing:
            self.destroy()
            return False
        self._schedule_refresh()
        return False

    def _apply_failed(self, message: str) -> bool:
        self.applying = False
        critical = "CRITICAL" in message
        self._set_controls_enabled(not critical)
        if not self.closing:
            self._show_dialog(
                "Helper cleanup needs attention" if critical else "Power limit unchanged",
                message,
                Gtk.MessageType.ERROR,
            )
        else:
            self.destroy()
            return False
        if critical:
            self.status.set_text(message)
            self.apply_button.set_sensitive(False)
        else:
            self._show_failure(message)
            self._schedule_refresh()
        return False

    def _show_dialog(self, title: str, detail: str, kind: Gtk.MessageType) -> None:
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=kind,
            buttons=Gtk.ButtonsType.CLOSE, text=title,
        )
        dialog.format_secondary_text(detail)
        dialog.run()
        dialog.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if os.geteuid() == 0:
        raise SystemExit("Refusing to run the desktop interface as root")
    window = PowerLimitWindow(args.gpu)
    window.show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
