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
    Monitor,
    active_compute_processes,
    require_output_capacity,
    run_workload_point,
    terminate_process,
    verify_applied_limit,
    workload_environment,
)
from telemetry_history import TelemetryHistory


HELPER = Path("/usr/libexec/rtx-power-limiting/power_limit_helper.py")
BENCHMARK = Path("/usr/libexec/rtx-power-limiting/gemm_workload")
FURMARK_DURATION_SECONDS = 120
FURMARK_WIDTH = 3840
FURMARK_HEIGHT = 2160
NSIGHT_COMPUTE_CANDIDATES = (Path("/usr/local/cuda/bin/ncu"), Path("/usr/bin/ncu"))
NSIGHT_COMPUTE = next(
    (path for path in NSIGHT_COMPUTE_CANDIDATES if path.is_file() and os.access(path, os.X_OK)),
    None,
)
REFRESH_SECONDS = 1
MAX_SESSION_LOG_BYTES = 100 * 1024 * 1024
BENCHMARK_DURATION_SECONDS = 120
BENCHMARK_MATRIX_SIZE = 4096
BENCHMARK_OVERALL_TIMEOUT_SECONDS = 420
BENCHMARK_LEASE_SECONDS = 600
CONTROL_LEASE_SECONDS = 900
LEASE_RESTORE_WAIT_SECONDS = 1020
HELPER_START_TIMEOUT_SECONDS = 120
GRAPH_HISTORY_SAMPLES = 120
GRAPH_HEIGHT = 380


def find_furmark() -> Path | None:
    candidates = [
        path for path in Path.home().glob(
            "Downloads/FurMark*_linux64/FurMark_linux64/furmark"
        ) if path.is_file() and os.access(path, os.X_OK)
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def furmark_command(binary: Path, gpu_index: int, duration_seconds: int,
                    export_directory: Path | None = None) -> list[str]:
    command = [
        str(binary), "--demo", "furmark-gl", "--gpu-index", str(gpu_index),
        "--width", str(FURMARK_WIDTH), "--height", str(FURMARK_HEIGHT),
        "--msaa", "1", "--fullscreen", "--vsync", "0", "--benchmark",
        "--duration-ms", str(duration_seconds * 1000), "--no-score-box",
        "--print-render-speed",
    ]
    if export_directory is not None:
        command.extend(["--export-dir", str(export_directory)])
    return command


FURMARK = find_furmark()


class SessionLog:
    def __init__(self) -> None:
        state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        root = state_home / "rtx-power-limiter"
        require_output_capacity(root)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.directory = root / stamp
        self.directory.mkdir(parents=True, exist_ok=False)
        self.telemetry_path: Path | None = None
        self.events_path = self.directory / "events.jsonl"
        self.lock = threading.Lock()
        self.sample_count = 0
        self.recording_started = None

    def start_recording(self) -> Path:
        require_output_capacity(self.directory)
        started = datetime.now(timezone.utc)
        stamp = started.strftime("%Y%m%dT%H%M%S.%fZ")
        path = self.directory / f"telemetry-{stamp}.csv"
        with self.lock:
            if self.telemetry_path is not None:
                raise SafetyError("telemetry recording is already active")
            with path.open("x", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=CSV_COLUMNS).writeheader()
                handle.flush()
            self.telemetry_path = path
            self.sample_count = 0
            self.recording_started = time.monotonic()
        self.event("telemetry_recording_started", path=str(path), started_at_utc=started.isoformat())
        return path

    def stop_recording(self) -> tuple[Path, int] | None:
        with self.lock:
            if self.telemetry_path is None:
                return None
            path = self.telemetry_path
            sample_count = self.sample_count
            self.telemetry_path = None
            self.recording_started = None
        self.event("telemetry_recording_stopped", path=str(path), samples=sample_count)
        return path, sample_count

    def recording_snapshot(self) -> tuple[Path, int, float] | None:
        with self.lock:
            if self.telemetry_path is None or self.recording_started is None:
                return None
            return self.telemetry_path, self.sample_count, self.recording_started

    def sensor(self, row: dict[str, str]) -> bool:
        with self.lock:
            if self.telemetry_path is None:
                return False
            if self.telemetry_path.stat().st_size >= MAX_SESSION_LOG_BYTES:
                raise SafetyError("telemetry recording reached its 100 MiB safety limit")
            if self.sample_count % 60 == 0:
                require_output_capacity(self.directory)
            with self.telemetry_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writerow(row)
                handle.flush()
            self.sample_count += 1
            return True

    def event(self, event: str, **details: object) -> None:
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with self.lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()


def run_furmark_point(info, limit: float, binary: Path, point_dir: Path,
                      events: EventLog, cancel_event: threading.Event,
                      overall_deadline: float) -> None:
    """Run FurMark as a bounded process with independent fail-closed telemetry."""
    point_dir.mkdir(parents=True, exist_ok=False)
    verify_applied_limit(info.index, limit, info.uuid)
    stop = threading.Event()
    monitor = Monitor(
        info.uuid, point_dir / "telemetry.csv", events, stop, 0.5,
        DEFAULT_MAX_TEMPERATURE_C, limit, enforce_exclusive=True,
    )
    command = furmark_command(
        binary, info.index, FURMARK_DURATION_SECONDS, point_dir
    )
    environment = workload_environment(info.uuid)
    environment["__GL_SYNC_TO_VBLANK"] = "0"
    process = None
    return_code = None
    with (point_dir / "furmark.stdout.log").open("w", encoding="utf-8") as stdout, \
         (point_dir / "furmark.stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            monitor.start()
            ready_deadline = time.monotonic() + 20
            while not monitor.ready.wait(0.25):
                if cancel_event.is_set():
                    raise SafetyError("FurMark cancelled during monitor startup")
                if time.monotonic() >= min(ready_deadline, overall_deadline):
                    raise SafetyError("sensor monitor did not start before its deadline")
            if monitor.failure or stop.is_set():
                raise SafetyError(monitor.failure or "sensor monitor stopped during startup")
            if cancel_event.is_set():
                raise SafetyError("FurMark cancelled before launch")
            if time.monotonic() >= overall_deadline:
                raise SafetyError("FurMark reached its overall timeout before launch")
            processes = active_compute_processes(info.uuid)
            if processes:
                details = ", ".join(
                    f"PID {item['pid']} ({item['process_name']})" for item in processes
                )
                raise SafetyError(f"GPU acquired by another compute process: {details}")
            if monitor.failure or stop.is_set():
                raise SafetyError(monitor.failure or "sensor monitor stopped before launch")
            if cancel_event.is_set():
                raise SafetyError("FurMark cancelled immediately before launch")

            monitor.begin_compute_process_launch()
            registration_open = True
            try:
                process = subprocess.Popen(
                    command, cwd=binary.parent, stdout=stdout, stderr=stderr,
                    text=True, start_new_session=True, env=environment,
                )
                monitor.finish_compute_process_launch(process.pid)
                registration_open = False
            finally:
                if registration_open:
                    monitor.cancel_compute_process_launch()

            events.write("furmark_started", command=command, pid=process.pid)
            workload_deadline = min(
                overall_deadline, time.monotonic() + FURMARK_DURATION_SECONDS + 30
            )
            while process.poll() is None and not stop.is_set():
                if cancel_event.is_set():
                    raise SafetyError("FurMark cancelled by emergency stop")
                if time.monotonic() >= workload_deadline:
                    raise SafetyError("FurMark exceeded its duration and exit grace period")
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
                monitor.join(timeout=5)
            if cleanup_error is not None:
                raise cleanup_error
    if monitor.is_alive():
        raise SafetyError("FurMark sensor monitor did not stop")
    if monitor.failure:
        raise SafetyError(monitor.failure)
    if return_code != 0:
        raise SafetyError(f"FurMark failed with exit code {return_code}")
    events.write("furmark_complete", duration_seconds=FURMARK_DURATION_SECONDS)


class SensorDataWindow(Gtk.Window):
    """Live telemetry readouts and rolling graph in a dedicated window."""

    def __init__(self, parent: Gtk.Window, closed_callback) -> None:
        super().__init__(title="RTX Power Limiter · Telemetry", transient_for=parent)
        self.closed_callback = closed_callback
        self.telemetry_history = TelemetryHistory(GRAPH_HISTORY_SAMPLES)
        self.set_border_width(16)
        self.set_default_size(800, 540)
        self.set_destroy_with_parent(True)
        self.connect("destroy", self._on_destroy)

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.add(content)
        heading = Gtk.Label(label="Live telemetry · last 2 minutes", xalign=0)
        heading.get_style_context().add_class("title")
        content.pack_start(heading, False, False, 0)
        detail = Gtk.Label(
            label="Validated one-second samples. History starts when this window opens.",
            xalign=0,
        )
        detail.get_style_context().add_class("dim-label")
        content.pack_start(detail, False, False, 0)

        readouts = Gtk.Grid(column_spacing=20, row_spacing=3)
        self.labels: dict[str, Gtk.Label] = {}
        for column, (key, title) in enumerate((
            ("temperature", "Temperature"),
            ("power", "Board power"),
            ("utilization", "GPU utilization"),
            ("memory_clock", "Memory clock"),
            ("limit", "Power limit"),
        )):
            heading = Gtk.Label(label=title, xalign=0)
            heading.get_style_context().add_class("dim-label")
            value = Gtk.Label(label="Waiting…", xalign=0)
            readouts.attach(heading, column, 0, 1, 1)
            readouts.attach(value, column, 1, 1, 1)
            self.labels[key] = value
        content.pack_start(readouts, False, False, 4)

        self.telemetry_graph = Gtk.DrawingArea()
        self.telemetry_graph.set_size_request(600, GRAPH_HEIGHT)
        self.telemetry_graph.set_hexpand(True)
        self.telemetry_graph.set_vexpand(True)
        self.telemetry_graph.connect("draw", self._draw_telemetry_graph)
        content.pack_start(self.telemetry_graph, True, True, 0)

    def _on_destroy(self, *_args: object) -> None:
        self.closed_callback(self)

    def add_sample(self, timestamp: float, temperature: float, power: float,
                   utilization: float, memory_clock: float, power_limit: float) -> None:
        self.telemetry_history.append(
            timestamp, temperature, power, utilization, memory_clock, power_limit
        )
        self.labels["temperature"].set_text(f"{temperature:.0f} °C")
        self.labels["power"].set_text(f"{power:.1f} W")
        self.labels["utilization"].set_text(f"{utilization:.0f}%")
        self.labels["memory_clock"].set_text(f"{memory_clock:.0f} MHz")
        self.labels["limit"].set_text(f"{power_limit:.0f} W")
        self.telemetry_graph.queue_draw()

    def _draw_telemetry_graph(self, widget: Gtk.DrawingArea, context) -> bool:
        allocation = widget.get_allocation()
        width = float(allocation.width)
        height = float(allocation.height)
        samples = self.telemetry_history.snapshot()

        context.set_source_rgb(0.075, 0.085, 0.105)
        context.rectangle(0, 0, width, height)
        context.fill()

        left, right, top, bottom = 92.0, 12.0, 9.0, 18.0
        plot_width = max(1.0, width - left - right)
        panel_gap = 6.0
        panel_count = 4
        panel_height = max(
            1.0, (height - top - bottom - panel_gap * (panel_count - 1)) / panel_count
        )
        latest_limit = samples[-1].power_limit_w if samples else 1.0
        memory_clock_maximum = max(
            1000.0,
            max((sample.memory_clock_mhz for sample in samples), default=0.0) * 1.1,
        )
        series = (
            ("Temperature", "°C", lambda item: item.temperature_c, 100.0,
             (1.0, 0.40, 0.32)),
            ("Board power", "W", lambda item: item.power_w, latest_limit,
             (0.98, 0.72, 0.22)),
            ("GPU use", "%", lambda item: item.utilization_percent, 100.0,
             (0.25, 0.72, 1.0)),
            ("Memory clock", "MHz", lambda item: item.memory_clock_mhz,
             memory_clock_maximum, (0.62, 0.48, 1.0)),
        )

        for index, (name, unit, getter, maximum, color) in enumerate(series):
            panel_top = top + index * (panel_height + panel_gap)
            panel_bottom = panel_top + panel_height
            context.set_source_rgba(1, 1, 1, 0.055)
            context.rectangle(left, panel_top, plot_width, panel_height)
            context.fill()
            context.set_source_rgba(1, 1, 1, 0.13)
            context.set_line_width(1)
            for fraction in (0.0, 0.5, 1.0):
                y = panel_bottom - fraction * panel_height
                context.move_to(left, y)
                context.line_to(left + plot_width, y)
            context.stroke()

            latest = getter(samples[-1]) if samples else None
            label = f"{name}\n{latest:.0f} {unit}" if latest is not None else f"{name}\n— {unit}"
            context.set_source_rgb(*color)
            context.select_font_face("Sans", 0, 0)
            context.set_font_size(11)
            for line_index, line in enumerate(label.splitlines()):
                context.move_to(7, panel_top + 16 + line_index * 15)
                context.show_text(line)

            if not samples:
                continue
            first_time = samples[0].timestamp
            last_time = max(samples[-1].timestamp, first_time + GRAPH_HISTORY_SAMPLES - 1)
            time_span = max(1.0, last_time - first_time)
            context.set_source_rgb(*color)
            context.set_line_width(2)
            for point_index, sample in enumerate(samples):
                x = left + ((sample.timestamp - first_time) / time_span) * plot_width
                normalized = min(1.0, max(0.0, getter(sample) / max(1.0, maximum)))
                y = panel_bottom - normalized * panel_height
                if point_index == 0:
                    context.move_to(x, y)
                else:
                    context.line_to(x, y)
            context.stroke()

        context.set_source_rgba(1, 1, 1, 0.6)
        context.set_font_size(10)
        context.move_to(left, height - 4)
        context.show_text(f"{GRAPH_HISTORY_SAMPLES} seconds ago")
        end_label = "now"
        extents = context.text_extents(end_label)
        context.move_to(width - right - extents.width, height - 4)
        context.show_text(end_label)
        return False


class PowerLimitWindow(Gtk.Window):
    def __init__(self, gpu_index: int):
        super().__init__(title="RTX Power Limiter")
        self.gpu_index = gpu_index
        self.info = None
        self.refreshing = False
        self.applying = False
        self.benchmarking = False
        self.benchmark_kind = None
        self.profile_requested = False
        self.benchmark_stage = None
        self.benchmark_stage_started = None
        self.lease_active = False
        self.benchmark_stop = threading.Event()
        self.lease_release = threading.Event()
        self.lease_restored = threading.Event()
        self.lease_result = None
        self.lease_error = None
        self.closing = False
        self.sensor_window = None
        self.latest_telemetry = None
        self.log = SessionLog()
        self.log.event("application_started", gpu_index=gpu_index)

        self.set_border_width(18)
        self.set_default_size(660, 540)
        self.connect("destroy", self._on_destroy)
        self.connect("delete-event", self._on_delete)

        grid = Gtk.Grid(column_spacing=14, row_spacing=12)
        self.add(grid)
        self.labels: dict[str, Gtk.Label] = {}
        for row, (key, title) in enumerate((
            ("gpu", "GPU"), ("range", "Allowed UI range"), ("log", "Session folder"),
            ("recording", "Recording"),
        )):
            heading = Gtk.Label(label=title, xalign=0)
            heading.get_style_context().add_class("dim-label")
            value = Gtk.Label(label="Waiting for telemetry…", xalign=0)
            value.set_selectable(key in {"log", "recording"})
            grid.attach(heading, 0, row, 1, 1)
            grid.attach(value, 1, row, 3, 1)
            self.labels[key] = value

        control_row = len(self.labels)
        grid.attach(Gtk.Label(label="Requested limit", xalign=0), 0, control_row, 1, 1)
        self.adjustment = Gtk.Adjustment(
            value=300, lower=150, upper=600,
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
            label="Run CUDA and tensor benchmarks after applying (120 seconds each)"
        )
        self.benchmark_toggle.set_sensitive(BENCHMARK.is_file() and os.access(BENCHMARK, os.X_OK))
        self.benchmark_toggle.connect("toggled", self._benchmark_toggled)
        if not self.benchmark_toggle.get_sensitive():
            self.benchmark_toggle.set_tooltip_text(
                "The benchmark is not installed. Build with make, then rerun the installer."
            )
        grid.attach(self.benchmark_toggle, 1, control_row + 2, 3, 1)

        self.furmark_toggle = Gtk.CheckButton(
            label=f"Run FurMark 4K benchmark after applying ({FURMARK_DURATION_SECONDS} seconds)"
        )
        self.furmark_toggle.set_sensitive(FURMARK is not None)
        self.furmark_toggle.connect("toggled", self._furmark_toggled)
        if FURMARK is None:
            self.furmark_toggle.set_tooltip_text(
                "FurMark was not found under ~/Downloads/FurMark*_linux64."
            )
        else:
            self.furmark_toggle.set_tooltip_text(str(FURMARK))
        grid.attach(self.furmark_toggle, 1, control_row + 3, 3, 1)

        self.profile_toggle = Gtk.CheckButton(
            label="Collect Nsight Compute profiles (may slow the benchmark)"
        )
        self.profile_toggle.set_sensitive(False)
        self.profile_toggle.set_tooltip_text(
            "Writes one .ncu-rep file per workload using ncu --set full for one GEMM launch."
            if NSIGHT_COMPUTE is not None else
            "Nsight Compute CLI (ncu) was not found. Install it with the CUDA toolkit."
        )
        self.profile_toggle.connect("toggled", self._profile_toggled)
        grid.attach(self.profile_toggle, 1, control_row + 4, 3, 1)

        grid.attach(Gtk.Label(label="Benchmark folder", xalign=0), 0, control_row + 5, 1, 1)
        self.benchmark_folder = Gtk.FileChooserButton(
            title="Choose benchmark results folder",
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        self.benchmark_folder.set_filename(str(Path.home()))
        self.benchmark_folder.set_sensitive(False)
        grid.attach(self.benchmark_folder, 1, control_row + 5, 3, 1)

        self.apply_button = Gtk.Button(label="Apply power limit")
        self.apply_button.set_sensitive(False)
        self.apply_button.connect("clicked", self._confirm_apply)
        grid.attach(self.apply_button, 1, control_row + 6, 1, 1)

        self.sensor_button = Gtk.Button(label="Telemetry")
        self.sensor_button.connect("clicked", self._show_sensor_data)
        grid.attach(self.sensor_button, 0, control_row + 6, 1, 1)

        self.stop_button = Gtk.Button(label="Emergency stop benchmark")
        self.stop_button.set_sensitive(False)
        self.stop_button.connect("clicked", self._emergency_stop)
        grid.attach(self.stop_button, 2, control_row + 6, 2, 1)

        self.record_button = Gtk.Button(label="Start recording")
        self.record_button.connect("clicked", self._toggle_recording)
        grid.attach(self.record_button, 0, control_row + 7, 2, 1)

        self.status = Gtk.Label(label="Starting fail-closed telemetry checks…", xalign=0)
        self.status.set_line_wrap(True)
        self.status.set_selectable(True)
        grid.attach(self.status, 0, control_row + 8, 4, 1)
        self.labels["log"].set_text(str(self.log.directory))
        self.labels["recording"].set_text("Not recording")

        GLib.timeout_add_seconds(REFRESH_SECONDS, self._schedule_refresh)
        self._schedule_refresh()

    def _on_destroy(self, *_args: object) -> None:
        self.benchmark_stop.set()
        if not self.benchmarking:
            self.lease_release.set()
        if self.sensor_window is not None:
            self.sensor_window.destroy()
        try:
            self.log.stop_recording()
            self.log.event("application_closed")
        except Exception:
            pass
        Gtk.main_quit()

    def _on_delete(self, *_args: object) -> bool:
        if not self.benchmarking and not self.applying and not self.lease_active:
            return False
        self.closing = True
        self.benchmark_stop.set()
        if not self.benchmarking:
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
        if self.benchmarking:
            # The benchmark worker releases the lease only after it has
            # terminated and verified the entire workload process group.
            self.benchmark_stop.set()
        else:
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

    def _show_sensor_data(self, _button: Gtk.Button) -> None:
        if self.sensor_window is not None:
            self.sensor_window.present()
            return
        self.sensor_window = SensorDataWindow(self, self._sensor_window_closed)
        if self.latest_telemetry is not None:
            self.sensor_window.add_sample(time.monotonic(), *self.latest_telemetry)
        self.sensor_window.show_all()

    def _sensor_window_closed(self, window: SensorDataWindow) -> None:
        if self.sensor_window is window:
            self.sensor_window = None

    def _toggle_recording(self, _button: Gtk.Button) -> None:
        try:
            active = self.log.recording_snapshot()
            if active is None:
                path = self.log.start_recording()
                self.record_button.set_label("Stop recording")
                self.labels["recording"].set_text(f"Recording · 0s · 0 samples\n{path}")
            else:
                stopped = self.log.stop_recording()
                if stopped is None:
                    return
                path, sample_count = stopped
                self.record_button.set_label("Start recording")
                self.labels["recording"].set_text(
                    f"Stopped · {sample_count} samples\n{path}"
                )
        except Exception as exc:
            self._show_dialog(
                "Telemetry recording failed", str(exc), Gtk.MessageType.ERROR
            )

    def _benchmark_toggled(self, button: Gtk.CheckButton) -> None:
        if button.get_active():
            self.furmark_toggle.set_active(False)
        self.benchmark_folder.set_sensitive(
            (button.get_active() or self.furmark_toggle.get_active())
            and not self.applying and not self.benchmarking
        )
        self.profile_toggle.set_sensitive(
            button.get_active() and NSIGHT_COMPUTE is not None
            and not self.applying and not self.benchmarking
        )

    def _furmark_toggled(self, button: Gtk.CheckButton) -> None:
        if button.get_active():
            self.benchmark_toggle.set_active(False)
            self.profile_toggle.set_active(False)
        self.benchmark_folder.set_sensitive(
            (button.get_active() or self.benchmark_toggle.get_active())
            and not self.applying and not self.benchmarking
        )

    def _profile_toggled(self, button: Gtk.CheckButton) -> None:
        if button.get_active() and NSIGHT_COMPUTE is None:
            button.set_active(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.watts.set_sensitive(enabled)
        for button in self.preset_buttons:
            button.set_sensitive(enabled)
        benchmark_available = BENCHMARK.is_file() and os.access(BENCHMARK, os.X_OK)
        self.benchmark_toggle.set_sensitive(enabled and benchmark_available)
        self.furmark_toggle.set_sensitive(enabled and FURMARK is not None)
        self.profile_toggle.set_sensitive(
            enabled and benchmark_available and self.benchmark_toggle.get_active()
            and NSIGHT_COMPUTE is not None
        )
        self.benchmark_folder.set_sensitive(
            enabled and (
                (benchmark_available and self.benchmark_toggle.get_active())
                or (FURMARK is not None and self.furmark_toggle.get_active())
            )
        )

    def _schedule_refresh(self) -> bool:
        if self.refreshing or self.applying:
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
            memory_clock = parse_number(row["clocks.mem"], "clocks.mem")
            self.log.sensor(row)
            GLib.idle_add(
                self._show_snapshot, info, temperature, power, utilization, memory_clock
            )
        except Exception as exc:
            try:
                self.log.event("telemetry_rejected", error=str(exc))
            except Exception:
                pass
            GLib.idle_add(self._show_failure, str(exc))

    def _show_snapshot(self, info, temperature: float, power: float,
                       utilization: float, memory_clock: float) -> bool:
        first = self.info is None
        self.info = info
        ceiling = safe_ceiling(info)
        self.labels["gpu"].set_text(f"{info.name} (GPU {info.index})")
        self.labels["range"].set_text(f"{info.min_limit_w:.0f}–{ceiling:.0f} W")
        self.latest_telemetry = (
            temperature, power, utilization, memory_clock, info.current_limit_w
        )
        if self.sensor_window is not None:
            self.sensor_window.add_sample(
                time.monotonic(), *self.latest_telemetry
            )
        recording = self.log.recording_snapshot()
        if recording is not None:
            path, sample_count, started = recording
            elapsed = max(0, int(time.monotonic() - started))
            self.labels["recording"].set_text(
                f"Recording · {elapsed}s · {sample_count} samples\n{path}"
            )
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
        elif self.benchmarking and self.benchmark_stage is not None:
            elapsed = 0
            if self.benchmark_stage_started is not None:
                elapsed = max(0, int(time.monotonic() - self.benchmark_stage_started))
            profiling = " with Nsight Compute" if self.profile_requested else ""
            self.status.set_text(
                f"Running {self.benchmark_stage} benchmark{profiling}: {elapsed}s elapsed. "
                "Open Telemetry for live sensor readings."
            )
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
        benchmark_kind = (
            "native" if self.benchmark_toggle.get_active()
            else "furmark" if self.furmark_toggle.get_active()
            else None
        )
        benchmark_requested = benchmark_kind is not None
        profile_requested = benchmark_kind == "native" and self.profile_toggle.get_active()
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
            "required sensors are healthy. The UI permits the driver's factory range only. "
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
        self.profile_requested = profile_requested
        self.benchmark_kind = benchmark_kind
        self._set_controls_enabled(False)
        self.apply_button.set_sensitive(False)
        self.status.set_text("Running three-sample safety preflight…")
        threading.Thread(
            target=self._apply_worker,
            args=(target, request_info, benchmark_kind, benchmark_root, profile_requested),
            daemon=True,
        ).start()

    def _apply_worker(self, target: float, info, benchmark_kind,
                      benchmark_root, profile_requested: bool) -> None:
        benchmark_requested = benchmark_kind is not None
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
            GLib.idle_add(
                self._apply_complete, payload, benchmark_root, benchmark_kind,
                profile_requested,
            )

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

    def _apply_complete(self, payload: dict[str, object], benchmark_root,
                        benchmark_kind=None,
                        profile_requested: bool = False) -> bool:
        self.applying = False
        applied = float(payload["applied_limit_w"])
        self.lease_active = payload.get("leased") is True
        if benchmark_root is not None:
            self.benchmarking = True
            self.apply_button.set_sensitive(False)
            self.stop_button.set_sensitive(True)
            title = "FurMark" if benchmark_kind == "furmark" else "CUDA"
            self.status.set_text(f"Power limit verified. Running {title} benchmark…")
            threading.Thread(
                target=self._benchmark_worker,
                args=(applied, float(payload["previous_limit_w"]), benchmark_root,
                      benchmark_kind, profile_requested),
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

    def _benchmark_worker(self, applied: float, previous: float, output_root: Path,
                          benchmark_kind="native",
                          profile_requested: bool = False) -> None:
        failure = None
        run_dir = None
        try:
            if benchmark_kind == "native" and (
                not BENCHMARK.is_file() or not os.access(BENCHMARK, os.X_OK)
            ):
                raise SafetyError("native benchmark is not installed")
            if benchmark_kind == "furmark" and (
                FURMARK is None or not FURMARK.is_file() or not os.access(FURMARK, os.X_OK)
            ):
                raise SafetyError("FurMark is not installed or executable")
            if benchmark_kind not in {"native", "furmark"}:
                raise SafetyError("unknown benchmark type")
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

            now = datetime.now(timezone.utc)
            stamp = now.strftime("%Y%m%dT%H%M%S.%fZ")
            date_dir = output_root.resolve() / now.strftime("%Y-%m-%d")
            date_dir.mkdir(parents=True, exist_ok=True)
            prefix = "furmark-benchmark" if benchmark_kind == "furmark" else "rtx-benchmark"
            run_dir = date_dir / f"{prefix}-{stamp}"
            run_dir.mkdir(parents=True, exist_ok=False)
            plan = {
                "gpu_index": info.index,
                "gpu_name": info.name,
                "gpu_uuid": info.uuid,
                "power_limit_w": applied,
                "benchmark": benchmark_kind,
                "workloads": ["furmark"] if benchmark_kind == "furmark" else ["cuda", "tensor"],
                "duration_seconds_each": (
                    FURMARK_DURATION_SECONDS if benchmark_kind == "furmark"
                    else BENCHMARK_DURATION_SECONDS
                ),
                "matrix_size": BENCHMARK_MATRIX_SIZE,
                "tensor_precision": "fp16",
                "profile_requested": profile_requested,
                "profiler": str(NSIGHT_COMPUTE) if profile_requested else None,
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(plan, indent=2) + "\n", encoding="utf-8"
            )
            events = EventLog(run_dir / "events.jsonl")
            events.write(
                "desktop_benchmark_started", benchmark=benchmark_kind,
                power_limit_w=applied,
            )
            if profile_requested:
                if NSIGHT_COMPUTE is None:
                    raise SafetyError("Nsight Compute CLI is not installed")
                events.write("nsight_compute_profiling_enabled", profiler=str(NSIGHT_COMPUTE))
            deadline = time.monotonic() + BENCHMARK_OVERALL_TIMEOUT_SECONDS
            if benchmark_kind == "furmark":
                assert FURMARK is not None
                GLib.idle_add(self._show_benchmark_stage, "FurMark 4K")
                run_furmark_point(
                    info, applied, FURMARK, run_dir / f"{applied:g}W-furmark",
                    events, self.benchmark_stop, deadline,
                )
            else:
                args = SimpleNamespace(
                    duration=BENCHMARK_DURATION_SECONDS,
                    matrix_size=BENCHMARK_MATRIX_SIZE,
                    precision="fp16",
                    sample_interval=0.5,
                    max_temperature=DEFAULT_MAX_TEMPERATURE_C,
                    cooldown_temperature=45,
                    cooldown_timeout=120,
                )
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
                        profile_binary=NSIGHT_COMPUTE if profile_requested else None,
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
        self.benchmark_stage = workload
        self.benchmark_stage_started = time.monotonic()
        profiling = " with Nsight Compute" if self.profile_requested else ""
        self.status.set_text(
            f"Preparing {workload} benchmark{profiling}; live progress will appear here…"
        )
        return False

    def _show_restoring_limit(self, previous: float) -> bool:
        self.benchmark_stage = None
        self.benchmark_stage_started = None
        self.stop_button.set_sensitive(False)
        self.status.set_text(f"Benchmark stopped. Restoring the previous {previous:g} W limit…")
        return False

    def _benchmark_complete(self, directory: str, previous: float) -> bool:
        self.benchmarking = False
        self.benchmark_kind = None
        self.profile_requested = False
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
        self.benchmark_kind = None
        self.profile_requested = False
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
