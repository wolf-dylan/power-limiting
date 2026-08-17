#!/usr/bin/python3
"""GTK desktop control and telemetry logger for guarded RTX power limits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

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
    validate_hardware_guardrails,
    validate_live_sensors,
)
from gpu_power_test import CSV_COLUMNS, require_output_capacity


HELPER = Path("/usr/libexec/rtx-power-limiting/power_limit_helper.py")
REFRESH_SECONDS = 1
MAX_SESSION_LOG_BYTES = 100 * 1024 * 1024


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
        self.log = SessionLog()
        self.log.event("application_started", gpu_index=gpu_index)

        self.set_border_width(18)
        self.set_default_size(560, 360)
        self.connect("destroy", self._on_destroy)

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
        for title, fraction in (("Low", 0.50), ("Balanced", 0.67), ("Max safe", 0.90)):
            button = Gtk.Button(label=title)
            button.connect("clicked", self._preset, fraction)
            presets.pack_start(button, False, False, 0)
        grid.attach(presets, 1, control_row + 1, 3, 1)

        self.apply_button = Gtk.Button(label="Apply power limit")
        self.apply_button.set_sensitive(False)
        self.apply_button.connect("clicked", self._confirm_apply)
        grid.attach(self.apply_button, 1, control_row + 2, 1, 1)

        self.status = Gtk.Label(label="Starting fail-closed telemetry checks…", xalign=0)
        self.status.set_line_wrap(True)
        grid.attach(self.status, 0, control_row + 3, 4, 1)
        self.labels["log"].set_text(str(self.log.directory))

        GLib.timeout_add_seconds(REFRESH_SECONDS, self._schedule_refresh)
        self._schedule_refresh()

    def _on_destroy(self, *_args: object) -> None:
        self.log.event("application_closed")
        Gtk.main_quit()

    def _preset(self, _button: Gtk.Button, fraction: float) -> None:
        if self.info is None:
            return
        target = max(self.info.min_limit_w, self.info.default_limit_w * fraction)
        self.watts.set_value(min(target, safe_ceiling(self.info)))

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
        self.status.set_text("Sensors healthy. Changes require three idle samples and administrator approval.")
        self.apply_button.set_sensitive(HELPER.is_file() and not self.applying)
        self.refreshing = False
        return False

    def _show_failure(self, message: str) -> bool:
        self.status.set_text(f"SAFE STOP: {message}")
        self.apply_button.set_sensitive(False)
        self.refreshing = False
        return False

    def _confirm_apply(self, _button: Gtk.Button) -> None:
        if self.info is None:
            return
        try:
            target = validate_desktop_limit(self.info, self.watts.get_value())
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
            "required sensors are healthy. The UI never permits more than 90% of factory power."
        )
        dialog.add_button("Apply", Gtk.ResponseType.OK)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self.log.event("limit_change_cancelled", requested_w=target)
            return
        self.applying = True
        self.apply_button.set_sensitive(False)
        self.status.set_text("Running three-sample safety preflight…")
        threading.Thread(target=self._apply_worker, args=(target,), daemon=True).start()

    def _apply_worker(self, target: float) -> None:
        assert self.info is not None
        command = [
            "pkexec", str(HELPER), "--gpu-index", str(self.info.index),
            "--expected-uuid", self.info.uuid, "--watts", f"{target:g}",
        ]
        try:
            # Do not impose a timeout that could SIGKILL the helper during a driver write.
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip() or "authorization or helper failed"
                raise SafetyError(detail)
            payload = json.loads(result.stdout)
            self.log.event("limit_change_complete", **payload)
            GLib.idle_add(self._apply_complete, payload)
        except Exception as exc:
            try:
                self.log.event("limit_change_failed", requested_w=target, error=str(exc))
            except Exception:
                pass
            GLib.idle_add(self._apply_failed, str(exc))

    def _apply_complete(self, payload: dict[str, object]) -> bool:
        self.applying = False
        self.status.set_text(f"Verified power limit: {payload['applied_limit_w']:g} W")
        self._schedule_refresh()
        return False

    def _apply_failed(self, message: str) -> bool:
        self.applying = False
        self._show_dialog("Power limit unchanged", message, Gtk.MessageType.ERROR)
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
