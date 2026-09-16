from pathlib import Path
import argparse
import math
import threading
import unittest
from unittest import mock

import gpu_power_test as harness


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.gpu = harness.GPUInfo(
            0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "GPU-abc", 200, 600, 600, 600,
        )

    def sensor_row(self, **overrides):
        row = {column: "0" for column in harness.CSV_COLUMNS}
        row.update({
            "uuid": self.gpu.uuid,
            "temperature.gpu": "51",
            "temperature.gpu.tlimit": "42",
            "power.draw": "180",
            "power.limit": "400",
            "enforced.power.limit": "400",
            "utilization.gpu": "99",
            "memory.used": "1024",
            "fan.speed": "30",
            "clocks_event_reasons.hw_thermal_slowdown": "Not Active",
            "clocks_event_reasons.hw_power_brake_slowdown": "Not Active",
            "clocks_event_reasons.sw_thermal_slowdown": "Not Active",
        })
        row.update(overrides)
        return row

    def test_supported_gpu_and_conservative_limits(self):
        harness.validate_gpu(self.gpu)
        self.assertEqual(harness.validate_limits(self.gpu, [400, 200, 400, 540]), [200, 400, 540])

    def test_rejects_out_of_range_or_nonfinite_limits(self):
        for watts in (199, 541, 600, 601, math.inf, math.nan):
            with self.subTest(watts=watts), self.assertRaises(harness.SafetyError):
                harness.validate_limits(self.gpu, [watts])

    def test_rejects_other_gpu_models(self):
        wrong = harness.GPUInfo(0, "NVIDIA GeForce RTX 4090", self.gpu.uuid, 100, 450, 450, 450)
        with self.assertRaisesRegex(harness.SafetyError, "unsupported GPU"):
            harness.validate_gpu(wrong)

    def test_rejects_inconsistent_driver_range(self):
        broken = harness.GPUInfo(0, self.gpu.name, self.gpu.uuid, 700, 600, 600, 600)
        with self.assertRaisesRegex(harness.SafetyError, "inconsistent"):
            harness.validate_gpu(broken)

    def test_sensor_validation_requires_identity_and_real_values(self):
        row = self.sensor_row()
        self.assertEqual(harness.validate_live_sensors(row, self.gpu.uuid), (51, 180))
        row["uuid"] = "GPU-other"
        with self.assertRaisesRegex(harness.SafetyError, "identity changed"):
            harness.validate_live_sensors(row, self.gpu.uuid)

    def test_monitor_stops_immediately_at_temperature_limit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.sensor_row(**{"temperature.gpu": "80", "temperature.gpu.tlimit": "13",
                                     "power.draw": "300", "utilization.gpu": "100",
                                     "memory.used": "4096"})
            stop = threading.Event()
            monitor = harness.Monitor(self.gpu.uuid, root / "telemetry.csv",
                                      harness.EventLog(root / "events.jsonl"), stop, 0.01, 80, 400,
                                      reader=lambda _: row)
            monitor.start(); monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertIn("reached cutoff", monitor.failure or "")

    def test_monitor_stops_after_first_sensor_failure(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop = threading.Event()
            calls = 0
            def broken_reader(_uuid):
                nonlocal calls
                calls += 1
                raise harness.SafetyError("sensor offline")
            monitor = harness.Monitor(self.gpu.uuid, root / "telemetry.csv",
                                      harness.EventLog(root / "events.jsonl"), stop, 0.01, 80, 400,
                                      reader=broken_reader)
            monitor.start(); monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertEqual(monitor.failure, "sensor offline")
            self.assertEqual(calls, 1)

    def test_monitor_stops_if_power_limit_changes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.sensor_row(**{"temperature.gpu": "50", "power.draw": "250",
                                     "power.limit": "500", "enforced.power.limit": "500",
                                     "utilization.gpu": "100", "memory.used": "4096"})
            stop = threading.Event()
            monitor = harness.Monitor(self.gpu.uuid, root / "telemetry.csv",
                                      harness.EventLog(root / "events.jsonl"), stop, 0.01, 80, 400,
                                      reader=lambda _: row)
            monitor.start(); monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertIn("power limit changed", monitor.failure or "")

    def test_monitor_stops_on_sustained_power_excess(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.sensor_row(**{"power.draw": "425"})
            stop = threading.Event()
            monitor = harness.Monitor(self.gpu.uuid, root / "telemetry.csv",
                                      harness.EventLog(root / "events.jsonl"), stop, 0.01, 80, 400,
                                      reader=lambda _: row)
            monitor.start(); monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertIn("sustained power draw", monitor.failure or "")

    def test_monitor_fails_closed_when_csv_cannot_open(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop = threading.Event()
            monitor = harness.Monitor(self.gpu.uuid, root, harness.EventLog(root / "events.jsonl"),
                                      stop, 0.01, 80, 400, reader=lambda _: {})
            monitor.start()
            self.assertTrue(monitor.ready.wait(timeout=1))
            monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertIn("telemetry logger failed", monitor.failure or "")

    def test_query_gpu_parses_exactly_one_card(self):
        output = "0, NVIDIA RTX 6000 Ada Generation, GPU-123, 100, 300, 300, 250"
        with mock.patch.object(harness, "run_command", return_value=output):
            info = harness.query_gpu(0)
        self.assertEqual(info.default_limit_w, 300)
        self.assertEqual(info.current_limit_w, 250)

    def test_query_gpu_rejects_fractional_index(self):
        output = "0.5, NVIDIA RTX 6000 Ada Generation, GPU-123, 100, 300, 300, 250"
        with mock.patch.object(harness, "run_command", return_value=output), \
             self.assertRaisesRegex(harness.SafetyError, "non-integer"):
            harness.query_gpu(0)

    def test_never_raises_above_preexisting_limit(self):
        capped = harness.GPUInfo(0, self.gpu.name, self.gpu.uuid, 200, 600, 600, 300)
        with self.assertRaisesRegex(harness.SafetyError, "pre-existing limit"):
            harness.validate_limits(capped, [301])

    def test_guardrails_reject_insufficient_thermal_margin(self):
        row = self.sensor_row(**{"temperature.gpu": "70", "temperature.gpu.tlimit": "10"})
        with self.assertRaisesRegex(harness.HardwareGuardrailError, "lacks a 10 C margin"):
            harness.validate_hardware_guardrails(row, 75, 400)

    def test_guardrails_reject_power_brake(self):
        row = self.sensor_row(**{"clocks_event_reasons.hw_power_brake_slowdown": "Active"})
        with self.assertRaisesRegex(harness.HardwareGuardrailError, "unsafe clock event"):
            harness.validate_hardware_guardrails(row, 75, 400)

    def test_guardrails_reject_stopped_fan_when_hot(self):
        row = self.sensor_row(**{"temperature.gpu": "65", "temperature.gpu.tlimit": "28",
                                 "fan.speed": "0"})
        with self.assertRaisesRegex(harness.HardwareGuardrailError, "fan reports 0%"):
            harness.validate_hardware_guardrails(row, 75, 400)

    def test_set_power_limit_uses_uuid_without_shell(self):
        with mock.patch.object(harness, "run_command", return_value="") as command:
            harness.set_power_limit("GPU-safe", 300)
        command.assert_called_once_with(["nvidia-smi", "--id=GPU-safe", "--power-limit=300"])

    def test_workload_environment_pins_verified_uuid(self):
        with mock.patch.dict(harness.os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-wrong"}):
            environment = harness.workload_environment("GPU-verified")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "GPU-verified")

    def test_workload_result_requires_valid_finite_measurements(self):
        import tempfile
        valid = {"mode": "tensor", "device_name": self.gpu.name, "iterations": 10,
                 "elapsed_seconds": 1.0, "tflops": 2.0, "checksum": 0.5, "finite": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            self.assertEqual(harness.validate_workload_result(path, "tensor")["iterations"], 10)
            valid["tflops"] = float("nan")
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            with self.assertRaisesRegex(harness.SafetyError, "invalid measurements"):
                harness.validate_workload_result(path, "tensor")
            valid["tflops"] = 2.0
            valid["iterations"] = True
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            with self.assertRaisesRegex(harness.SafetyError, "non-numeric measurements"):
                harness.validate_workload_result(path, "tensor")

    def test_workload_sensor_summary_calculates_power_relative_metrics(self):
        import tempfile

        result = {
            "mode": "cuda", "device_name": self.gpu.name, "iterations": 10,
            "elapsed_seconds": 2.0, "tflops": 50.0, "checksum": 1.0, "finite": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            telemetry = Path(directory) / "telemetry.csv"
            telemetry.write_text(
                "power.draw,temperature.gpu,utilization.gpu\n"
                "400,60,90\n500,70,100\n", encoding="utf-8"
            )
            summary = harness.summarize_workload_sensors(telemetry, result, 600)
        self.assertEqual(summary["sensor_samples"], 2)
        self.assertEqual(summary["average_power_w"], 450.0)
        self.assertEqual(summary["average_power_fraction_of_limit"], 0.75)
        self.assertAlmostEqual(summary["tflops_per_watt"], 50.0 / 450.0)
        self.assertAlmostEqual(summary["tflops_per_100w_of_limit"], 50.0 / 6)

    def test_workload_parser(self):
        self.assertEqual(harness.parse_workloads("cuda,tensor,cuda"), ["cuda", "tensor"])
        with self.assertRaises(Exception):
            harness.parse_workloads("graphics")

    def test_strict_argument_bounds(self):
        base = argparse.Namespace(duration=10, sample_interval=0.5, matrix_size=4096,
                                  max_temperature=75, cooldown_temperature=45,
                                  cooldown_timeout=600)
        for field, value in (("duration", 601), ("sample_interval", 1.1),
                             ("matrix_size", 8193), ("max_temperature", 81),
                             ("cooldown_temperature", 51)):
            with self.subTest(field=field), self.assertRaises(harness.SafetyError):
                values = vars(base).copy(); values[field] = value
                harness.validate_args(argparse.Namespace(**values))

    def test_all_floating_settings_reject_nan_and_infinity(self):
        base = argparse.Namespace(duration=10, sample_interval=0.5, matrix_size=4096,
                                  max_temperature=75, cooldown_temperature=45,
                                  cooldown_timeout=600)
        for field in ("duration", "sample_interval", "max_temperature",
                      "cooldown_temperature", "cooldown_timeout"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(field=field, value=value), \
                     self.assertRaisesRegex(harness.SafetyError, "finite"):
                    values = vars(base).copy()
                    values[field] = value
                    harness.validate_args(argparse.Namespace(**values))

    def test_cancelled_cooldown_never_reads_sensors(self):
        stop = threading.Event()
        stop.set()
        with mock.patch.object(harness, "sensor_row") as reader, \
             self.assertRaisesRegex(harness.SafetyError, "cancelled"):
            harness.wait_until_cool(
                self.gpu.uuid, 45, 30, mock.Mock(), cancel_event=stop
            )
        reader.assert_not_called()

    def test_cooldown_waits_for_residual_power_and_utilization(self):
        cooling = self.sensor_row(**{
            "temperature.gpu": "40", "power.draw": "114.67",
            "utilization.gpu": "20",
        })
        idle = self.sensor_row(**{
            "temperature.gpu": "40", "power.draw": "25",
            "utilization.gpu": "0",
        })
        events = mock.Mock()
        with mock.patch.object(harness, "sensor_row", side_effect=[cooling, idle]), \
             mock.patch.object(harness.time, "monotonic", return_value=0), \
             mock.patch.object(harness.time, "sleep") as sleeper:
            harness.wait_until_cool(self.gpu.uuid, 45, 30, events)
        sleeper.assert_called_once_with(5.0)
        events.write.assert_called_once_with(
            "cooling", temperature_c=40.0, target_c=45, power_w=114.67,
            target_power_w=harness.MAX_IDLE_POWER_W, utilization_percent=20.0,
            target_utilization_percent=harness.MAX_IDLE_UTILIZATION_PERCENT,
        )

    def test_expired_overall_deadline_prevents_idle_check_and_launch(self):
        import tempfile

        args = argparse.Namespace(cooldown_temperature=45, cooldown_timeout=600,
                                  sample_interval=0.5, max_temperature=75, duration=60,
                                  matrix_size=4096, precision="fp16")
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "wait_until_cool"), \
             mock.patch.object(harness, "require_idle_exclusive_gpu") as idle, \
             mock.patch.object(harness.subprocess, "Popen") as popen, \
             self.assertRaisesRegex(harness.SafetyError, "overall safety timeout"):
            harness.run_workload_point(
                self.gpu, 300, "cuda", args, Path(directory) / "point", mock.Mock(),
                apply_power_limit=False, overall_deadline=0,
            )
        idle.assert_not_called()
        popen.assert_not_called()

    def test_monitor_rejects_foreign_compute_process(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.sensor_row(**{
                "temperature.gpu": "50", "temperature.gpu.tlimit": "43",
                "power.draw": "250", "utilization.gpu": "100", "memory.used": "4096",
            })
            stop = threading.Event()
            with mock.patch.object(harness, "active_compute_processes", return_value=[
                {"pid": "99", "process_name": "foreign", "gpu_uuid": self.gpu.uuid}
            ]):
                monitor = harness.Monitor(
                    self.gpu.uuid, root / "telemetry.csv",
                    harness.EventLog(root / "events.jsonl"), stop, 0.01, 80, 400,
                    reader=lambda _: row, enforce_exclusive=True,
                )
                monitor.set_expected_compute_pid(42)
                monitor.start()
                monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertIn("unexpected compute process", monitor.failure or "")

    def test_monitor_allows_profiler_child_in_workload_process_group(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop = threading.Event()

            def read_once(_uuid):
                stop.set()
                return self.sensor_row()

            with mock.patch.object(harness, "active_compute_processes", return_value=[
                {"pid": "43", "process_name": "gemm_workload", "gpu_uuid": self.gpu.uuid}
            ]), mock.patch.object(harness.os, "getpgid", return_value=42):
                monitor = harness.Monitor(
                    self.gpu.uuid, root / "telemetry.csv",
                    harness.EventLog(root / "events.jsonl"), stop, 0.01, 75, 400,
                    reader=read_once, enforce_exclusive=True,
                )
                monitor.set_expected_compute_pid(42)
                monitor.start()
                monitor.join(timeout=1)
            self.assertIsNone(monitor.failure)

    def test_monitor_process_check_waits_for_launch_registration(self):
        monitor = harness.Monitor(
            self.gpu.uuid, Path("unused.csv"), mock.Mock(), threading.Event(),
            0.5, 75, 400, enforce_exclusive=True,
        )
        checked = threading.Event()
        result = []

        def check_processes():
            result.extend(monitor._unexpected_compute_processes())
            checked.set()

        monitor.begin_compute_process_launch()
        with mock.patch.object(harness, "active_compute_processes", return_value=[
            {"pid": "43", "process_name": "gemm_workload", "gpu_uuid": self.gpu.uuid}
        ]), mock.patch.object(harness.os, "getpgid", return_value=42):
            checker = threading.Thread(target=check_processes)
            checker.start()
            self.assertFalse(checked.wait(0.05))
            monitor.finish_compute_process_launch(42)
            checker.join(timeout=1)
        self.assertTrue(checked.is_set())
        self.assertEqual(result, [])

    def test_process_group_cleanup_escalates_to_sigkill(self):
        process = mock.Mock(pid=1234)
        process.poll.return_value = None
        alive = {"value": True}

        def kill_group(_pid, signum):
            if signum == harness.signal.SIGKILL:
                alive["value"] = False

        with mock.patch.object(harness.os, "killpg", side_effect=kill_group) as killpg, \
             mock.patch.object(harness, "_process_group_exists",
                               side_effect=lambda _pid: alive["value"]), \
             mock.patch.object(harness.time, "monotonic", side_effect=[0.0, 4.0, 5.0]), \
             mock.patch.object(harness.time, "sleep"):
            harness.terminate_process(process)
        self.assertEqual(killpg.call_args_list, [
            mock.call(1234, harness.signal.SIGTERM),
            mock.call(1234, harness.signal.SIGKILL),
        ])
        process.terminate.assert_not_called()
        process.kill.assert_not_called()

    def test_process_group_signal_error_is_treated_as_unverified_teardown(self):
        process = mock.Mock(pid=1234)
        with mock.patch.object(
            harness.os, "killpg", side_effect=PermissionError("denied")
        ), self.assertRaisesRegex(harness.WorkloadTerminationError, "could not verify"):
            harness.terminate_process(process)

    def test_real_process_group_cleanup_kills_term_resistant_descendant(self):
        import os
        import subprocess
        import sys
        import tempfile
        import time

        child_code = (
            "import signal,time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
        )
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            leader_code = (
                "import pathlib,signal,subprocess,sys,time; "
                f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
                f"pathlib.Path({str(pid_path)!r}).write_text(str(p.pid)); "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", leader_code], start_new_session=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 2
                while not pid_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(pid_path.exists(), "descendant did not start")
                child_pid = int(pid_path.read_text())
                with mock.patch.object(harness, "PROCESS_TERM_GRACE_SECONDS", 0.1), \
                     mock.patch.object(harness, "PROCESS_KILL_GRACE_SECONDS", 1.0):
                    harness.terminate_process(process)
                self.assertIsNotNone(process.poll())
                try:
                    stat = Path(f"/proc/{child_pid}/stat").read_text(encoding="ascii")
                except FileNotFoundError:
                    stat = ""
                if stat:
                    state = stat[stat.rfind(")") + 2:].split()[0]
                    self.assertEqual(state, "Z")
            finally:
                try:
                    os.killpg(process.pid, harness.signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=2)

    def test_output_capacity_fails_closed(self):
        usage = type("Usage", (), {"free": 1024})()
        with mock.patch.object(harness.shutil, "disk_usage", return_value=usage), \
             self.assertRaisesRegex(harness.SafetyError, "at least 100 MiB"):
            harness.require_output_capacity(Path("."))

    def test_verify_applied_limit_accepts_one_watt_rounding(self):
        rounded = harness.GPUInfo(0, self.gpu.name, self.gpu.uuid, 200, 600, 600, 299.5)
        with mock.patch.object(harness, "query_gpu", return_value=rounded):
            self.assertEqual(harness.verify_applied_limit(0, 300, self.gpu.uuid), rounded)

    def test_live_run_requires_privilege_before_output_creation(self):
        args = ["run", "--gpu", "0", "--power-limits", "300", "--duration", "10"]
        with mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=1000):
            self.assertEqual(harness.main(args), 2)

    def test_run_point_never_launches_without_initial_sensor_sample(self):
        import tempfile

        class FailedMonitor:
            def __init__(self, *_args, **_kwargs):
                self.ready = threading.Event()
                self.failure = "telemetry unavailable"
                self.ident = None
            def start(self):
                self.ready.set()
            def is_alive(self):
                return False

        args = argparse.Namespace(cooldown_temperature=55, cooldown_timeout=30,
                                  sample_interval=1, max_temperature=80, duration=10,
                                  matrix_size=256, precision="fp16")
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "wait_until_cool"), \
             mock.patch.object(harness, "require_idle_exclusive_gpu"), \
             mock.patch.object(harness, "set_power_limit"), \
             mock.patch.object(harness, "verify_applied_limit"), \
             mock.patch.object(harness, "Monitor", FailedMonitor), \
             mock.patch.object(harness.subprocess, "Popen") as popen:
            events = harness.EventLog(Path(directory) / "events.jsonl")
            with self.assertRaisesRegex(harness.SafetyError, "telemetry unavailable"):
                harness.run_point(self.gpu, 400, "cuda", args, Path(directory) / "point", events)
            popen.assert_not_called()

    def test_monitor_failure_during_final_process_check_prevents_launch(self):
        import tempfile

        class RacingMonitor:
            def __init__(self, *_args, **_kwargs):
                self.ready = threading.Event()
                self.failure = None
                self.ident = None
                self.stop = _args[3]
            def start(self):
                self.ready.set()
            def is_alive(self):
                return False
            def set_expected_compute_pid(self, _pid):
                pass

        monitor = RacingMonitor(None, None, None, threading.Event())

        def lose_monitor(_uuid):
            monitor.failure = "watchdog failed during process check"
            monitor.stop.set()
            return []

        args = argparse.Namespace(cooldown_temperature=45, cooldown_timeout=30,
                                  sample_interval=0.5, max_temperature=75, duration=10,
                                  matrix_size=256, precision="fp16")
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "wait_until_cool"), \
             mock.patch.object(harness, "require_idle_exclusive_gpu"), \
             mock.patch.object(harness, "verify_applied_limit"), \
             mock.patch.object(harness, "Monitor", return_value=monitor), \
             mock.patch.object(harness, "active_compute_processes", side_effect=lose_monitor), \
             mock.patch.object(harness.subprocess, "Popen") as popen, \
             self.assertRaisesRegex(harness.SafetyError, "watchdog failed"):
            harness.run_workload_point(
                self.gpu, 400, "cuda", args, Path(directory) / "point", mock.Mock(),
                apply_power_limit=False,
            )
        popen.assert_not_called()

    def test_existing_limit_workload_never_writes_power_limit(self):
        import tempfile

        args = argparse.Namespace(cooldown_temperature=45, cooldown_timeout=600,
                                  sample_interval=0.5, max_temperature=75, duration=60,
                                  matrix_size=4096, precision="fp16")
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "wait_until_cool"), \
             mock.patch.object(harness, "require_idle_exclusive_gpu"), \
             mock.patch.object(harness, "set_power_limit") as setter, \
             mock.patch.object(
                 harness, "verify_applied_limit", side_effect=harness.SafetyError("changed")
             ), self.assertRaisesRegex(harness.SafetyError, "changed"):
            harness.run_workload_point(
                self.gpu, 300, "cuda", args, Path(directory) / "point", mock.Mock(),
                apply_power_limit=False,
            )
        setter.assert_not_called()

    def test_main_restores_original_limit_after_point_failure(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=0), \
             mock.patch.object(harness, "run_point", side_effect=harness.SafetyError("workload failed")), \
             mock.patch.object(harness, "verify_applied_limit",
                               side_effect=[harness.SafetyError("still changed"), self.gpu]), \
             mock.patch.object(harness, "set_power_limit") as setter:
            result = harness.main(["run", "--gpu", "0", "--power-limits", "300",
                                   "--duration", "10", "--output-dir", directory])
        self.assertEqual(result, 2)
        setter.assert_called_once_with(self.gpu.uuid, self.gpu.current_limit_w)

    def test_cleanup_log_failure_does_not_trigger_an_extra_driver_write(self):
        import tempfile

        def flaky_log(_self, event, **_details):
            if event != "run_started":
                raise OSError("log filesystem failed")

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=0), \
             mock.patch.object(harness, "run_point", side_effect=harness.SafetyError("stop")), \
             mock.patch.object(harness, "verify_applied_limit", return_value=self.gpu), \
             mock.patch.object(harness, "set_power_limit") as setter, \
             mock.patch.object(harness.EventLog, "write", new=flaky_log):
            result = harness.main([
                "run", "--gpu", "0", "--power-limits", "300", "--duration", "10",
                "--output-dir", directory,
            ])
        self.assertEqual(result, 2)
        setter.assert_not_called()

    def test_main_restores_original_signal_handlers(self):
        import tempfile
        original_int = harness.signal.getsignal(harness.signal.SIGINT)
        original_term = harness.signal.getsignal(harness.signal.SIGTERM)
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=0), \
             mock.patch.object(harness, "run_point", side_effect=harness.SafetyError("stop")), \
             mock.patch.object(harness, "verify_applied_limit", return_value=self.gpu):
            harness.main(["run", "--gpu", "0", "--power-limits", "300", "--duration", "10",
                          "--output-dir", directory])
        self.assertEqual(harness.signal.getsignal(harness.signal.SIGINT), original_int)
        self.assertEqual(harness.signal.getsignal(harness.signal.SIGTERM), original_term)

    def test_restore_failure_returns_critical_status_and_restores_handlers(self):
        import tempfile
        original_int = harness.signal.getsignal(harness.signal.SIGINT)
        original_term = harness.signal.getsignal(harness.signal.SIGTERM)
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=0), \
             mock.patch.object(harness, "run_point", side_effect=harness.SafetyError("stop")), \
             mock.patch.object(harness, "verify_applied_limit",
                               side_effect=harness.SafetyError("not restored")), \
             mock.patch.object(harness, "set_power_limit"):
            result = harness.main(["run", "--gpu", "0", "--power-limits", "300",
                                   "--duration", "10", "--output-dir", directory])
        self.assertEqual(result, 3)
        self.assertEqual(harness.signal.getsignal(harness.signal.SIGINT), original_int)
        self.assertEqual(harness.signal.getsignal(harness.signal.SIGTERM), original_term)

    def test_cli_refuses_to_raise_limit_if_process_group_survives(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(harness, "query_gpu", return_value=self.gpu), \
             mock.patch.object(harness.os, "geteuid", return_value=0), \
             mock.patch.object(
                 harness, "run_point",
                 side_effect=harness.WorkloadTerminationError("group remains alive"),
             ), mock.patch.object(harness, "set_power_limit") as setter, \
             mock.patch.object(harness, "verify_applied_limit") as verifier:
            result = harness.main([
                "run", "--gpu", "0", "--power-limits", "300", "--duration", "10",
                "--output-dir", directory,
            ])
        self.assertEqual(result, 3)
        setter.assert_not_called()
        verifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
