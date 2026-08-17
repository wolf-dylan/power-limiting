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


if __name__ == "__main__":
    unittest.main()
