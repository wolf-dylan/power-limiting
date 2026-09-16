from pathlib import Path
import csv
import io
import json
import math
import os
import tempfile
import sys
import threading
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "desktop"))
import power_limit_common as common
import power_limit_helper as helper
import power_limit_ui as ui
from telemetry_history import TelemetryHistory


class TelemetryHistoryTests(unittest.TestCase):
    def test_history_keeps_only_the_newest_samples(self):
        history = TelemetryHistory(max_samples=3)
        for second in range(5):
            history.append(second, 30 + second, 50 + second, second, 1000 + second, 300)
        samples = history.snapshot()
        self.assertEqual([sample.timestamp for sample in samples], [2.0, 3.0, 4.0])
        self.assertEqual(samples[-1].power_w, 54.0)
        self.assertEqual(samples[-1].memory_clock_mhz, 1004.0)

    def test_history_rejects_invalid_graph_values(self):
        history = TelemetryHistory()
        for values in (
            (0, 30, 50, 101, 1000, 300),
            (0, 30, -1, 0, 1000, 300),
            (0, 30, 50, 0, -1, 300),
            (0, 30, 50, 0, 1000, 0),
            (0, float("nan"), 50, 0, 1000, 300),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                history.append(*values)


class SessionLogTests(unittest.TestCase):
    def test_recording_is_explicit_and_each_file_has_clean_boundaries(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            os.environ, {"XDG_STATE_HOME": directory}
        ), mock.patch.object(ui, "require_output_capacity"):
            log = ui.SessionLog()
            row = {field: f"value-{field}" for field in ui.CSV_COLUMNS}

            self.assertFalse(log.sensor(row))
            self.assertEqual(list(log.directory.glob("telemetry-*.csv")), [])

            first = log.start_recording()
            self.assertTrue(log.sensor(row))
            stopped = log.stop_recording()
            self.assertEqual(stopped, (first, 1))
            self.assertFalse(log.sensor(row))

            second = log.start_recording()
            self.assertNotEqual(first, second)
            self.assertEqual(log.stop_recording(), (second, 0))

            with first.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows, [row])
            with second.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])

    def test_start_rejects_an_already_active_recording(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            os.environ, {"XDG_STATE_HOME": directory}
        ), mock.patch.object(ui, "require_output_capacity"):
            log = ui.SessionLog()
            log.start_recording()
            with self.assertRaisesRegex(common.SafetyError, "already active"):
                log.start_recording()


class FurMarkIntegrationTests(unittest.TestCase):
    def test_furmark_command_is_timed_uncapped_and_exports_results(self):
        command = ui.furmark_command(
            Path("/opt/furmark/furmark"), 2, 120, Path("/tmp/furmark-results")
        )
        self.assertEqual(command[0], "/opt/furmark/furmark")
        self.assertEqual(command[command.index("--gpu-index") + 1], "2")
        self.assertEqual(command[command.index("--width") + 1], "3840")
        self.assertEqual(command[command.index("--height") + 1], "2160")
        self.assertEqual(command[command.index("--vsync") + 1], "0")
        self.assertEqual(command[command.index("--duration-ms") + 1], "120000")
        self.assertEqual(
            command[command.index("--export-dir") + 1], "/tmp/furmark-results"
        )
        self.assertIn("--benchmark", command)
        self.assertIn("--no-score-box", command)

    def test_emergency_stop_defers_lease_release_until_workload_cleanup(self):
        window = mock.Mock()
        window.benchmarking = True
        window.lease_active = True
        window.benchmark_stop = threading.Event()
        window.lease_release = threading.Event()
        window.lease_error = None

        ui.PowerLimitWindow._emergency_stop(window, mock.Mock())

        self.assertTrue(window.benchmark_stop.is_set())
        self.assertFalse(window.lease_release.is_set())


class DesktopSafetyTests(unittest.TestCase):
    def setUp(self):
        self.gpu = common.GPUInfo(
            0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "GPU-safe",
            150.0, 600.0, 600.0, 300.0,
        )
        guardian = mock.patch.object(helper, "start_lease_guardian", return_value=(123, 456))
        guardian_finish = mock.patch.object(helper, "finish_lease_guardian")
        self.guardian_start = guardian.start()
        self.guardian_finish = guardian_finish.start()
        self.addCleanup(guardian.stop)
        self.addCleanup(guardian_finish.stop)

    def sensor(self, **updates):
        row = {
            "uuid": self.gpu.uuid,
            "temperature.gpu": "30",
            "temperature.gpu.tlimit": "60",
            "power.draw": "50",
            "power.limit": "300",
            "enforced.power.limit": "300",
            "utilization.gpu": "0",
            "memory.used": "0",
            "fan.speed": "30",
            "clocks_event_reasons.hw_thermal_slowdown": "Not Active",
            "clocks_event_reasons.hw_power_brake_slowdown": "Not Active",
            "clocks_event_reasons.sw_thermal_slowdown": "Not Active",
        }
        row.update(updates)
        return row

    def test_desktop_ceiling_reaches_factory_limit(self):
        uncapped = common.GPUInfo(
            self.gpu.index, self.gpu.name, self.gpu.uuid,
            self.gpu.min_limit_w, self.gpu.max_limit_w, self.gpu.default_limit_w, 600.0,
        )
        self.assertEqual(common.safe_ceiling(uncapped), 600.0)
        self.assertEqual(common.validate_desktop_limit(uncapped, 540), 540.0)
        self.assertEqual(common.validate_desktop_limit(uncapped, 600), 600.0)
        with self.assertRaises(common.SafetyError):
            common.validate_desktop_limit(uncapped, 601)

    def test_desktop_can_raise_a_lower_current_limit(self):
        self.assertEqual(common.validate_desktop_limit(self.gpu, 300), 300.0)
        self.assertEqual(common.validate_desktop_limit(self.gpu, 540), 540.0)
        self.assertEqual(common.validate_desktop_limit(self.gpu, 600), 600.0)
        with self.assertRaises(common.SafetyError):
            common.validate_desktop_limit(self.gpu, float("nan"))
        with self.assertRaises(common.SafetyError):
            common.validate_desktop_limit(self.gpu, True)

    def test_preflight_requires_three_safe_idle_samples(self):
        with mock.patch.object(common, "query_gpu", return_value=self.gpu), \
             mock.patch.object(common, "active_compute_processes", return_value=[]), \
             mock.patch.object(common.time, "sleep") as sleeper:
            rows = common.preflight_power_change(self.gpu, reader=lambda _uuid: self.sensor())
        self.assertEqual(len(rows), 3)
        self.assertEqual(sleeper.call_count, 2)

    def test_preflight_rejects_compute_process(self):
        with mock.patch.object(common, "query_gpu", return_value=self.gpu), \
             mock.patch.object(common, "active_compute_processes", return_value=[{"pid": "1"}]), \
             self.assertRaisesRegex(common.SafetyError, "active compute"):
            common.preflight_power_change(self.gpu, reader=lambda _uuid: self.sensor())

    def test_preflight_rejects_hot_or_throttled_gpu(self):
        with mock.patch.object(common, "query_gpu", return_value=self.gpu), \
             mock.patch.object(common, "active_compute_processes", return_value=[]), \
             self.assertRaises(common.SafetyError):
            common.preflight_power_change(
                self.gpu, reader=lambda _uuid: self.sensor(**{"temperature.gpu": "51"})
            )

    def test_helper_requires_policykit(self):
        with mock.patch.object(helper.os, "geteuid", return_value=0), \
             mock.patch.dict(helper.os.environ, {}, clear=True), \
             self.assertRaisesRegex(common.SafetyError, "PolicyKit"):
            helper.run_leased_limit(0, self.gpu.uuid, 250, 60)

    def test_helper_rolls_back_an_uncertain_write(self):
        with mock.patch.object(helper, "set_power_limit",
                               side_effect=[common.SafetyError("uncertain write"), None]) as setter, \
             mock.patch.object(helper, "verify_applied_limit", return_value=self.gpu), \
             self.assertRaisesRegex(common.SafetyError, "uncertain write"):
            helper.write_verified_limit(self.gpu, 250, self.gpu.current_limit_w)
        self.assertEqual(setter.call_args_list, [
            mock.call(self.gpu.uuid, 250.0),
            mock.call(self.gpu.uuid, self.gpu.current_limit_w),
        ])

    def test_final_check_rejects_process_appearing_after_preflight(self):
        with mock.patch.object(common, "query_gpu", return_value=self.gpu), \
             mock.patch.object(common, "active_compute_processes", return_value=[{"pid": "9"}]), \
             self.assertRaisesRegex(common.SafetyError, "appeared after preflight"):
            common.final_power_change_check(self.gpu)

    def test_final_check_rejects_sensor_change_after_preflight(self):
        with mock.patch.object(common, "query_gpu", return_value=self.gpu), \
             mock.patch.object(common, "active_compute_processes", return_value=[]), \
             mock.patch.object(common, "sensor_row",
                               return_value=self.sensor(**{"temperature.gpu": "51"})), \
             self.assertRaisesRegex(common.SafetyError, "rose after preflight"):
            common.final_power_change_check(self.gpu)

    def test_helper_payload_rejects_malformed_or_mismatched_values(self):
        valid = {
            "phase": "applied", "gpu_uuid": self.gpu.uuid, "changed": True,
            "previous_limit_w": 300.0, "applied_limit_w": 400.0,
        }
        self.assertEqual(
            common.validate_helper_payload(self.gpu, 400, valid, leased=True), valid
        )
        invalid = (
            None,
            {**valid, "gpu_uuid": "GPU-wrong"},
            {**valid, "applied_limit_w": 401.1},
            {**valid, "previous_limit_w": math.nan},
            {**valid, "changed": 1},
            {**valid, "phase": "restored"},
        )
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(common.SafetyError):
                common.validate_helper_payload(self.gpu, 400, payload, leased=True)

    def test_policykit_identity_validation_is_strict(self):
        with mock.patch.object(helper.os, "geteuid", return_value=0):
            for uid in ("", "0", "-1", "1\n2", "root"):
                with self.subTest(uid=uid), mock.patch.dict(
                    helper.os.environ, {"PKEXEC_UID": uid}, clear=True
                ), self.assertRaises(common.SafetyError):
                    helper.validate_policykit_request(0, self.gpu.uuid)

    def test_restore_argument_is_not_exposed(self):
        with mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
            helper.parser().parse_args([
                "--gpu-index", "0", "--expected-uuid", self.gpu.uuid,
                "--restore-watts", "600",
            ])

    def test_cli_helper_requires_a_bounded_lease(self):
        with mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
            helper.parser().parse_args([
                "--gpu-index", "0", "--expected-uuid", self.gpu.uuid,
                "--watts", "250",
            ])

    def test_temporary_lease_records_and_restores_exact_original(self):
        applied = common.GPUInfo(
            self.gpu.index, self.gpu.name, self.gpu.uuid,
            self.gpu.min_limit_w, self.gpu.max_limit_w, self.gpu.default_limit_w, 250.0,
        )
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)), \
             mock.patch.object(helper, "validate_policykit_request", return_value=1000), \
             mock.patch.object(helper, "arm_parent_death_signal"), \
             mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
             mock.patch.object(helper, "query_gpu",
                               side_effect=[self.gpu, applied, applied, applied]), \
             mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
             mock.patch.object(helper, "final_power_change_check",
                               side_effect=[self.gpu, applied]), \
             mock.patch.object(helper, "wait_for_lease_release", return_value="released"), \
             mock.patch.object(helper, "write_verified_limit",
                               side_effect=[applied, self.gpu]) as writer, \
             mock.patch.object(helper.sys, "stdout", io.StringIO()):
            result = helper.run_leased_limit(0, self.gpu.uuid, 250, 60)
            journal = Path(directory) / f"{self.gpu.uuid}.json"
            self.assertFalse(journal.exists())
        self.assertTrue(result["restored"])
        self.assertEqual(result["applied_limit_w"], self.gpu.current_limit_w)
        self.assertEqual(writer.call_args_list[1], mock.call(
            applied, 300.0, 250.0, keep_target_after_verification=True
        ))
        self.guardian_finish.assert_called_with(123, 456, True)

    def test_lease_restores_supported_original_even_if_above_factory_default(self):
        original = common.GPUInfo(
            0, self.gpu.name, self.gpu.uuid, 150.0, 700.0, 600.0, 650.0,
        )
        applied = common.GPUInfo(
            0, self.gpu.name, self.gpu.uuid, 150.0, 700.0, 600.0, 500.0,
        )
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)), \
             mock.patch.object(helper, "validate_policykit_request", return_value=1000), \
             mock.patch.object(helper, "arm_parent_death_signal"), \
             mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
             mock.patch.object(helper, "query_gpu",
                               side_effect=[original, applied, applied, applied]), \
             mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
             mock.patch.object(helper, "final_power_change_check",
                               side_effect=[original, applied]), \
             mock.patch.object(helper, "wait_for_lease_release", return_value="released"), \
             mock.patch.object(helper, "write_verified_limit",
                               side_effect=[applied, original]) as writer, \
             mock.patch.object(helper.sys, "stdout", io.StringIO()):
            result = helper.run_leased_limit(0, original.uuid, 500, 60)
        self.assertTrue(result["restored"])
        self.assertEqual(writer.call_args_list[1], mock.call(
            applied, 650.0, 500.0, keep_target_after_verification=True
        ))

    def test_lease_interruption_still_attempts_recorded_restore(self):
        applied = common.GPUInfo(
            self.gpu.index, self.gpu.name, self.gpu.uuid,
            self.gpu.min_limit_w, self.gpu.max_limit_w, self.gpu.default_limit_w, 250.0,
        )
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)), \
             mock.patch.object(helper, "validate_policykit_request", return_value=1000), \
             mock.patch.object(helper, "arm_parent_death_signal"), \
             mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
             mock.patch.object(helper, "query_gpu", side_effect=[self.gpu, applied]), \
             mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
             mock.patch.object(helper, "final_power_change_check", return_value=self.gpu), \
             mock.patch.object(helper, "wait_for_lease_release",
                               side_effect=helper.LeaseInterrupted("owner exited")), \
             mock.patch.object(helper, "write_verified_limit", return_value=applied), \
             mock.patch.object(helper, "restore_recorded_lease",
                               return_value={"restored": True}) as restore, \
             mock.patch.object(helper.sys, "stdout", io.StringIO()), \
             self.assertRaisesRegex(helper.LeaseInterrupted, "owner exited"):
            helper.run_leased_limit(0, self.gpu.uuid, 250, 60)
        restore.assert_called_once()

    def test_uncertain_write_with_failed_rollback_retains_recovery_journal(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)), \
             mock.patch.object(helper, "validate_policykit_request", return_value=1000), \
             mock.patch.object(helper, "arm_parent_death_signal"), \
             mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
             mock.patch.object(helper, "query_gpu", return_value=self.gpu), \
             mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
             mock.patch.object(helper, "final_power_change_check", return_value=self.gpu), \
             mock.patch.object(
                 helper, "write_verified_limit",
                 side_effect=helper.CriticalPowerStateError("rollback unverified"),
             ):
            with self.assertRaisesRegex(helper.CriticalPowerStateError, "rollback unverified"):
                helper.run_leased_limit(0, self.gpu.uuid, 250, 60)
            self.assertTrue((Path(directory) / f"{self.gpu.uuid}.json").exists())
        self.guardian_finish.assert_called_with(123, 456, False)

    def test_verified_restoration_is_not_undone_by_deferred_signal(self):
        calls = 0

        def masks(operation, _signals):
            nonlocal calls
            calls += 1
            if operation == helper.signal.SIG_BLOCK:
                return set()
            if calls == 2:
                raise helper.LeaseInterrupted("deferred parent death")
            return set()

        with mock.patch.object(helper.signal, "pthread_sigmask", side_effect=masks), \
             mock.patch.object(helper, "set_power_limit") as setter, \
             mock.patch.object(helper, "verify_applied_limit", return_value=self.gpu):
            result = helper.write_verified_limit(
                self.gpu, 300, 250, keep_target_after_verification=True
            )
        self.assertEqual(result, self.gpu)
        setter.assert_called_once_with(self.gpu.uuid, 300)

    def test_restore_rechecks_sensors_and_processes_after_preflight(self):
        applied = common.GPUInfo(
            self.gpu.index, self.gpu.name, self.gpu.uuid,
            self.gpu.min_limit_w, self.gpu.max_limit_w, self.gpu.default_limit_w, 250.0,
        )
        record = {
            "boot_id": "boot-safe", "gpu_uuid": self.gpu.uuid, "gpu_index": 0,
            "original_limit_w": 300.0, "applied_limit_w": 250.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "lease.json"
            journal.write_text(json.dumps(record), encoding="utf-8")
            with mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
                 mock.patch.object(helper, "query_gpu", return_value=applied), \
                 mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
                 mock.patch.object(
                     helper, "final_power_change_check",
                     side_effect=common.SafetyError("process appeared after preflight"),
                 ), mock.patch.object(helper, "write_verified_limit") as writer, \
                 mock.patch.object(helper.time, "monotonic", side_effect=[0, 0, 601]), \
                 mock.patch.object(helper.time, "sleep"), \
                 self.assertRaisesRegex(common.SafetyError, "pending restoration"):
                helper.restore_recorded_lease(applied, record, journal)
            self.assertTrue(journal.exists())
            writer.assert_not_called()

    def test_stale_lease_does_not_overwrite_external_limit_change(self):
        external = common.GPUInfo(
            self.gpu.index, self.gpu.name, self.gpu.uuid,
            self.gpu.min_limit_w, self.gpu.max_limit_w, self.gpu.default_limit_w, 350.0,
        )
        record = {
            "boot_id": "boot-safe", "gpu_uuid": self.gpu.uuid, "gpu_index": 0,
            "original_limit_w": 300.0, "applied_limit_w": 250.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "lease.json"
            journal.write_text(json.dumps(record), encoding="utf-8")
            with mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
                 mock.patch.object(helper, "query_gpu", return_value=external), \
                 mock.patch.object(helper, "write_verified_limit") as writer:
                result = helper.restore_recorded_lease(external, record, journal)
            self.assertEqual(result["reason"], "limit changed externally")
            self.assertFalse(journal.exists())
            self.assertEqual(len(list(Path(directory).glob("lease.stale-*.json"))), 1)
            writer.assert_not_called()

    def test_recovery_accepts_original_limit_already_restored(self):
        record = {
            "boot_id": "boot-safe", "gpu_uuid": self.gpu.uuid, "gpu_index": 0,
            "original_limit_w": 300.0, "applied_limit_w": 250.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "lease.json"
            journal.write_text(json.dumps(record), encoding="utf-8")
            with mock.patch.object(helper, "read_boot_id", return_value="boot-safe"), \
                 mock.patch.object(helper, "query_gpu", return_value=self.gpu), \
                 mock.patch.object(helper, "write_verified_limit") as writer:
                result = helper.restore_recorded_lease(self.gpu, record, journal)
            self.assertTrue(result["restored"])
            self.assertFalse(journal.exists())
            writer.assert_not_called()

    def test_previous_boot_journal_is_removed_without_driver_write(self):
        record = {
            "boot_id": "old-boot", "gpu_uuid": self.gpu.uuid, "gpu_index": 0,
            "original_limit_w": 300.0, "applied_limit_w": 250.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "lease.json"
            journal.write_text(json.dumps(record), encoding="utf-8")
            with mock.patch.object(helper, "read_boot_id", return_value="new-boot"), \
                 mock.patch.object(helper, "query_gpu") as query, \
                 mock.patch.object(helper, "write_verified_limit") as writer:
                result = helper.restore_recorded_lease(self.gpu, record, journal)
            self.assertEqual(result["reason"], "previous boot")
            self.assertFalse(journal.exists())
            query.assert_not_called()
            writer.assert_not_called()

    def test_incomplete_recovery_record_is_retained_and_rejected(self):
        record = {"boot_id": "boot-safe", "gpu_uuid": self.gpu.uuid}
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "lease.json"
            journal.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(common.SafetyError, "incomplete"):
                helper.restore_recorded_lease(self.gpu, record, journal)
            self.assertTrue(journal.exists())

    def test_lease_duration_has_hard_bounds(self):
        with mock.patch.object(helper, "validate_policykit_request", return_value=1000), \
             mock.patch.object(helper, "arm_parent_death_signal") as arm:
            for seconds in (0, 29, 901, 1000000):
                with self.subTest(seconds=seconds), self.assertRaisesRegex(
                    common.SafetyError, "lease duration"
                ):
                    helper.run_leased_limit(0, self.gpu.uuid, 250, seconds)
        arm.assert_not_called()

    def test_lease_journal_is_private(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)):
            journal = Path(directory) / "lease.json"
            helper.write_lease_journal(journal, {"gpu_uuid": self.gpu.uuid})
            self.assertEqual(os.stat(journal).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(directory).st_mode & 0o777, 0o700)

    def test_recovery_does_not_block_on_an_active_lease(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(helper, "LEASE_DIRECTORY", Path(directory)), \
             mock.patch.object(helper, "validate_policykit_request"), \
             mock.patch.object(helper, "query_gpu", return_value=self.gpu), \
             mock.patch.object(helper.fcntl, "flock", side_effect=BlockingIOError), \
             self.assertRaisesRegex(common.SafetyError, "active lease is still restoring"):
            _lock, journal = helper.lease_paths(self.gpu.uuid)
            journal.write_text("{}", encoding="utf-8")
            helper.recover_existing_lease(self.gpu.index, self.gpu.uuid)


class GuardianPrimitiveTests(unittest.TestCase):
    def test_guardian_is_released_only_after_confirmed_cleanup(self):
        with mock.patch.object(helper.os, "write") as write, \
             mock.patch.object(helper.os, "close") as close, \
             mock.patch.object(helper.os, "waitpid") as waitpid:
            helper.finish_lease_guardian(12, 34, True)
            write.assert_called_once_with(34, b"D")
            close.assert_called_once_with(34)
            waitpid.assert_called_once_with(12, os.WNOHANG)

        with mock.patch.object(helper.os, "write") as write, \
             mock.patch.object(helper.os, "close"), \
             mock.patch.object(helper.os, "waitpid") as waitpid:
            helper.finish_lease_guardian(12, 34, False)
            write.assert_not_called()
            waitpid.assert_not_called()


if __name__ == "__main__":
    unittest.main()
