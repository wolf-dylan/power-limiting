from pathlib import Path
import sys
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "desktop"))
import power_limit_common as common
import power_limit_helper as helper


class DesktopSafetyTests(unittest.TestCase):
    def setUp(self):
        self.gpu = common.GPUInfo(
            0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "GPU-safe",
            150.0, 600.0, 600.0, 300.0,
        )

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

    def test_desktop_ceiling_is_strict_factory_fraction(self):
        self.assertEqual(common.safe_ceiling(self.gpu), 540.0)
        self.assertEqual(common.validate_desktop_limit(self.gpu, 540), 540.0)
        with self.assertRaisesRegex(common.SafetyError, "strict 90%"):
            common.validate_desktop_limit(self.gpu, 541)

    def test_desktop_can_raise_only_within_fixed_safe_range(self):
        self.assertEqual(common.validate_desktop_limit(self.gpu, 400), 400.0)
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
            helper.apply_limit(0, self.gpu.uuid, 300)

    def test_helper_rolls_back_an_uncertain_write(self):
        with mock.patch.object(helper.os, "geteuid", return_value=0), \
             mock.patch.dict(helper.os.environ, {"PKEXEC_UID": "1000"}, clear=True), \
             mock.patch.object(helper, "arm_parent_death_signal"), \
             mock.patch.object(helper, "query_gpu", return_value=self.gpu), \
             mock.patch.object(helper, "preflight_power_change", return_value=[{}, {}, {}]), \
             mock.patch.object(helper, "set_power_limit",
                               side_effect=[common.SafetyError("uncertain write"), None]) as setter, \
             mock.patch.object(helper, "verify_applied_limit", return_value=self.gpu), \
             self.assertRaisesRegex(common.SafetyError, "uncertain write"):
            helper.apply_limit(0, self.gpu.uuid, 400)
        self.assertEqual(setter.call_args_list, [
            mock.call(self.gpu.uuid, 400.0),
            mock.call(self.gpu.uuid, self.gpu.current_limit_w),
        ])


if __name__ == "__main__":
    unittest.main()
