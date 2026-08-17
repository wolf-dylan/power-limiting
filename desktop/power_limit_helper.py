#!/usr/bin/python3
"""Root-owned PolicyKit helper for one guarded RTX power-limit change."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import syslog

from power_limit_common import (
    SafetyError,
    preflight_power_change,
    query_gpu,
    validate_desktop_limit,
)
from gpu_power_test import set_power_limit, verify_applied_limit


PR_SET_PDEATHSIG = 1


def arm_parent_death_signal() -> None:
    """Stop the helper if the requesting desktop process disappears."""
    parent = os.getppid()
    if parent <= 1:
        raise SafetyError("desktop application is not present")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise SafetyError(f"could not arm helper parent-death protection: errno {error}")
    if os.getppid() != parent:
        raise SafetyError("desktop application disappeared during helper startup")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--gpu-index", type=int, required=True)
    result.add_argument("--expected-uuid", required=True)
    result.add_argument("--watts", type=float, required=True)
    return result


def apply_limit(gpu_index: int, expected_uuid: str, watts: float) -> dict[str, object]:
    if os.geteuid() != 0 or "PKEXEC_UID" not in os.environ:
        raise SafetyError("this helper must be invoked by PolicyKit")
    arm_parent_death_signal()
    if gpu_index < 0 or gpu_index > 31 or not expected_uuid.startswith("GPU-"):
        raise SafetyError("invalid GPU identity request")

    info = query_gpu(gpu_index)
    if info.uuid != expected_uuid:
        raise SafetyError("GPU identity does not match the desktop application")
    target = validate_desktop_limit(info, watts)
    readings = preflight_power_change(info)

    # Close the last identity/state gap immediately before the privileged write.
    current = query_gpu(gpu_index)
    if current.uuid != info.uuid or abs(current.current_limit_w - info.current_limit_w) > 1.0:
        raise SafetyError("GPU identity or power limit changed during preflight")
    if abs(target - current.current_limit_w) <= 1.0:
        return {
            "changed": False,
            "gpu_uuid": info.uuid,
            "previous_limit_w": current.current_limit_w,
            "applied_limit_w": current.current_limit_w,
            "preflight_samples": len(readings),
        }

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    power_limit_may_have_changed = False
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # Mark before the call: the driver may apply the write even if reporting fails.
        power_limit_may_have_changed = True
        set_power_limit(info.uuid, target)
        applied = verify_applied_limit(info.index, target, info.uuid)
    except BaseException:
        if power_limit_may_have_changed:
            try:
                set_power_limit(info.uuid, current.current_limit_w)
                verify_applied_limit(info.index, current.current_limit_w, info.uuid)
            except Exception as rollback_error:
                syslog.syslog(syslog.LOG_CRIT, f"RTX power-limit rollback failed: {rollback_error}")
                raise SafetyError(
                    f"CRITICAL: could not verify restoration of the prior power limit: "
                    f"{rollback_error}"
                ) from rollback_error
        raise
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)

    syslog.syslog(
        syslog.LOG_NOTICE,
        f"RTX power limit changed for {info.uuid}: {current.current_limit_w:g} W to "
        f"{applied.current_limit_w:g} W by uid {os.environ['PKEXEC_UID']}",
    )
    return {
        "changed": True,
        "gpu_uuid": info.uuid,
        "previous_limit_w": current.current_limit_w,
        "applied_limit_w": applied.current_limit_w,
        "preflight_samples": len(readings),
    }


def main() -> int:
    args = parser().parse_args()
    try:
        print(json.dumps(apply_limit(args.gpu_index, args.expected_uuid, args.watts), sort_keys=True))
        return 0
    except BaseException as exc:
        message = str(exc) or type(exc).__name__
        syslog.syslog(syslog.LOG_ERR, f"RTX power-limit request rejected: {message}")
        print(message, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
