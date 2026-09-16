#!/usr/bin/python3
"""Root-owned PolicyKit helper for one guarded RTX power-limit change."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import os
import select
import signal
import sys
import syslog
import tempfile
import time
from pathlib import Path

from power_limit_common import (
    SafetyError,
    final_power_change_check,
    preflight_power_change,
    query_gpu,
    validate_desktop_limit,
)
from gpu_power_test import set_power_limit, verify_applied_limit


PR_SET_PDEATHSIG = 1
LEASE_MIN_SECONDS = 30
LEASE_MAX_SECONDS = 900
RESTORE_RETRY_SECONDS = 600
GUARDIAN_LEASE_GRACE_SECONDS = 15
LEASE_DIRECTORY = Path("/run/rtx-power-limiter")
BLOCKED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


class LeaseInterrupted(SafetyError):
    """Raised when the lease owner exits or requests process termination."""


class CriticalPowerStateError(SafetyError):
    """Raised when a driver write and its rollback cannot both be verified."""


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
    class LeaseArgumentParser(argparse.ArgumentParser):
        def parse_args(self, args=None, namespace=None):
            parsed = super().parse_args(args, namespace)
            if parsed.recover:
                if parsed.watts is not None or parsed.lease_seconds is not None:
                    self.error("--recover cannot be combined with watts or lease duration")
            elif parsed.watts is None or parsed.lease_seconds is None:
                self.error("watts and bounded lease duration are required")
            return parsed

    result = LeaseArgumentParser(description=__doc__)
    result.add_argument("--gpu-index", type=int, required=True)
    result.add_argument("--expected-uuid", required=True)
    result.add_argument("--watts", type=float)
    result.add_argument("--lease-seconds", type=int)
    result.add_argument("--recover", action="store_true",
                        help="restore the root-owned recorded lease for this GPU")
    return result


def recover_existing_lease(gpu_index: int, expected_uuid: str) -> dict[str, object]:
    """Restore only the root-owned journal record; never accept a target from UI."""
    validate_policykit_request(gpu_index, expected_uuid)
    info = query_gpu(gpu_index)
    if info.uuid != expected_uuid or info.index != gpu_index:
        raise SafetyError("GPU identity does not match the recovery request")
    _lock_path, journal_path = lease_paths(info.uuid)
    if not journal_path.exists():
        raise SafetyError("no recorded temporary power-limit lease exists")
    try:
        record = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyError(f"lease recovery record cannot be read safely: {exc}") from exc
    with _lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SafetyError(
                "the active lease is still restoring; retry recovery after it finishes"
            ) from exc
        result = restore_with_signals_deferred(info, record, journal_path)
    if result.get("restored") is not True:
        raise SafetyError(f"recorded lease was not restored: {result.get('reason', 'unknown')}")
    result.update({"phase": "restored", "reason": "explicit recovery"})
    return result


def validate_policykit_request(gpu_index: int, expected_uuid: str) -> int:
    uid_text = os.environ.get("PKEXEC_UID", "")
    if os.geteuid() != 0 or not uid_text.isascii() or not uid_text.isdigit():
        raise SafetyError("this helper must be invoked by PolicyKit")
    invoking_uid = int(uid_text)
    if invoking_uid <= 0:
        raise SafetyError("PolicyKit caller must be an unprivileged user")
    if (gpu_index < 0 or gpu_index > 31 or not expected_uuid.startswith("GPU-")
            or len(expected_uuid) > 96
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
                   for character in expected_uuid)):
        raise SafetyError("invalid GPU identity request")
    return invoking_uid


def write_verified_limit(info, target: float, rollback: float,
                         keep_target_after_verification: bool = False) -> object:
    """Make one driver write with signals deferred and rollback on uncertainty."""
    old_mask = None
    unblocked = False
    changed = False
    verified = False
    result = None
    try:
        if hasattr(signal, "pthread_sigmask"):
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, BLOCKED_SIGNALS)
        changed = True
        set_power_limit(info.uuid, target)
        result = verify_applied_limit(info.index, target, info.uuid)
        verified = True
        if old_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            unblocked = True
        return result
    except BaseException:
        if verified and keep_target_after_verification:
            return result
        if changed:
            try:
                set_power_limit(info.uuid, rollback)
                verify_applied_limit(info.index, rollback, info.uuid)
            except Exception as rollback_error:
                syslog.syslog(syslog.LOG_CRIT, f"RTX power-limit rollback failed: {rollback_error}")
                raise CriticalPowerStateError(
                    "CRITICAL: could not verify restoration of the prior power limit: "
                    f"{rollback_error}"
                ) from rollback_error
        raise
    finally:
        if old_mask is not None and not unblocked:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


def lease_paths(uuid: str) -> tuple[Path, Path]:
    return LEASE_DIRECTORY / f"{uuid}.lock", LEASE_DIRECTORY / f"{uuid}.json"


def write_lease_journal(path: Path, record: dict[str, object]) -> None:
    LEASE_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(LEASE_DIRECTORY, 0o700)
    descriptor, temporary = tempfile.mkstemp(prefix="lease-", dir=LEASE_DIRECTORY)
    temporary_path = Path(temporary)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
        directory_fd = os.open(LEASE_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def remove_lease_journal(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def quarantine_lease_journal(path: Path) -> None:
    """Retain stale evidence without allowing it to drive a later restoration."""
    if not path.exists():
        return
    quarantine = path.with_name(f"{path.stem}.stale-{time.time_ns()}{path.suffix}")
    path.replace(quarantine)


def read_boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


def restore_recorded_lease(info, record: dict[str, object], journal_path: Path) -> dict[str, object]:
    required = ("boot_id", "gpu_uuid", "gpu_index", "original_limit_w", "applied_limit_w")
    if any(field not in record for field in required):
        raise SafetyError("lease recovery record is incomplete")
    if record["boot_id"] != read_boot_id():
        remove_lease_journal(journal_path)
        return {"restored": False, "reason": "previous boot"}
    if record["gpu_uuid"] != info.uuid or record["gpu_index"] != info.index:
        raise SafetyError("lease recovery GPU identity does not match")
    original = record["original_limit_w"]
    applied = record["applied_limit_w"]
    if (isinstance(original, bool) or isinstance(applied, bool)
            or not isinstance(original, (int, float)) or not isinstance(applied, (int, float))
            or not math.isfinite(float(original)) or not math.isfinite(float(applied))
            or not info.min_limit_w <= float(original) <= info.max_limit_w):
        raise SafetyError("lease recovery limits are invalid")
    current = query_gpu(info.index)
    if current.uuid != info.uuid:
        raise SafetyError("GPU identity changed during lease recovery")
    if abs(current.current_limit_w - float(applied)) > 1.0:
        if abs(current.current_limit_w - float(original)) <= 1.0:
            remove_lease_journal(journal_path)
            return {
                "restored": True,
                "applied_limit_w": current.current_limit_w,
                "reason": "original limit already active",
            }
        syslog.syslog(
            syslog.LOG_WARNING,
            f"RTX lease for {info.uuid} not restored because the limit changed externally",
        )
        quarantine_lease_journal(journal_path)
        return {"restored": False, "reason": "limit changed externally"}

    deadline = time.monotonic() + RESTORE_RETRY_SECONDS
    last_error = "GPU is not yet safe and idle"
    while time.monotonic() < deadline:
        try:
            observed = query_gpu(info.index)
            if observed.uuid != info.uuid:
                raise SafetyError("GPU identity changed during lease restoration")
            if abs(observed.current_limit_w - float(original)) <= 1.0:
                remove_lease_journal(journal_path)
                return {
                    "restored": True,
                    "applied_limit_w": observed.current_limit_w,
                    "reason": "original limit already active",
                }
            if abs(observed.current_limit_w - float(applied)) > 1.0:
                quarantine_lease_journal(journal_path)
                return {"restored": False, "reason": "limit changed externally"}
            current = observed
            preflight_power_change(current)
            latest = final_power_change_check(current)
            if latest.uuid != info.uuid or abs(latest.current_limit_w - float(applied)) > 1.0:
                if (latest.uuid == info.uuid
                        and abs(latest.current_limit_w - float(original)) <= 1.0):
                    remove_lease_journal(journal_path)
                    return {
                        "restored": True,
                        "applied_limit_w": latest.current_limit_w,
                        "reason": "original limit already active",
                    }
                quarantine_lease_journal(journal_path)
                return {"restored": False, "reason": "limit changed externally"}
            restored = write_verified_limit(
                latest,
                float(original),
                float(applied),
                keep_target_after_verification=True,
            )
            remove_lease_journal(journal_path)
            return {"restored": True, "applied_limit_w": restored.current_limit_w}
        except LeaseInterrupted:
            raise
        except CriticalPowerStateError:
            raise
        except Exception as exc:
            last_error = str(exc)
            time.sleep(2)
    raise SafetyError(
        f"CRITICAL: recorded {original:g} W limit remains pending restoration: {last_error}"
    )


def wait_for_lease_release(seconds: int) -> str:
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "lease timeout"
        readable, _, _ = select.select([sys.stdin], [], [], remaining)
        if not readable:
            return "lease timeout"
        line = sys.stdin.readline()
        if not line:
            return "desktop application exited"
        if line.strip() == "release":
            return "released by desktop application"


def restore_with_signals_deferred(info, record: dict[str, object],
                                  journal_path: Path) -> dict[str, object]:
    """Finish restoration even if the lease owner exits during cleanup."""
    old_mask = None
    previous_handlers = {}
    try:
        if hasattr(signal, "pthread_sigmask"):
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, BLOCKED_SIGNALS)
        for signum in BLOCKED_SIGNALS:
            previous_handlers[signum] = signal.signal(signum, signal.SIG_IGN)
        return restore_recorded_lease(info, record, journal_path)
    finally:
        if old_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def start_lease_guardian(info, record: dict[str, object], journal_path: Path,
                         lease_seconds: int, lease_lock_fd: int) -> tuple[int, int]:
    """Fork an independent root process that restores if the helper disappears."""
    control_read, control_write = os.pipe()
    guardian_pid = os.fork()
    if guardian_pid != 0:
        os.close(control_read)
        return guardian_pid, control_write

    # Child: never return into the PolicyKit helper control flow.
    try:
        os.close(control_write)
        # Do not retain the parent's flock through fork. The guardian opens a
        # separate descriptor below so it can only restore after the helper
        # releases exclusive ownership.
        os.close(lease_lock_fd)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, 0, 0, 0, 0)
        for signum in BLOCKED_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
        # Give the owning helper the first opportunity to handle a normal
        # lease expiry. EOF still wakes the guardian immediately if the helper
        # dies, while the grace avoids concurrent restoration attempts.
        timeout = lease_seconds + GUARDIAN_LEASE_GRACE_SECONDS
        readable, _, _ = select.select([control_read], [], [], timeout)
        command = os.read(control_read, 1) if readable else b""
        if command == b"D":
            os._exit(0)
        lock_path, _ = lease_paths(info.uuid)
        with lock_path.open("a+", encoding="utf-8") as guardian_lock:
            fcntl.flock(guardian_lock, fcntl.LOCK_EX)
            # The helper may have completed restoration and sent dismissal
            # while the guardian was waiting for the independent lock.
            readable, _, _ = select.select([control_read], [], [], 0)
            command = os.read(control_read, 1) if readable else b""
            if command == b"D":
                os._exit(0)
            current = query_gpu(info.index)
            result = restore_with_signals_deferred(current, record, journal_path)
        if result.get("restored") or result.get("reason") == "limit changed externally":
            os._exit(0)
        syslog.syslog(syslog.LOG_CRIT, f"RTX lease guardian could not restore: {result}")
        os._exit(2)
    except BaseException as exc:
        syslog.syslog(syslog.LOG_CRIT, f"RTX lease guardian failed: {exc}")
        os._exit(2)


def finish_lease_guardian(guardian_pid: int, control_write: int,
                          cleanup_confirmed: bool) -> None:
    """Release the guardian, or close the pipe so it takes over recovery."""
    try:
        if cleanup_confirmed:
            os.write(control_write, b"D")
    except OSError:
        pass
    finally:
        try:
            os.close(control_write)
        except OSError:
            pass
    if cleanup_confirmed:
        try:
            # Cleanup is already verified. Reap an exited guardian without
            # letting a delayed guardian hold the PolicyKit request open.
            os.waitpid(guardian_pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass


def run_leased_limit(gpu_index: int, expected_uuid: str, watts: float,
                     lease_seconds: int) -> dict[str, object]:
    invoking_uid = validate_policykit_request(gpu_index, expected_uuid)
    if lease_seconds < LEASE_MIN_SECONDS or lease_seconds > LEASE_MAX_SECONDS:
        raise SafetyError(
            f"lease duration must be {LEASE_MIN_SECONDS}..{LEASE_MAX_SECONDS} seconds"
        )
    arm_parent_death_signal()
    info = query_gpu(gpu_index)
    if info.uuid != expected_uuid or info.index != gpu_index:
        raise SafetyError("GPU identity does not match the desktop application")
    lock_path, journal_path = lease_paths(info.uuid)
    LEASE_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        os.chmod(lock_path, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SafetyError("another temporary power-limit lease is active for this GPU") from exc

        if journal_path.exists():
            try:
                stale = json.loads(journal_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SafetyError(f"lease recovery record cannot be read safely: {exc}") from exc
            recovery = restore_recorded_lease(info, stale, journal_path)
            if recovery.get("restored"):
                info = query_gpu(gpu_index)

        target = validate_desktop_limit(info, watts)
        readings = preflight_power_change(info)
        current = final_power_change_check(info)
        if abs(target - current.current_limit_w) <= 1.0:
            return {
                "phase": "applied",
                "changed": False,
                "gpu_uuid": info.uuid,
                "previous_limit_w": current.current_limit_w,
                "applied_limit_w": current.current_limit_w,
                "preflight_samples": len(readings),
                "leased": False,
                "restored": True,
            }

        record = {
            "version": 1,
            "boot_id": read_boot_id(),
            "gpu_uuid": info.uuid,
            "gpu_index": info.index,
            "original_limit_w": current.current_limit_w,
            "applied_limit_w": target,
            "invoking_uid": invoking_uid,
            "created_epoch": time.time(),
            "expires_epoch": time.time() + lease_seconds,
        }
        write_lease_journal(journal_path, record)
        try:
            guardian_pid, guardian_control = start_lease_guardian(
                info, record, journal_path, lease_seconds, lock.fileno()
            )
        except BaseException:
            remove_lease_journal(journal_path)
            raise
        applied = None
        failure = None
        reason = "lease setup failed"
        restored = None
        try:
            applied = write_verified_limit(info, target, current.current_limit_w)
            syslog.syslog(
                syslog.LOG_NOTICE,
                f"RTX temporary lease applied for {info.uuid}: "
                f"{current.current_limit_w:g} W to {applied.current_limit_w:g} W "
                f"by uid {invoking_uid}",
            )
            payload = {
                "phase": "applied",
                "changed": True,
                "gpu_uuid": info.uuid,
                "previous_limit_w": current.current_limit_w,
                "applied_limit_w": applied.current_limit_w,
                "preflight_samples": len(readings),
                "leased": True,
                "lease_seconds": lease_seconds,
            }
            print(json.dumps(payload, sort_keys=True), flush=True)
            reason = wait_for_lease_release(lease_seconds)
        except BaseException as exc:
            failure = exc
            reason = str(exc) or type(exc).__name__
        finally:
            if applied is None:
                if not isinstance(failure, CriticalPowerStateError):
                    remove_lease_journal(journal_path)
            else:
                try:
                    restored = restore_with_signals_deferred(
                        query_gpu(gpu_index), record, journal_path
                    )
                except BaseException as restore_exc:
                    if failure is None:
                        failure = restore_exc
                    else:
                        failure = SafetyError(
                            f"{failure}; CRITICAL restoration failure: {restore_exc}"
                        )
        cleanup_confirmed = (
            (applied is None and not isinstance(failure, CriticalPowerStateError))
            or (isinstance(restored, dict) and restored.get("restored") is True)
            or (isinstance(restored, dict)
                and restored.get("reason") == "limit changed externally")
        )
        finish_lease_guardian(guardian_pid, guardian_control, cleanup_confirmed)
        if failure is not None:
            raise failure
        assert restored is not None
        if restored.get("restored"):
            syslog.syslog(
                syslog.LOG_NOTICE,
                f"RTX temporary lease restored for {info.uuid}: "
                f"{restored.get('applied_limit_w')} W",
            )
        restored.update({"phase": "restored", "reason": reason})
        return restored


def main() -> int:
    args = parser().parse_args()
    previous_handlers = {}

    def interrupted(signum: int, _frame: object) -> None:
        raise LeaseInterrupted(f"received signal {signum}")

    try:
        for signum in BLOCKED_SIGNALS:
            previous_handlers[signum] = signal.signal(signum, interrupted)
        if args.recover:
            if args.watts is not None or args.lease_seconds is not None:
                raise SafetyError("--recover cannot be combined with watts or lease duration")
            payload = recover_existing_lease(args.gpu_index, args.expected_uuid)
        else:
            if args.watts is None or args.lease_seconds is None:
                raise SafetyError("watts and bounded lease duration are required")
            payload = run_leased_limit(
                args.gpu_index, args.expected_uuid, args.watts, args.lease_seconds
            )
        print(json.dumps(payload, sort_keys=True))
        return 0
    except BaseException as exc:
        message = str(exc) or type(exc).__name__
        syslog.syslog(syslog.LOG_ERR, f"RTX power-limit request rejected: {message}")
        print(message, file=sys.stderr)
        return 2
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
