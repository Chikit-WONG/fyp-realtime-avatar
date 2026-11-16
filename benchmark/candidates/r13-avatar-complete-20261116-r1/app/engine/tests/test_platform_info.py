"""GPU telemetry must never fork the gateway process.

``asyncio.create_subprocess_exec`` inside the gateway goes through uvloop to
libuv's ``uv_spawn``, whose child runs glibc's fork handlers. On 2026-10-10 that
child deadlocked in CPython's ``PyOS_AfterFork_Child`` on a lock another thread
held, never reached ``exec``, and left the event loop blocked forever in libuv's
read of the exec-status pipe (gdb backtrace, gpu1) — the service had to be
restarted by hand. ``/internal/info`` therefore reads NVML in-process and only
falls back to ``nvidia-smi`` through a path that uses ``posix_spawn``.
"""
import asyncio
import subprocess
import threading

import pytest

from engine import platform_info as platform_info_module
from engine.platform_info import gpu_info, parse_smi


ROW = {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "memory_total_mb": 40960,
       "memory_used_mb": 1024, "utilization_percent": 7}


def _no_loop_subprocess(*_args, **_kwargs):
    raise AssertionError("gpu_info must not spawn through the event loop")


@pytest.mark.offline
def test_gpu_info_reads_nvml_without_the_event_loop(monkeypatch):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _no_loop_subprocess)
    monkeypatch.setattr(platform_info_module, "_nvml_gpus", lambda: [ROW])
    assert asyncio.run(gpu_info()) == [ROW]


@pytest.mark.offline
def test_gpu_info_falls_back_to_nvidia_smi_off_the_loop(monkeypatch):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _no_loop_subprocess)
    monkeypatch.setattr(platform_info_module, "_nvml_gpus", lambda: [])
    seen = []

    def fake_smi():
        seen.append(threading.current_thread())
        return [ROW]

    monkeypatch.setattr(platform_info_module, "_smi_gpus", fake_smi)
    assert asyncio.run(gpu_info()) == [ROW]
    assert seen and seen[0] is not threading.main_thread()


@pytest.mark.offline
def test_smi_fallback_uses_posix_spawn_and_never_forks(monkeypatch):
    if not subprocess._USE_POSIX_SPAWN:
        pytest.skip("this interpreter has no posix_spawn branch in subprocess")
    import _posixsubprocess

    spawned = []
    real_posix_spawn = subprocess.Popen._posix_spawn

    def spy_posix_spawn(self, *args, **kwargs):
        spawned.append(True)
        return real_posix_spawn(self, *args, **kwargs)

    def refuse_fork(*_args, **_kwargs):
        raise AssertionError("the fallback must not fork() the gateway process")

    monkeypatch.setattr(subprocess.Popen, "_posix_spawn", spy_posix_spawn)
    monkeypatch.setattr(_posixsubprocess, "fork_exec", refuse_fork)
    # /bin/echo stands in for nvidia-smi; the argv shape is what matters here.
    monkeypatch.setattr(platform_info_module, "_smi_argv",
                        lambda: ["/bin/echo", "0, NVIDIA A100-SXM4-40GB, 40960, 1024, 7"])
    assert platform_info_module._smi_gpus() == [ROW]
    assert spawned == [True]


@pytest.mark.offline
def test_smi_argv_pins_an_absolute_program():
    argv = platform_info_module._smi_argv()
    assert argv[0].startswith("/")
    assert argv[1] == platform_info_module.SMI_QUERY


@pytest.mark.offline
def test_parse_smi_ignores_malformed_rows():
    assert parse_smi(b"") == []
    assert parse_smi(b"not, a, gpu\n0, NVIDIA A100-SXM4-40GB, 40960, 1024, 7\n") == [ROW]


def test_nvml_rows_have_the_reported_shape():
    rows = platform_info_module._nvml_gpus()
    if not rows:
        pytest.skip("NVML is not available on this machine")
    for row in rows:
        assert set(row) == set(ROW)
        assert isinstance(row["index"], int) and isinstance(row["name"], str) and row["name"]
        assert isinstance(row["memory_total_mb"], int) and row["memory_total_mb"] > 0
        assert isinstance(row["memory_used_mb"], int) and row["memory_used_mb"] >= 0
        assert isinstance(row["utilization_percent"], int)
