"""Observe one owned job; settle, export and analyze after its GPUs are released."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


@contextmanager
def single_owner(path):
    """The Windows lock is released by the OS even if the local watcher exits."""
    import msvcrt

    handle = path.open("a+b")
    locked = False
    try:
        if path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("An existing local watcher owns this job") from exc
        locked = True
        yield
    finally:
        if locked:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def write_state(stage, binding, **details):
    state = dict(binding=binding, pid=os.getpid(), stage=stage,
                 checked_epoch=time.time(), **details)
    temporary = HERE / ("monitor-current." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    temporary.replace(HERE / "monitor-current.json")


def wait_for_release(scope, binding, note, sleep=time.sleep):
    """Queue time has no local deadline. The finite Slurm limit controls GPU use."""
    previous = None
    transport_failures = 0
    while True:
        try:
            data = scope["status"](binding)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            transport_failures += 1
            note("status_retry", failures=transport_failures, error=type(exc).__name__)
            if transport_failures >= 6:
                raise
            sleep(45)
            continue
        transport_failures = 0
        scheduler = data["scheduler"] or {}
        accounting = data["accounting"]
        state = scheduler.get("JobState") or (accounting[1] if accounting else None)
        key = (state, scheduler.get("Reason"), data["active_arm"],
               bool(data["evidence"].get("service-ready.json")))
        event = dict(job=binding["job"], state=key[0], reason=key[1],
                     active_arm=key[2], ready=key[3], epoch=time.time())
        note("observing", observation=event, state_changed=previous != key)
        previous = key
        if (accounting and accounting[1].split()[0].rstrip("+")
                in scope["guard"].TERMINAL_STATES and not data["queue"]):
            return data
        sleep(100 if state == "PENDING" else 32)


def finish(scope, binding, note, run=subprocess.run):
    note("settling")
    settled = scope["settle"](binding)
    assert settled["job"] == binding["job"]
    assert settled["gpu_released"] and not settled["status"]["queue"]
    print(json.dumps({"job": binding["job"], "gpu_released": True,
                      "settlement": settled["settlement"]}), flush=True)
    note("exporting", settlement=settled["settlement"])
    run([sys.executable, "-X", "utf8", "-I", "-B", str(HERE / "export.py")],
        check=True)
    note("export_ready_for_review")



def main():
    with single_owner(HERE / "monitor.lock"):
        spec = importlib.util.spec_from_file_location("owned_operation", HERE / "operator.py")
        op = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(op)
        binding = op.scope["binding"]()
        stage = "starting"

        def note(current, **details):
            nonlocal stage
            stage = current
            changed = details.pop("state_changed", False)
            write_state(current, binding, **details)
            if changed:
                event = details["observation"]
                with (HERE / "monitor.jsonl").open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(event) + "\n")
                print(json.dumps(event), flush=True)

        try:
            note(stage)
            wait_for_release(op.scope, binding, note)
            finish(op.scope, binding, note)
        except BaseException as exc:
            write_state("stopped", binding, failed_stage=stage, error=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
