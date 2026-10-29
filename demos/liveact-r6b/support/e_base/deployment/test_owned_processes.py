"""CPU-only Linux process tests; --emit-remote streams tests without writing files.

Every test shell and unrelated sentinel has its own new session. Only verified
test identities are killed by the harness's emergency cleanup. No model or GPU
commands are invoked. The one-second fixture grace exercises the same function
that candidate.sbatch explicitly configures with 15 seconds.
"""
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import unittest

SOURCE = globals().get("SOURCE")
LAUNCHER = globals().get("LAUNCHER")


def stat(pid):
    try:
        path = Path("/proc") / str(pid)
        if path.stat().st_uid != os.geteuid():
            return None
        fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        return {"state": fields[0], "parent": int(fields[1]), "group": int(fields[2]),
                "session": int(fields[3]), "start": int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def kill_test_group(pid, expected):
    current = stat(pid)
    if (current and current["start"] == expected["start"] and
            current["session"] == pid and current["group"] == pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@unittest.skipUnless(sys.platform.startswith("linux"), "requires actual Linux /proc and setsid")
class OwnedProcessesTests(unittest.TestCase):
    def setUp(self):
        self.sentinel = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.sentinel_identity = stat(self.sentinel.pid)
        self.assertIsNotNone(self.sentinel_identity)

    def tearDown(self):
        # An unrelated session must survive every candidate cleanup path.
        survived = self.sentinel.poll() is None
        kill_test_group(self.sentinel.pid, self.sentinel_identity)
        self.sentinel.wait(timeout=3)
        self.assertTrue(survived, "cleanup signaled an unrelated process")

    def run_shell(self, body, requested_signal=None):
        script = SOURCE + '\nset -euo pipefail\nowned_processes_init 1\n' + body
        process = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, start_new_session=True)
        parent_identity = stat(process.pid)
        captured = ""
        began = time.monotonic()
        try:
            if requested_signal is not None:
                # The shell prints this only after its service is registered.
                captured = process.stdout.readline()
                self.assertTrue(captured.startswith("OWNED:"), captured)
                process.send_signal(requested_signal)
            stdout, stderr = process.communicate(timeout=8)
            captured += stdout
        except BaseException as error:
            partial = getattr(error, "output", "") or ""
            captured += partial.decode() if isinstance(partial, bytes) else partial
            # Records contain only PID/start ticks/session, never command/env.
            for match in re.finditer(r"OWNED:(\d+):(\d+)", captured):
                pid, ticks = map(int, match.groups())
                kill_test_group(pid, {"start": ticks})
            kill_test_group(process.pid, parent_identity)
            process.communicate(timeout=3)
            raise
        elapsed = time.monotonic() - began
        self.assertLess(elapsed, 5, (elapsed, captured, stderr))
        for match in re.finditer(r"(?:OWNED|WORKER):(\d+)", captured):
            current = stat(int(match.group(1)))
            self.assertTrue(current is None or current["state"] == "Z", (captured, current))
        self.assertNotIn("Slurm must reap", stderr)
        print("CASE {} status={} elapsed={:.3f}s".format(self._testMethodName, process.returncode, elapsed))
        return process.returncode, captured, stderr

    @staticmethod
    def registered(command):
        return ("owned_start " + command + '\n'
                'echo "OWNED:$OWNED_LAST_PID:${OWNED_START[$OWNED_LAST_PID]}"\n')

    def test_normal_exit(self):
        rc, _, _ = self.run_shell(self.registered("sleep 60") + "exit 0\n")
        self.assertEqual(rc, 0)

    def test_ignore_term_is_killed(self):
        rc, _, _ = self.run_shell(self.registered(
            "bash -c 'trap \"\" TERM; while :; do sleep 1; done'") + "sleep 0.1\nexit 7\n")
        self.assertEqual(rc, 7)

    def test_worker_survives_leader_term_then_is_killed(self):
        worker = "trap '' TERM; echo WORKER:$BASHPID; while :; do sleep 1; done"
        # Quote literally for bash so PID expansion happens in the child.
        import shlex
        leader = "trap 'exit 0' TERM; bash -c " + shlex.quote(worker) + " & wait"
        rc, _, _ = self.run_shell(self.registered("bash -c " + shlex.quote(leader)) +
                                 "sleep 0.2\nexit 0\n")
        self.assertEqual(rc, 0)

    def test_term_exits_143(self):
        rc, _, _ = self.run_shell(self.registered("sleep 60") +
                                 'wait "$OWNED_LAST_PID"\necho UNREACHABLE\n', signal.SIGTERM)
        self.assertEqual(rc, 143)

    def test_int_exits_130(self):
        rc, _, _ = self.run_shell(self.registered("sleep 60") +
                                 'wait "$OWNED_LAST_PID"\necho UNREACHABLE\n', signal.SIGINT)
        self.assertEqual(rc, 130)

    def test_stale_identity_refused(self):
        rc, stdout, _ = self.run_shell(self.registered("sleep 60") + '''
saved=${OWNED_START[$OWNED_LAST_PID]}
OWNED_START[$OWNED_LAST_PID]=1
owned_cleanup
kill -0 "$OWNED_LAST_PID"
echo STALE_IDENTITY_REFUSED
OWNED_START[$OWNED_LAST_PID]=$saved
exit 0
''')
        self.assertEqual(rc, 0)
        self.assertIn("STALE_IDENTITY_REFUSED", stdout)

    def test_bash_syntax_and_production_grace(self):
        for source in (SOURCE, LAUNCHER):
            subprocess.run(["bash", "-n"], input=source, text=True, check=True, timeout=5)
        self.assertIn("owned_processes_init 15", LAUNCHER)
        self.assertIn("#SBATCH --time=01:00:00", LAUNCHER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-remote", action="store_true")
    args = parser.parse_args()
    if SOURCE is None:
        root = Path(__file__).resolve().parent
        SOURCE = (root / "owned_processes.sh").read_text(encoding="utf-8")
        LAUNCHER = (root / "candidate.sbatch").read_text(encoding="utf-8")
    if args.emit_remote:
        print("SOURCE = " + repr(SOURCE))
        print("LAUNCHER = " + repr(LAUNCHER))
        print(Path(__file__).read_text(encoding="utf-8"))
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
