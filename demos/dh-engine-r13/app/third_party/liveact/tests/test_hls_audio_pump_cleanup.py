"""Exercise the HLS PCM pump without importing GPU model dependencies."""

import ast
import errno
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def pump_function(namespace):
    tree = ast.parse((ROOT / "demo.py").read_text())
    node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "pump_stream_audio_to_hls"
    )
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(ROOT / "demo.py"), "exec"), namespace)
    return namespace["pump_stream_audio_to_hls"]


class PumpCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.pcm = Path(self.temp.name) / "stream_audio.pcm"
        self.done = Path(self.temp.name) / "stream_audio.done"
        self.pcm.write_bytes(b"")
        self.read_fd, self.write_fd = os.pipe()
        self.stop = threading.Event()
        self.errors = []
        self.sources = []
        self.eof = threading.Event()
        self.backpressure = threading.Event()
        self.thread = None
        self.on_eof = None

    def tearDown(self):
        self.stop.set()
        self.done.touch(exist_ok=True)
        if self.thread is not None:
            self.thread.join(2)
            self.assertFalse(self.thread.is_alive(), "pump survived test cleanup")
        for fd in (self.read_fd, self.write_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.temp.cleanup()

    def namespace(self):
        owner = self

        class ObservedFile:
            def __init__(self, *args, **kwargs):
                self.file = open(*args, **kwargs)
                owner.sources.append(self.file)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.file.close()

            def read(self, amount):
                value = self.file.read(amount)
                if not value:
                    if owner.on_eof is not None:
                        callback, owner.on_eof = owner.on_eof, None
                        callback()
                    owner.eof.set()
                return value

        class ObservedOS:
            path = os.path
            set_blocking = staticmethod(os.set_blocking)
            close = staticmethod(os.close)

            @staticmethod
            def write(fd, value):
                try:
                    return os.write(fd, value)
                except BlockingIOError:
                    owner.backpressure.set()
                    raise

        return {
            "os": ObservedOS,
            "time": time,
            "open": ObservedFile,
            "stream_pcm_path": str(self.pcm),
            "stream_done_path": str(self.done),
            "hls_audio_write_fd": self.write_fd,
            "hls_audio_stop": self.stop,
            "hls_audio_errors": self.errors,
        }

    def start(self, namespace=None):
        namespace = namespace or self.namespace()
        target = pump_function(namespace)
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        return namespace

    def assert_released(self):
        self.thread.join(1)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.sources)
        self.assertTrue(all(handle.closed for handle in self.sources))
        with self.assertRaises(OSError) as ctx:
            os.fstat(self.write_fd)
        self.assertEqual(ctx.exception.errno, errno.EBADF)
        self.write_fd = None

    def test_cancel_at_empty_eof_exits_and_closes_input(self):
        self.start()
        self.assertTrue(self.eof.wait(1))
        self.stop.set()
        self.assert_released()
        self.assertEqual(self.errors, [])
        self.assertFalse(self.done.exists())

    def test_waits_for_appended_pcm_and_delivers_tail_before_done(self):
        self.start()
        self.assertTrue(self.eof.wait(1))
        payload = b"\x00\x01\x02\x03" * 300
        with self.pcm.open("ab", buffering=0) as writer:
            writer.write(payload[:400])
        self.assertEqual(os.read(self.read_fd, 400), payload[:400])
        with self.pcm.open("ab", buffering=0) as writer:
            writer.write(payload[400:])
        self.done.touch()
        self.assert_released()
        self.assertEqual(os.read(self.read_fd, 4096), payload[400:])
        self.assertEqual(os.read(self.read_fd, 1), b"")

    def test_cancel_while_pipe_full_exits_without_reader(self):
        self.pcm.write_bytes(b"\x01\x02" * (1024 * 1024))
        self.start()
        self.assertTrue(self.backpressure.wait(1))
        self.stop.set()
        self.assert_released()
        self.assertEqual(self.errors, [])

    def test_final_append_between_eof_and_done_check_is_not_lost(self):
        tail = b"\x03\x04" * 400

        def append_final_tail():
            self.pcm.write_bytes(tail)
            self.done.touch()

        self.on_eof = append_final_tail
        self.start()
        self.assert_released()
        self.assertEqual(os.read(self.read_fd, 4096), tail)

    def test_unexpected_broken_pipe_is_reported(self):
        self.pcm.write_bytes(b"\x01\x02")
        os.close(self.read_fd)
        self.read_fd = None
        self.start()
        self.assert_released()
        self.assertEqual(len(self.errors), 1)
        self.assertIsInstance(self.errors[0], BrokenPipeError)

    def test_run_finally_signals_and_joins_before_fd_cleanup(self):
        self.start()
        self.assertTrue(self.eof.wait(1))
        tree = ast.parse((ROOT / "demo.py").read_text())
        generate = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_generate_experiment_impl"
        )
        cleanup = next(n.finalbody for n in generate.body if isinstance(n, ast.Try))
        namespace = {
            "hls_audio_stop": self.stop,
            "hls_audio_thread": self.thread,
            "shot_run_static": None,
        }
        module = ast.fix_missing_locations(ast.Module(body=cleanup[:2], type_ignores=[]))
        exec(compile(module, "demo.py run finally", "exec"), namespace)
        self.assert_released()


def test_single_frame_sr_warmup_is_present():
    tree = ast.parse((ROOT / "pipeline_vae_worker.py").read_text())
    tuples = [
        tuple(element.value for element in node.elts)
        for node in ast.walk(tree)
        if isinstance(node, ast.Tuple) and all(isinstance(element, ast.Constant) for element in node.elts)
    ]
    assert (1, 4, 8, 16) in tuples
    assert "signed=False" in (ROOT / "pipeline_vae_worker.py").read_text()


if __name__ == "__main__":
    unittest.main()
