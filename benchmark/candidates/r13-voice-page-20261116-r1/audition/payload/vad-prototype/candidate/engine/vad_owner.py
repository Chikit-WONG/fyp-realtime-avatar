"""One mutable VAD owner, one admitted frame, ordered nonblocking resets.

No executor queue is used. Reset requests are counted without storing PCM or
closures; the single admitted frame carries the count that preceded it. The
owner applies exactly that many resets before the frame and later resets after
it. Cancelling an await never cancels native inference or frees its slot early.
"""
from __future__ import annotations

import asyncio
import threading
import time


class OwnedVad:
    def __init__(self, source, *, name="vad-owner"):
        self.source = source
        self.loop = asyncio.get_running_loop()
        self.caller_thread = threading.get_ident()
        self._cv = threading.Condition()
        self._request = None
        self._busy = False
        self._waiter_active = False
        self._native_done = False
        self._closing = False
        self._failure = None
        self._resets_requested = 0
        self._resets_applied = 0
        self._submitted = 0
        self._completed = 0
        self._max_infer_ms = 0.0
        self._max_inflight = 0
        self._exited = self.loop.create_future()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        self.owner_thread = self._thread.ident

    def _check_caller(self):
        if threading.get_ident() != self.caller_thread:
            raise RuntimeError("VAD control called from a foreign thread")
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("VAD control called from a foreign event loop")

    @staticmethod
    def _consume_exception(future):
        if not future.cancelled():
            future.exception()

    @staticmethod
    def _deliver(future, result=None, error=None):
        if future.done():
            return
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)

    async def infer(self, frame):
        self._check_caller()
        with self._cv:
            if self._closing:
                raise RuntimeError("VAD owner is closing")
            if self._failure is not None:
                raise RuntimeError("VAD owner failed") from self._failure
            if self._busy:
                raise RuntimeError("concurrent VAD input is not admitted")
            future = self.loop.create_future()
            future.add_done_callback(self._consume_exception)
            # Freeze the same numeric input before any await or foreign-thread use.
            owned_frame = frame.copy()
            self._submitted += 1
            self._busy = True
            self._waiter_active = True
            self._native_done = False
            self._max_inflight = max(self._max_inflight, 1)
            self._request = (owned_frame, future, self._resets_requested)
            self._cv.notify()
        # Keep the admitted slot until native completion even if its caller is
        # cancelled. A subsequent FIFO frame cannot overtake the native call.
        cancelled = False
        try:
            while True:
                try:
                    result = await asyncio.shield(future)
                    break
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            return result
        finally:
            with self._cv:
                self._waiter_active = False
                if self._native_done:
                    self._busy = False

    def reset(self):
        self._check_caller()
        with self._cv:
            if self._closing:
                raise RuntimeError("VAD owner is closing")
            if self._failure is not None:
                raise RuntimeError("VAD owner failed") from self._failure
            self._resets_requested += 1
            self._cv.notify()

    def _run(self):
        try:
            while True:
                with self._cv:
                    while True:
                        request = self._request
                        target = request[2] if request is not None else self._resets_requested
                        if self._failure is not None:
                            if request is not None:
                                self._request = None
                                self._native_done = True
                                if not self._waiter_active:
                                    self._busy = False
                                self.loop.call_soon_threadsafe(self._deliver, request[1], None, self._failure)
                            return
                        if self._resets_applied < target:
                            action = "reset"
                            break
                        if request is not None:
                            self._request = None
                            action = "infer"
                            break
                        if self._closing:
                            return
                        self._cv.wait()
                if action == "reset":
                    try:
                        self.source.reset()
                    except BaseException as exc:
                        with self._cv:
                            self._failure = exc
                    else:
                        with self._cv:
                            self._resets_applied += 1
                    continue
                frame, future, _ = request
                start = time.monotonic()
                try:
                    result = float(self.source(frame))
                    error = None
                except BaseException as exc:
                    result, error = None, exc
                elapsed = (time.monotonic() - start) * 1000
                with self._cv:
                    self._max_infer_ms = max(self._max_infer_ms, elapsed)
                    self._completed += 1
                    self._native_done = True
                    if not self._waiter_active:
                        self._busy = False
                    if error is not None:
                        self._failure = error
                self.loop.call_soon_threadsafe(self._deliver, future, result, error)
        finally:
            self.loop.call_soon_threadsafe(self._deliver, self._exited)

    async def aclose(self):
        self._check_caller()
        with self._cv:
            self._closing = True
            self._cv.notify()
        # Defer cancellation until the actual native call and owner thread end.
        cancelled = False
        while True:
            try:
                await asyncio.shield(self._exited)
                break
            except asyncio.CancelledError:
                cancelled = True
        joined = asyncio.create_task(asyncio.to_thread(self._thread.join))
        while True:
            try:
                await asyncio.shield(joined)
                break
            except asyncio.CancelledError:
                cancelled = True
        assert not self._thread.is_alive()
        if cancelled:
            raise asyncio.CancelledError

    def snapshot(self):
        self._check_caller()
        with self._cv:
            return dict(caller_thread=self.caller_thread, owner_thread=self.owner_thread,
                        submitted=self._submitted, completed=self._completed,
                        resets_requested=self._resets_requested, resets_applied=self._resets_applied,
                        max_inflight=self._max_inflight, busy=self._busy,
                        max_infer_ms=self._max_infer_ms, closing=self._closing,
                        thread_alive=self._thread.is_alive(),
                        failed=None if self._failure is None else type(self._failure).__name__)
