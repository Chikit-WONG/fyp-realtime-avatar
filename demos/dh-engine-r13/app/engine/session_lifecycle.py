"""Finish gateway-owned cleanup even after upstream marks I/O as closed."""
import asyncio
import logging
import inspect
import os

log = logging.getLogger(__name__)


async def finish_cleanup(coroutine):
    """Wait for resource release even if the owner is cancelled repeatedly."""
    task = asyncio.create_task(coroutine)
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return result


async def cleanup_step(label, callback):
    try:
        result = callback()
        if inspect.isawaitable(result):
            await result
    except Exception:
        log.exception("gateway cleanup failed: %s", label)


def wrap_session(base):
    class ReliableSession(base):
        def _gateway_start_avatar(self, live):
            task = getattr(self, "_gateway_avatar_start_task", None)
            if task is None or getattr(self, "_gateway_avatar_start_live", None) is not live:
                async def attach():
                    if self._closed:
                        raise RuntimeError("session closed before avatar attachment")
                    await live.attach_session(
                        sid=self.sid, send_json=self.send_json, send_bytes=self.send_bytes,
                        on_playback_start=self._on_live_playback_start,
                        on_timing=self._on_live_timing,
                    )
                    if self._closed:
                        raise RuntimeError("session closed during avatar attachment")
                    await live.ensure_started()
                self._gateway_avatar_start_live = live
                task = self._gateway_avatar_start_task = asyncio.create_task(attach())
            return task

        async def _start_live_avatar(self, live):
            if not getattr(self, "_gateway_hello_starting", False):
                return await super()._start_live_avatar(live)
            # Upstream hello schedules this coroutine without retaining it.
            # The foreground hello awaits the same task and propagates errors.
            try:
                await asyncio.shield(self._gateway_start_avatar(live))
            except Exception:
                log.exception("gateway avatar attachment failed sid=%s", self.sid)

        async def hello(self):
            self._gateway_hello_starting = True
            try:
                await super().hello()
                live = self._live_avatar()
                if live is not None:
                    task = self._gateway_start_avatar(live)
                    timeout = max(.1, float(os.getenv("DH_AVATAR_ATTACH_TIMEOUT_SECONDS", "10")))
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout)
                    except BaseException:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        raise
            finally:
                self._gateway_hello_starting = False

        async def close(self):
            task = getattr(self, "_gateway_close_task", None)
            if task is None:
                task = self._gateway_close_task = asyncio.create_task(self._gateway_cleanup())
            await asyncio.shield(task)

        async def _gateway_cleanup(self):
            try:
                start = getattr(self, "_gateway_avatar_start_task", None)
                if start is not None:
                    if not start.done():
                        start.cancel()
                    await asyncio.gather(start, return_exceptions=True)
                await super().close()
            finally:
                # send_json/send_bytes can set _closed before close() runs.
                # The pinned upstream then returns without detaching its run.
                self._closed = True
                live = getattr(self, "_avatar_live", None)
                reply = getattr(self, "_reply_task", None)
                try:
                    if live is not None or (reply is not None and not reply.done()):
                        await self._cancel_reply("gateway close")
                finally:
                    live, self._avatar_live = getattr(self, "_avatar_live", None), None
                    if live is not None:
                        try:
                            await asyncio.wait_for(live.detach_session(self.sid), timeout=8)
                        except Exception:
                            log.exception("gateway avatar detach failed sid=%s", self.sid)
                    eot = getattr(self, "_eot_task", None)
                    if eot is not None:
                        eot.cancel()
                        await asyncio.gather(eot, return_exceptions=True)

    return ReliableSession
