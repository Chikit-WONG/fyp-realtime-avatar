"""A finishing reply must not restart subtitles during cancellation."""
from __future__ import annotations

import asyncio
import unittest

from . import test_translation_schedule as support


class TranslationCancelRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_reply_finishing_during_spec_cleanup_cancels_new_translation(self):
        helper = support.TranslationScheduleTests()
        session, llm, tts, ws = helper.make_session()
        llm.translation_release.clear()
        cancel_entered = asyncio.Event()
        release_cancel = asyncio.Event()
        original_cancel_spec = session._cancel_spec
        tasks = []

        async def delayed_cancel_spec():
            cancel_entered.set()
            await release_cancel.wait()

        try:
            session._reply_task = asyncio.create_task(session._run_reply("कैसी हो?", None))
            old_reply = session._reply_task
            tasks.append(old_reply)
            await asyncio.wait_for(tts.started.wait(), 1)
            session._cancel_spec = delayed_cancel_spec
            cancelling = asyncio.create_task(session._cancel_reply("new text"))
            tasks.append(cancelling)
            await asyncio.wait_for(cancel_entered.wait(), 1)

            # Complete the actual reply while cancellation is waiting for its
            # speculative work. The reply now queues a new subtitle request.
            tts.release.set()
            await asyncio.wait_for(old_reply, 1)
            await asyncio.wait_for(llm.translation_started.wait(), 1)
            self.assertTrue(old_reply.done())
            self.assertEqual(llm.active, 1)

            release_cancel.set()
            await asyncio.wait_for(cancelling, 1)
            await asyncio.wait_for(llm.translation_stopped.wait(), 1)
            self.assertEqual(llm.active, 0)
            self.assertFalse(session._translation_tasks)
            self.assertFalse(session._translation_pending)
            self.assertFalse(any(m["type"] == "translation" for m in ws.messages))
        finally:
            release_cancel.set()
            tts.release.set()
            session._cancel_spec = original_cancel_spec
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await session.close()
            await asyncio.sleep(0)


if __name__ == "__main__":
    unittest.main()
