import asyncio
import os
import unittest

from server.avatar.live import AvatarLive, LiveTurn


class _StubClient:
    chunk_schedule = "1,2,4"
    prompt = ""

    def __init__(self, consumed_extra=0.0):
        self.appended = []
        self.truncated = []
        self.consumed_extra = consumed_extra

    async def append_audio(self, run_id, pcm, sample_rate):
        self.appended.append(len(pcm) / 2 / sample_rate)
        return {}

    async def truncate_audio(self, run_id, keep_seconds, **_kwargs):
        self.truncated.append(keep_seconds)
        return {"total_audio_seconds": keep_seconds + self.consumed_extra}


def _pcm(sr, sec, value=1):
    return (value).to_bytes(2, "little", signed=True) * int(round(sec * sr))


class SpeechLookaheadTests(unittest.TestCase):
    def setUp(self):
        self._env = {
            k: os.environ.get(k)
            for k in (
                "LIVEACT_SPEECH_LOOKAHEAD_PAD",
                "LIVEACT_SPEECH_ADMIT_SEC",
                "LIVEACT_SPEECH_REAL_MIN_SEC",
                "LIVEACT_TURN_CHUNK_BURST",
                "LIVEACT_USER_SPEECH_BURST",
                "LIVEACT_TURN_CHUNK_BURST_PATTERN",
            )
        }

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    async def _live(self, *, consumed_extra=0.0, **env):
        os.environ.pop("LIVEACT_SPEECH_ADMIT_SEC", None)
        os.environ.pop("LIVEACT_SPEECH_REAL_MIN_SEC", None)
        os.environ.pop("LIVEACT_USER_SPEECH_BURST", None)
        os.environ.update(env)
        client = _StubClient(consumed_extra)

        async def noop(*_a, **_k):
            return None

        live = AvatarLive(
            client, sr=24000, fps=20, sid="lookahead",
            send_json=noop, send_bytes=noop, on_playback_start=noop,
        )
        live.run_id = "run-1"
        live._run_done.clear()
        live._frames_task = asyncio.create_task(asyncio.sleep(30))
        live.fed_samples = 5 * live.sr
        live.turn = LiveTurn(offset_sec=live.fed_sec, play_q=asyncio.Queue())
        live.turn.real_end_sec = live.turn.offset_sec
        return live, client

    def _close(self, live):
        live._listen_burst_on = False
        if live._listen_burst_task is not None:
            live._listen_burst_task.cancel()
        live._frames_task.cancel()
        tasks = [live._frames_task]
        if live._listen_burst_task is not None:
            tasks.append(live._listen_burst_task)
        return asyncio.gather(*tasks, return_exceptions=True)

    def test_short_real_audio_is_not_padded_inside_the_stage(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )
            try:
                await live.feed(_pcm(live.sr, 0.16))
                self.assertAlmostEqual(live.turn.fed_sec, 0.16, places=2)
                self.assertEqual(live.turn.lookahead_pad_sec, 0)
                self.assertEqual(len(client.appended), 1)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_half_visible_stage_is_not_filled_with_a_repeated_phoneme(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_SPEECH_REAL_MIN_SEC="0.80",
                LIVEACT_TURN_CHUNK_BURST="0",
            )
            try:
                await live.feed(_pcm(live.sr, 0.40))
                self.assertAlmostEqual(live.turn.fed_sec, 0.40, places=2)
                self.assertAlmostEqual(live.fed_sec - live.turn.offset_sec, 0.40, places=2)
                self.assertEqual(live.turn.lookahead_pad_sec, 0)
                self.assertAlmostEqual(live.turn.real_end_sec, live.turn.offset_sec + 0.40, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_full_real_stage_pads_only_right_context(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_SPEECH_REAL_MIN_SEC="0.80",
                LIVEACT_TURN_CHUNK_BURST="0",
            )
            try:
                await live.feed(_pcm(live.sr, 0.40))
                self.assertEqual(live.turn.lookahead_pad_sec, 0)
                await live.feed(_pcm(live.sr, 0.40, value=2))
                self.assertAlmostEqual(live.turn.fed_sec, 0.80, places=2)
                self.assertAlmostEqual(live.fed_sec - live.turn.offset_sec, 1.20, places=2)
                self.assertAlmostEqual(live.turn.lookahead_pad_sec, 0.40, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_full_stage_pads_only_right_context(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )
            try:
                await live.feed(_pcm(live.sr, 0.40))
                self.assertAlmostEqual(live.turn.fed_sec, 0.40, places=2)
                self.assertAlmostEqual(live.turn.lookahead_pad_sec, 0.40, places=2)
                self.assertAlmostEqual(client.appended[0], 0.40, places=2)
                self.assertAlmostEqual(client.appended[1], 0.40, places=2)
                self.assertAlmostEqual(live.turn.real_end_sec, live.turn.offset_sec + 0.40, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_next_chunk_replaces_pad_and_stays_contiguous(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )
            try:
                await live.feed(_pcm(live.sr, 0.40))
                client.appended.clear()
                await live.feed(_pcm(live.sr, 0.20, value=2))
                self.assertAlmostEqual(client.truncated[0], live.turn.offset_sec + 0.40, places=2)
                self.assertAlmostEqual(live.turn.fed_sec, 0.60, places=2)
                self.assertAlmostEqual(live.turn.real_end_sec, live.turn.offset_sec + 0.60, places=2)
                self.assertAlmostEqual(client.appended[0], 0.20, places=2)
                self.assertAlmostEqual(client.appended[1], 0.20, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_consumed_pad_is_left_in_place_and_later_audio_is_kept(self):
        async def scenario():
            live, client = await self._live(
                consumed_extra=0.20,
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )
            try:
                await live.feed(_pcm(live.sr, 0.40))
                await live.feed(_pcm(live.sr, 0.20, value=2))
                real_after_stuck = live.turn.real_end_sec
                await live.feed(_pcm(live.sr, 0.20, value=3))
                self.assertAlmostEqual(live.turn.real_end_sec, real_after_stuck + 0.20, places=2)
                self.assertGreater(live.fed_sec, live.turn.offset_sec + 0.80)
                self.assertEqual(len(client.truncated), 1)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_end_turn_drops_pad_instead_of_holding_the_phoneme(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )

            async def noop(*_a, **_k):
                return None

            live._feed_silence = noop
            live._keep_idle_audio = noop
            try:
                await live.feed(_pcm(live.sr, 0.40))
                await live.end_turn()
                self.assertEqual(live.turn.lookahead_pad_sec, 0)
                self.assertAlmostEqual(live.speech_end_sec, live.turn.offset_sec + 0.40, places=2)
                self.assertAlmostEqual(client.truncated[-1], live.turn.offset_sec + 0.40, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_prearm_queues_burst_before_audio_and_noops_when_off(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
            )
            try:
                calls = []

                async def burst(run_id, turn_seq, pattern):
                    calls.append((run_id, turn_seq, tuple(pattern)))
                    return {}

                client.request_chunk_burst = burst
                live.run_id = "run-1"
                await live.prearm_speech_chunk(live.turn_seq + 1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1], live.turn_seq + 1)
                self.assertEqual(calls[0][2], (2, 4))
                await live.prearm_speech_chunk(live.turn_seq + 1, pattern=(2, 2))
                self.assertEqual(calls[1][2], (2, 2))
                os.environ["LIVEACT_TURN_CHUNK_BURST"] = "0"
                await live.prearm_speech_chunk(live.turn_seq + 1)
                self.assertEqual(len(calls), 2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_user_speech_keeps_2_latent_queued_until_stopped(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_TURN_CHUNK_BURST="1", LIVEACT_USER_SPEECH_BURST="1",
            )
            try:
                calls = []

                async def burst(_run_id, _turn_seq, pattern):
                    calls.append(tuple(pattern))
                    return {}

                client.request_chunk_burst = burst
                live.LISTEN_BURST_PERIOD_SEC = 0.05
                live.turn.ended = True
                await live.set_user_speech_burst(True)
                await asyncio.sleep(0.14)
                self.assertGreaterEqual(len(calls), 2)
                self.assertTrue(all(item == (2, 2) for item in calls))
                await live.set_user_speech_burst(False)
                n = len(calls)
                await asyncio.sleep(0.12)
                self.assertEqual(len(calls), n)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_listen_burst_noops_when_off(self):
        async def scenario():
            live, client = await self._live(LIVEACT_TURN_CHUNK_BURST="0")
            try:
                calls = []

                async def burst(_run_id, _turn_seq, pattern):
                    calls.append(tuple(pattern))
                    return {}

                client.request_chunk_burst = burst
                live.turn.ended = True
                await live.set_user_speech_burst(True)
                self.assertEqual(calls, [])
                self.assertFalse(live._listen_burst_on)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_user_speech_burst_defaults_off_without_disabling_opening_burst(self):
        async def scenario():
            live, client = await self._live(LIVEACT_TURN_CHUNK_BURST="1")
            try:
                calls = []

                async def burst(_run_id, _turn_seq, pattern):
                    calls.append(tuple(pattern))
                    return {}

                client.request_chunk_burst = burst
                live.turn.ended = True
                await live.set_user_speech_burst(True)
                self.assertFalse(live._listen_burst_on)
                self.assertEqual(calls, [])
                await live.prearm_speech_chunk(live.turn_seq + 1)
                self.assertEqual(calls, [(2, 4)])
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_real_min_follows_2_latent_stage_not_a_longer_env(self):
        async def scenario():
            live, _client = await self._live(
                LIVEACT_TURN_CHUNK_BURST="1",
                LIVEACT_TURN_CHUNK_BURST_PATTERN="2,4",
                LIVEACT_SPEECH_REAL_MIN_SEC="0.80",
            )
            try:
                self.assertAlmostEqual(live._speech_first_stage_sec(), 0.40)
                self.assertAlmostEqual(live._speech_real_min_sec(), 0.40)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_second_listen_burst_start_does_not_repost(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_TURN_CHUNK_BURST="1", LIVEACT_USER_SPEECH_BURST="1",
            )
            try:
                calls = []

                async def burst(_run_id, _turn_seq, pattern):
                    calls.append(tuple(pattern))
                    return {}

                client.request_chunk_burst = burst
                live.turn.ended = True
                live.LISTEN_BURST_PERIOD_SEC = 30
                await live.set_user_speech_burst(True)
                await live.set_user_speech_burst(True)
                self.assertEqual(len(calls), 1)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_stop_invalidates_in_flight_listen_burst_start(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_TURN_CHUNK_BURST="1", LIVEACT_USER_SPEECH_BURST="1",
            )
            try:
                calls = []
                started = asyncio.Event()

                async def burst(_run_id, _turn_seq, pattern):
                    started.set()
                    await asyncio.sleep(0.05)
                    calls.append(tuple(pattern))
                    return {}

                client.request_chunk_burst = burst
                live.turn.ended = True
                start = asyncio.create_task(live.set_user_speech_burst(True))
                await started.wait()
                await live.set_user_speech_burst(False)
                await start
                self.assertFalse(live._listen_burst_on)
                self.assertTrue(live._listen_burst_task is None or live._listen_burst_task.done())
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_full_visible_stage_then_pad_is_cut_cleanly_by_next_chunk(self):
        async def scenario():
            live, client = await self._live(
                LIVEACT_SPEECH_LOOKAHEAD_PAD="1",
                LIVEACT_SPEECH_REAL_MIN_SEC="0.80",
                LIVEACT_TURN_CHUNK_BURST="0",
            )
            try:
                await live.feed(_pcm(live.sr, 0.80))
                self.assertAlmostEqual(live.turn.lookahead_pad_sec, 0.40, places=2)
                client.appended.clear()
                await live.feed(_pcm(live.sr, 0.20, value=2))
                self.assertAlmostEqual(live.turn.real_end_sec, live.turn.offset_sec + 1.00, places=2)
                self.assertAlmostEqual(client.appended[0], 0.20, places=2)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_action_defers_until_opening_and_skips_first_burst_stage(self):
        async def scenario():
            live, client = await self._live(LIVEACT_TURN_CHUNK_BURST="1")
            try:
                calls = []

                async def set_prompt(*_args, **kwargs):
                    calls.append(kwargs)
                    return {}

                client.set_prompt = set_prompt
                live.turn.ended = True
                await live.apply_action("A person nods the head twice while speaking")
                self.assertEqual(calls, [])
                self.assertTrue(live._pending_action)
                await live._flush_pending_action(skip=1)
                self.assertEqual(calls[0]["skip"], 1)
                self.assertEqual(calls[0]["stages"], live.ACTION_HOLD_STAGES)
                self.assertEqual(calls[0]["after"], live.LISTEN_PROMPT)
                self.assertEqual(live._pending_action, "")
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_late_action_while_speaking_does_not_skip(self):
        async def scenario():
            live, client = await self._live(LIVEACT_TURN_CHUNK_BURST="1")
            try:
                calls = []

                async def set_prompt(*_args, **kwargs):
                    calls.append(kwargs)
                    return {}

                client.set_prompt = set_prompt
                await live.apply_action("A person looking at the camera, smiling once warmly while speaking")
                self.assertEqual(calls[0].get("skip", 0), 0)
                self.assertEqual(calls[0]["stages"], live.ACTION_HOLD_STAGES)
            finally:
                await self._close(live)

        asyncio.run(scenario())

    def test_listen_cue_holds_two_stages_on_2_latent_burst(self):
        async def scenario():
            live, client = await self._live(LIVEACT_TURN_CHUNK_BURST="1")
            try:
                calls = []

                async def set_prompt(*_args, **kwargs):
                    calls.append(kwargs)
                    return {}

                client.set_prompt = set_prompt
                live.turn.ended = True
                live._listen_burst_on = True
                await live.nudge_listen()
                self.assertEqual(calls[0]["stages"], 2)
            finally:
                await self._close(live)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
