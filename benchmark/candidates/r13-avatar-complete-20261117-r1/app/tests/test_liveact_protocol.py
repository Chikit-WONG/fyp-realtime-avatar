import asyncio
import json
from urllib.parse import parse_qs

import httpx
import pytest

from server.avatar.live import AvatarLive, LiveTurn
from server.avatar.liveact_client import FRAME_END_INDEX, FRAME_HEADER, LiveActClient
from server.config import ModelCfg


def test_flexible_v_stream_contract_and_pcm_submission():
    async def scenario():
        captured = []

        def handle(request):
            captured.append(request)
            if request.url.path == "/api/preparations":
                assert json.loads(request.content)["variant"] == "V"
                return httpx.Response(202, json={"preparation_id": "prep-1"})
            if request.url.path == "/api/preparations/prep-1":
                return httpx.Response(200, json={"status": "ready"})
            if request.url.path == "/api/runs":
                form = parse_qs(request.content.decode())
                assert form["variant"] == ["V"]
                assert form["resolution"] == ["256x416"]
                assert form["stream_stage1_audio_frames"] == ["29"]
                assert form["streaming_audio"] == ["true"]
                assert form["chunk_schedule"] == ["1,2,4"]
                return httpx.Response(202, json={"run_id": "run-1"})
            assert request.url.path == "/api/runs/run-1/audio"
            assert request.headers["X-Audio-Sample-Rate"] == "24000"
            assert request.content == b"\x00\x01" * 20
            return httpx.Response(200, json={"ok": True})

        assert ModelCfg().liveact_variant == "V"
        client = LiveActClient("http://liveact.invalid", "fixture-avatar", variant="V")
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            assert (await client.create_stream_run())["run_id"] == "run-1"
            await client.append_audio("run-1", b"\x00\x01" * 20, 24000)
            await client.prepare()
            assert len(captured) == 4  # repeated prepare uses its cached result
        finally:
            await client.aclose()

    asyncio.run(scenario())


class FragmentedStream(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        for offset in range(0, len(self.data), 3):
            yield self.data[offset:offset + 3]


@pytest.mark.parametrize("magic", [b"AVF1", b"BAD!"])
def test_frame_parser_handles_fragmented_http_records_and_rejects_bad_magic(magic):
    async def scenario():
        first = FRAME_HEADER.pack(magic, 0, 0, 256, 416, 4) + b"jpeg"
        end = FRAME_HEADER.pack(b"AVF1", FRAME_END_INDEX, 0, 0, 0, 0)
        client = LiveActClient("http://liveact.invalid", "fixture-avatar", variant="V")
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=FragmentedStream(first + end))
        ))
        try:
            if magic == b"AVF1":
                assert [frame async for frame in client.frames("run-1")] == [first, end]
            else:
                with pytest.raises(RuntimeError, match="desynchronised"):
                    _ = [frame async for frame in client.frames("run-1")]
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_frame_stream_failure_marks_run_dead_and_falls_back_to_pcm():
    class BrokenFramesClient:
        chunk_schedule = "1,2,4"
        prompt = ""

        def __init__(self):
            self.cancelled = []

        async def frames(self, run_id):
            if False:
                yield b""
            raise RuntimeError("injected frame stream failure")

        async def cancel(self, run_id):
            self.cancelled.append(run_id)

    async def scenario():
        sent = []
        client = BrokenFramesClient()

        async def send_json(message):
            sent.append(message)

        async def noop(*_args):
            return None

        live = AvatarLive(
            client,
            sr=24000,
            fps=20,
            sid="failure-probe",
            send_json=send_json,
            send_bytes=noop,
            on_playback_start=noop,
        )
        live.run_id = "injected-run"
        live._run_done = asyncio.Event()
        live._frames_task = asyncio.current_task()
        play_q = asyncio.Queue()
        await play_q.put(b"\x00\x00" * 4800)
        await play_q.put(None)
        turn = LiveTurn(offset_sec=0.0, play_q=play_q)
        live.turn = turn

        await live._forward_frames(live.run_id)
        if turn.playback_task is not None:
            await turn.playback_task

        assert live._run_done.is_set()
        assert client.cancelled == ["injected-run"]
        assert [message["type"] for message in sent] == [
            "avatar_audio_start",
            "avatar_audio_fallback",
            "pcm",
        ]

    asyncio.run(scenario())


def test_cold_persistent_run_waits_for_real_video_before_first_turn():
    class StubClient:
        chunk_schedule = "1,2,4"
        prompt = ""

    async def scenario():
        statuses = []

        async def send_json(message):
            statuses.append(message)

        async def noop(*_args):
            return None

        live = AvatarLive(StubClient(), sr=24000, fps=20, sid="warm-probe",
                          send_json=send_json, send_bytes=noop, on_playback_start=noop)
        live.run_id = "run-1"
        live._run_done.clear()
        live._frames_task = asyncio.create_task(asyncio.sleep(5))
        try:
            waiter = asyncio.create_task(live.wait_until_warm())
            await asyncio.sleep(0)
            assert not waiter.done()
            assert statuses[-1]["state"] == "warming"
            live.video_frames = int(live._warm_video_sec() * live.fps)
            assert live._mark_warm_if_ready()
            await asyncio.wait_for(waiter, timeout=1)
        finally:
            live._frames_task.cancel()
            await asyncio.gather(live._frames_task, return_exceptions=True)

    asyncio.run(scenario())


def test_attached_listener_does_not_rotate_live_run():
    class StubClient:
        chunk_schedule = "1,2,4"
        prompt = ""

    async def scenario():
        async def noop(*_args):
            return None

        live = AvatarLive(StubClient(), sr=24000, fps=20, sid="browser",
                          send_json=noop, send_bytes=noop, on_playback_start=noop)
        live.run_id = "run-1"
        live._run_done.clear()
        live.fed_samples = int((live.ROTATE_AFTER_SEC + 1) * live.sr)
        live._frames_task = asyncio.create_task(asyncio.sleep(5))
        rotated = []

        async def finish(*_args, **_kwargs):
            rotated.append("finish")

        async def start(*_args, **_kwargs):
            rotated.append("start")

        live.finish = finish
        live._start_locked = start
        try:
            await live.maybe_rotate()
            assert rotated == []
            live.sid = "parked"
            await live.maybe_rotate()
            assert rotated == ["finish", "start"]
        finally:
            live._frames_task.cancel()
            await asyncio.gather(live._frames_task, return_exceptions=True)

    asyncio.run(scenario())


def test_attached_listener_keeps_feeding_after_rotation_threshold():
    class StubClient:
        chunk_schedule = "1,2,4"
        prompt = ""

    async def scenario():
        async def noop(*_args):
            return None

        live = AvatarLive(StubClient(), sr=24000, fps=20, sid="browser",
                          send_json=noop, send_bytes=noop, on_playback_start=noop)
        live.run_id = "run-1"
        live._run_done.clear()
        live.fed_samples = int((live.ROTATE_AFTER_SEC + 1) * live.sr)
        live._frames_task = asyncio.create_task(asyncio.sleep(5))
        fed = asyncio.Event()

        async def feed(*_args, **_kwargs):
            fed.set()

        live._keep_idle_audio = feed
        live._idle_task = asyncio.create_task(live._idle_loop())
        try:
            await asyncio.wait_for(fed.wait(), timeout=1)
        finally:
            live._idle_task.cancel()
            live._frames_task.cancel()
            await asyncio.gather(live._idle_task, live._frames_task, return_exceptions=True)

    asyncio.run(scenario())


def test_interrupt_filters_only_old_lips_not_new_silent_padding():
    class StubClient:
        chunk_schedule = "1,2,4"
        prompt = ""

    async def scenario():
        statuses = []

        async def send_json(message):
            statuses.append(message)

        async def noop(*_args, **_kwargs):
            return None

        live = AvatarLive(StubClient(), sr=24000, fps=20, sid="browser",
                          send_json=send_json, send_bytes=noop, on_playback_start=noop)
        live.run_id = "run-1"
        live._run_done.clear()
        live._frames_task = asyncio.create_task(asyncio.sleep(5))
        live._idle_task = asyncio.create_task(asyncio.sleep(5))
        live.video_frames = 160  # 8.0 s of picture
        live.fed_samples = 10 * live.sr

        truncate_args = []

        async def truncate(keep_sec, **kwargs):
            truncate_args.append((keep_sec, kwargs))
            # Simulate the backend's exact consumed boundary, shorter than
            # the fixed 0.8 s fallback for a nearly completed stage.
            kept = 8.6
            live.fed_samples = round(kept * live.sr)
            return kept

        async def pad():
            live.fed_samples = 10 * live.sr

        live._truncate_audio_locked = truncate
        live._ensure_ahead_locked = pad
        live.reset_listen_prompt = noop
        try:
            await live.interrupt()
            assert live.fed_sec == 10
            assert truncate_args[0][0] == 8.0
            assert truncate_args[0][1]["use_consumed_boundary"] is True
            assert truncate_args[0][1]["fallback_keep_seconds"] == 8.8
            assert live.interrupt_keep_sec == pytest.approx(8.6)
            assert statuses[-1]["idle_from_ms"] == 8600
        finally:
            live._idle_task.cancel()
            live._frames_task.cancel()
            await asyncio.gather(live._idle_task, live._frames_task, return_exceptions=True)

    asyncio.run(scenario())
