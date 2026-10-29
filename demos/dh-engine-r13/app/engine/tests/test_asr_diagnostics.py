"""Tracing must be bounded, opt-in, and transparent to the input pipeline."""
import asyncio
import json
import sys
import time
from types import SimpleNamespace
import wave

from engine import asr_diagnostics as diag


class Frame:
    def __init__(self, pcm):
        self.pcm = pcm

    def tobytes(self):
        return self.pcm


class Gate:
    enabled = True
    threshold = 0.38
    last_sim = 0.2

    def decide(self, *args):
        return False, None

    def enroll(self):
        return True, 'locked'

    def check(self):
        return False, 'ignore'


def install_fake(monkeypatch, tmp_path, balanced=False):
    class Session:
        def __init__(self, sid='one', lang='zh'):
            self.sid, self.lang = sid, lang
            self.cfg = SimpleNamespace(turn=SimpleNamespace(frame_ms=80, vad_threshold=.5),
                                       audio=SimpleNamespace(sample_rate=16000, frame_ms=80))
            self.spk_gate, self.vad = Gate(), lambda frame: 0.9
            if balanced:
                import numpy as np
                self.vad = lambda frame: .9 if frame.any() else .0
                self.spk_gate.ref = np.array([1., 0.])
                self.spk_gate.embedder = SimpleNamespace(embed=lambda pcm: np.array([.7, .0]))
                self.spk_gate.reset = lambda: None
            self._frame_i, self._preroll, self._collecting = 0, [], True
            self._endpoint_text = None
            self.received, self.messages = [], []

            async def feed(frame):
                self.received.append(frame.tobytes())
                return 'unchanged'

            self.asr = SimpleNamespace(feed=feed)

        async def _on_frame(self, frame):
            self._frame_i += 1
            vad = self.vad(frame)
            keep, _ = self.spk_gate.decide(frame, vad, .5)
            if not keep:
                frame = Frame(bytes(len(frame.tobytes())))
            self._preroll.append(frame)
            return await self.asr.feed(frame)

        async def send_json(self, data):
            self.messages.append(data)

        def _zh_endpoint_future(self, audio, metrics, speech_at):
            if self._endpoint_text is not None:
                return self._endpoint_text[2]
            future = asyncio.get_running_loop().create_future()
            self._endpoint_text = (metrics, speech_at, future)
            future.set_result('partial')
            return future

        async def close(self):
            pass

    monkeypatch.setitem(sys.modules, 'server.session', SimpleNamespace(Session=Session))
    if balanced:
        from engine import speaker_filter
        monkeypatch.setattr(speaker_filter, '_installed', False)
        monkeypatch.setenv('DH_ZH_SPEAKER_FILTER', 'balanced')
        speaker_filter.install()
    monkeypatch.setattr(diag, '_installed', False)
    monkeypatch.setenv('DH_ASR_DIAGNOSTICS_DIR', str(tmp_path))
    assert diag.install()
    assert not diag.install()
    return Session


def arm(path, expires=None):
    (path/'arm.json').write_text(json.dumps({'expires_at': expires or time.time()+60,
                                           'seconds': 10}))


def test_one_chinese_session_only_and_expired_arm(monkeypatch, tmp_path):
    cls = install_fake(monkeypatch, tmp_path)

    async def run():
        assert cls()._dh_asr_trace is None
        arm(tmp_path, time.time()-1)
        assert cls('expired')._dh_asr_trace is None
        arm(tmp_path)
        assert cls('hindi', 'hi')._dh_asr_trace is None
        first = cls()
        assert first._dh_asr_trace is not None
        assert cls('second')._dh_asr_trace is None
        await first.close()

    asyncio.run(run())


def test_gate_and_asr_audio_alignment_without_behavior_change(monkeypatch, tmp_path):
    cls = install_fake(monkeypatch, tmp_path)

    async def run():
        arm(tmp_path)
        session = cls()
        pcm = b'\x01\x02'*1280
        assert await session._on_frame(Frame(pcm)) == 'unchanged'
        assert session.received == [bytes(len(pcm))]
        await session.send_json({'type':'hello', 'secret':'must-not-be-recorded'})
        await session.send_json({'type':'asr_final', 'text':'fragment'})
        future = session._zh_endpoint_future(Frame(pcm), object(), 1.0)
        assert session._zh_endpoint_future(Frame(pcm), object(), 1.0) is future
        await asyncio.sleep(0)
        await session.close()

    asyncio.run(run())
    for name, expected in [('raw', b'\x01\x02'*1280), ('gated', bytes(2560)),
                           ('asr', bytes(2560)), ('preview', b'\x01\x02'*1280)]:
        with wave.open(str(tmp_path/'one'/(name+'.wav'))) as source:
            assert source.readframes(source.getnframes()) == expected
    text = (tmp_path/'one/events.jsonl').read_text()
    assert 'must-not-be-recorded' not in text
    events = [json.loads(line) for line in text.splitlines()]
    assert next(e for e in events if e['event']=='asr_feed')['frame'] == 1
    assert next(e for e in events if e['event']=='frame')['keep'] is False
    assert sum(e['event']=='preview_start' for e in events) == 1


def test_recording_limit_and_disk_failure_are_fail_open(monkeypatch, tmp_path):
    cls = install_fake(monkeypatch, tmp_path)
    monkeypatch.setattr(diag, 'MAX_BYTES', 1)

    async def run():
        arm(tmp_path)
        session = cls()
        assert await session._on_frame(Frame(b'\x01\x02'*1280)) == 'unchanged'
        assert session._dh_asr_trace.closed
        assert await session._on_frame(Frame(b'\x01\x02'*1280)) == 'unchanged'
        await session.close()
        trace = diag.Trace(tmp_path, 'disk', 10)
        trace.events.close()
        trace.event('write-to-closed-file')
        assert trace.closed

    asyncio.run(run())


def test_deadline_stops_recording_without_another_audio_frame(tmp_path):
    async def run():
        trace = diag.Trace(tmp_path, 'timeout', .01)
        await asyncio.sleep(.03)
        assert trace.closed

    asyncio.run(run())


def test_buffered_frames_keep_raw_alignment_and_asr_source_indexes(monkeypatch, tmp_path):
    import numpy as np
    cls = install_fake(monkeypatch, tmp_path, balanced=True)
    pcm = [np.zeros(1280, np.int16) for _ in range(6)]
    pcm += [np.full(1280, i, np.int16) for i in range(1, 11)]
    async def run():
        arm(tmp_path)
        session = cls()
        for frame in pcm[:-1]:
            await session._on_frame(frame)
        assert len(session.received) == 15
        await session._on_frame(pcm[-1])
        assert session.received == [frame.tobytes() for frame in pcm]
        await session.close()
    asyncio.run(run())
    expected = b''.join(frame.tobytes() for frame in pcm)
    for name in ('raw', 'gated', 'asr'):
        with wave.open(str(tmp_path/'one'/(name+'.wav'))) as w:
            assert w.readframes(w.getnframes()) == expected
    events = [json.loads(line) for line in (tmp_path/'one/events.jsonl').read_text().splitlines()]
    assert [e['frame'] for e in events if e['event']=='asr_feed'] == list(range(1, 17))
    assert [e['frame'] for e in events if e['event']=='frame'] == list(range(1, 17))
    assert all(e['keep'] is True for e in events if e['event']=='frame')
