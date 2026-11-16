"""Bounded, one-session input tracing, armed explicitly by an expiring file."""
from __future__ import annotations

import asyncio
from functools import wraps
import json
import logging
import os
from pathlib import Path
import time
import wave

log = logging.getLogger(__name__)
MAX_SECONDS = 180
MAX_BYTES = 64 * 1024 * 1024
_installed = False


class Trace:
    def __init__(self, directory: Path, sid: str, seconds: float):
        self.directory = directory / sid
        self.directory.mkdir(mode=0o700)
        self.started = time.monotonic()
        self.closed = False
        self.bytes = 0
        self.frame = {}
        self.streams = {}
        self.offsets = {}
        for name in ('raw', 'gated', 'asr', 'preview'):
            path = self.directory / (name + '.wav')
            stream = wave.open(str(path), 'wb')
            path.chmod(0o600)
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            self.streams[name] = stream
            self.offsets[name] = 0
        self.events = (self.directory / 'events.jsonl').open('w', encoding='utf-8')
        (self.directory / 'events.jsonl').chmod(0o600)
        self.event('start', sid=sid, limit_sec=seconds, unix_time=time.time(),
                   raw_scope='PCM entering Session._on_frame, after RTC decoding/resampling')
        self.timer = asyncio.get_running_loop().call_later(seconds, self.close, 'time limit')

    def event(self, kind: str, **fields):
        if self.closed:
            return
        try:
            self.events.write(json.dumps({'event': kind, 'at_ms': round(
                (time.monotonic() - self.started) * 1000, 2), **fields}, ensure_ascii=False) + '\n')
        except Exception:
            self.close('event write failed')

    def audio(self, name: str, pcm: bytes):
        offset = self.offsets[name]
        if self.closed:
            return offset
        if self.bytes + len(pcm) > MAX_BYTES:
            self.close('byte limit')
            return offset
        try:
            self.streams[name].writeframesraw(pcm)
            self.bytes += len(pcm)
            self.offsets[name] += len(pcm) // 2
        except Exception:
            self.close('audio write failed')
        return offset

    def close(self, reason: str):
        if self.closed:
            return
        self.closed = True
        try:
            self.events.write(json.dumps({'event': 'stop', 'reason': reason,
                'at_ms': round((time.monotonic() - self.started)*1000, 2),
                'samples': dict(self.offsets)}) + '\n')
        except Exception:
            pass
        if hasattr(self, 'timer'):
            self.timer.cancel()
        for stream in self.streams.values():
            try:
                stream.close()
            except Exception:
                pass
        try:
            self.events.close()
        except Exception:
            pass
        log.info('ASR diagnostic stopped: %s (%s)', self.directory.name, reason)


def _claim(session):
    root = os.getenv('DH_ASR_DIAGNOSTICS_DIR', '').strip()
    if not root or session.lang != 'zh':
        return None
    directory = Path(root)
    arm = directory / 'arm.json'
    try:
        settings = json.loads(arm.read_text())
        if not time.time() < float(settings['expires_at']):
            return None
        seconds = min(MAX_SECONDS, max(1.0, float(settings.get('seconds', MAX_SECONDS))))
        # Claim atomically. Later sessions require a new explicit arm file.
        arm.rename(directory / ('consumed-' + session.sid + '.json'))
        trace = Trace(directory, session.sid, seconds)
        trace.event('configuration', turn=dict(session.cfg.turn.__dict__),
                    speaker_lock=bool(session.spk_gate.enabled),
                    speaker_threshold=session.spk_gate.threshold,
                    speaker_filter_mode=getattr(session.spk_gate, '_dh_filter_mode', 'enforce'))
        return trace
    except FileNotFoundError:
        return None
    except Exception:
        log.warning('ASR diagnostic could not be armed', exc_info=True)
        return None


def _tap_inputs(session, trace):
    vad = session.vad

    class VadTap:
        def __call__(self, frame):
            result = vad(frame)
            trace.frame['vad'] = float(result)
            return result

        def __getattr__(self, name):
            return getattr(vad, name)

    session.vad = VadTap()
    for name in ('decide', 'enroll', 'check'):
        original = getattr(session.spk_gate, name)

        def tap(*args, _original=original, _name=name, **kwargs):
            result = _original(*args, **kwargs)
            trace.frame['keep'] = bool(result[0])
            trace.frame['gate_' + _name] = list(result)
            trace.frame['speaker_similarity'] = float(session.spk_gate.last_sim)
            trace.frame['speaker_would_keep'] = bool(
                getattr(session.spk_gate, '_dh_would_keep', result[0]))
            return result

        setattr(session.spk_gate, name, tap)
    feed = session.asr.feed

    async def feed_tap(frame):
        if not trace.closed:
            stream = getattr(session, '_dh_speaker_input', None)
            source = stream.sources.get(id(frame)) if stream is not None else next((session._frame_i - len(session._preroll) + i + 1
                           for i, item in enumerate(session._preroll) if item is frame), None)
            pcm = frame.tobytes()
            offset = trace.audio('asr', pcm)
            trace.event('asr_feed', frame=source, offset=offset, samples=len(pcm)//2)
        return await feed(frame)

    session.asr.feed = feed_tap


def install():
    global _installed
    if _installed or not os.getenv('DH_ASR_DIAGNOSTICS_DIR', '').strip():
        return False
    from server.session import Session

    _installed = True
    init = Session.__init__
    on_frame = Session._on_frame
    send = Session.send_json
    preview = Session._zh_endpoint_future
    close = Session.close

    @wraps(init)
    def traced_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        trace = _claim(self)
        self._dh_asr_trace = trace
        if trace is not None:
            _tap_inputs(self, trace)

    @wraps(on_frame)
    async def traced_frame(self, frame):
        trace = getattr(self, '_dh_asr_trace', None)
        if trace is None or trace.closed:
            return await on_frame(self, frame)
        pcm = frame.tobytes()
        offset = trace.audio('raw', pcm)
        trace.frame = {'frame': offset // (len(pcm)//2) + 1, 'keep': True}
        try:
            return await on_frame(self, frame)
        finally:
            # Mirror the exact gate outcome; never mutate the pipeline's audio.
            stream = getattr(self, '_dh_speaker_input', None)
            if stream is None:
                trace.audio('gated', pcm if trace.frame['keep'] else bytes(len(pcm)))
            else:
                # Buffered outputs are recorded when their decision is resolved.
                trace.frame.update(vad=stream.last_vad, keep=stream.last_keep,
                                   speaker_pending=len(stream.pending))
            trace.event('frame', offset=offset, samples=len(pcm)//2,
                        collecting=self._collecting, **trace.frame)

    @wraps(send)
    async def traced_send(self, data):
        trace = getattr(self, '_dh_asr_trace', None)
        if trace is not None and data.get('type') in {
            'state', 'action', 'asr_partial', 'asr_final', 'speaker_lock', 'metrics'
        }:
            # Never record hello, credentials, or full conversation history.
            trace.event('message', data=data)
        return await send(self, data)

    @wraps(preview)
    def traced_preview(self, audio, metrics, speech_at):
        existing = self._endpoint_text
        future = preview(self, audio, metrics, speech_at)
        trace = getattr(self, '_dh_asr_trace', None)
        if (trace is not None and not trace.closed
                and (existing is None or future is not existing[2])):
            pcm = audio.tobytes()
            offset = trace.audio('preview', pcm)
            trace.event('preview_start', frame=self._frame_i, offset=offset,
                        samples=len(pcm)//2, speech_at=speech_at)

            def done(result):
                if not result.cancelled():
                    try:
                        trace.event('preview_done', offset=offset, text=result.result())
                    except Exception:
                        trace.event('preview_failed', offset=offset)

            future.add_done_callback(done)
        return future

    @wraps(close)
    async def traced_close(self, *args, **kwargs):
        try:
            return await close(self, *args, **kwargs)
        finally:
            trace = getattr(self, '_dh_asr_trace', None)
            if trace is not None:
                trace.close('session closed')

    Session.__init__ = traced_init
    Session._on_frame = traced_frame
    Session.send_json = traced_send
    Session._zh_endpoint_future = traced_preview
    Session.close = traced_close
    return True
