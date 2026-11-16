"""Replay unmarked recordings through Session.on_audio, without LLM/TTS/media.

Run inside a deployed runtime with its read-only models. The two arms share
models and differ only in the Chinese short-conflict guard. No live session,
gateway lease, or deployed process is changed.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import importlib.util
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace
import wave

import numpy as np

import engine
from server.config import CONFIG, models_for_lang
from server.session import Session
from server.turn.state_machine import OpenTurn
from server.turn.smart_turn import SmartTurn
from server.turn.text_eot import FireRedTextEOT, NamoTextEOT
from server.turn.vad import build_vad
from server.asr.firered_aed import FireRedASR
from server.asr.whisper_asr import WhisperASR


def read_audio(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2')
        if w.getnchannels() > 1:
            pcm = pcm.reshape(-1, w.getnchannels())[:, 0]
    if rate != 16000:
        pcm = np.interp(np.arange(round(len(pcm) * 16000 / rate)) * rate / 16000,
                        np.arange(len(pcm)), pcm).astype(np.int16)
    return pcm


class ProbeSession(Session):
    async def send_json(self, msg):
        if msg.get('type') == 'asr_partial':
            self.previews.append({'at_ms': round((time.monotonic()-self.started)*1000),
                                  'text': msg.get('text', '')})

    async def _arm_zh_draft(self, *args, **kwargs):
        pass

    async def _start_spec(self, *args, **kwargs):
        pass

    async def _arm_endpoint_reply(self, *args, **kwargs):
        pass

    async def _commit(self):
        at = time.monotonic()
        reason = self.turn.last_reason
        end = self._last_speech_at
        pending = self._reusable_endpoint_text()
        self.metrics.t_commit = at
        self._collecting = False
        raw = np.concatenate(self._turn_audio) if self._turn_audio else np.zeros(0, np.int16)
        self._turn_audio = []
        text = (await pending) if pending is not None else await self.asr.transcribe_pcm(raw)
        evidence = getattr(self.turn, "evidence", None)
        self.results.append({
            'at_ms': round((at-self.started)*1000),
            'speech_end_to_commit_ms': round((at-end)*1000),
            'reason': reason,
            'text': text,
            'audio_eot': getattr(evidence, 'audio_eot', None),
            'text_eot': getattr(evidence, 'text_eot', None),
            'silence_ms': getattr(self.turn, 'silence_ms', None),
            'turn_speech_ms': getattr(self.turn, 'turn_speech_ms', None),
            'commit_speech_ms': getattr(self.turn.cfg, '_dh_last_commit_speech_ms', None),
            'commit_audio_eot': getattr(self.turn.cfg, '_dh_last_commit_audio_eot', None),
            'commit_text_eot': getattr(self.turn.cfg, '_dh_last_commit_text_eot', None),
            'hard_timeout_ms': getattr(self.turn.cfg, 'hard_timeout_ms', None),
            'floor_ms': float(getattr(self.turn.cfg, '_dh_floor_ms', 0.0)),
            'clause_hold_ms': float(getattr(self.turn.cfg, '_dh_clause_floor_ms', 0.0)),
        })
        # No reply is synthesized. Resume listening to count every fragment.
        self.turn.on_bot_done()


async def replay(cfg, comps, name, pcm, lang):
    session = ProbeSession(None, cfg, comps, name, lang)
    session.results, session.previews = [], []
    session.started = time.monotonic()
    audio = np.concatenate([np.zeros(6400, np.int16), pcm, np.zeros(38400, np.int16)])
    n = cfg.audio.frame_samples
    for i in range(0, len(audio)-n+1, n):
        await asyncio.sleep(max(0, session.started+i/16000-time.monotonic()))
        await session.on_audio(audio[i:i+n].tobytes())
    if session._eot_task:
        await session._eot_task
    session._closed = True
    for task in [session._zh_endpoint_task, session._bc_task, session._listen_cue_task]:
        if task and not task.done():
            task.cancel()
    return {'name': name, 'lang': lang, 'duration_sec': len(pcm)/16000,
            'fragments': session.results, 'previews': session.previews}


async def main(args):
    spec = importlib.util.spec_from_file_location('candidate_turn_endpoint', args.candidate)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    original = OpenTurn._short_conflict_commit
    policy.install('adaptive')
    guarded = OpenTurn._short_conflict_commit
    m = CONFIG.models
    smart = SmartTurn(m.smart_turn_model)
    factory = lambda: FireRedASR(m.asr_model, m.firered_asr_root, m.asr_device)
    factory()  # Warm the model before measuring submission latency.
    comps = SimpleNamespace(langs={}, vad_factory=lambda: build_vad('silero', onnx=True),
                            asr_factory=factory, speaker_embedder=None, frag_cache=None,
                            text_eot=FireRedTextEOT(m.firered_eot_dir, m.firered_eot_model),
                            smart_turn=smart, asr_final=None, avatar=None)
    cfg = replace(CONFIG, models=replace(m, speaker_lock=False),
                  turn=replace(CONFIG.turn, speculative=False, speculative_tts=False, backchannel=False))
    clips = [(p.stem, read_audio(p)) for p in sorted(Path(args.corpus).glob('*.wav'))]
    # Artificially extend a breath in a real recording; keep originals separate.
    ref = read_audio(Path(args.reference))
    for at in args.pause_positions:
        pos = int(at*16000)
        clips.append((f'real-ref-pause1200-at{at}',
                      np.concatenate([ref[:pos], np.zeros(19200, np.int16), ref[pos:]])))
    records = []
    for name, pcm in clips:
        row = {'name': name}
        for arm, method in [('baseline', original), ('candidate', guarded)]:
            OpenTurn._short_conflict_commit = method
            row[arm] = await replay(cfg, comps, name+'-'+arm, pcm, 'zh')
            print(name, arm, json.dumps(row[arm]['fragments'], ensure_ascii=False), flush=True)
        records.append(row)
        Path(args.output).write_text(json.dumps({'scope':'real-time unmarked Session.on_audio; replies/media disabled; speaker lock disabled',
                                                'threshold': policy.SHORT_READY_TEXT_MIN,
                                                'records':records}, ensure_ascii=False, indent=2)+'\n')
    if args.hindi:
        hi = models_for_lang(m, 'hi')
        comps.asr_factory = lambda: WhisperASR(hi.asr_whisper_model, hi.asr_device, 'hi')
        comps.asr_factory()
        comps.text_eot = NamoTextEOT(hi.namo_eot_dir, hi.namo_eot_model)
        cfg = replace(cfg, models=replace(hi, speaker_lock=False))
        for p in sorted(Path(args.hindi).glob('*.wav')):
            row = {'name':'hi-'+p.stem}
            for arm, method in [('baseline', original), ('candidate', guarded)]:
                OpenTurn._short_conflict_commit = method
                row[arm] = await replay(cfg, comps, row['name']+'-'+arm, read_audio(p), 'hi')
                print(row['name'], arm, json.dumps(row[arm]['fragments'], ensure_ascii=False), flush=True)
            records.append(row)
            Path(args.output).write_text(json.dumps({'scope':'real-time unmarked Session.on_audio; replies/media disabled; speaker lock disabled',
                                                    'threshold':policy.SHORT_READY_TEXT_MIN,
                                                    'records':records}, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--hindi', default='')
    parser.add_argument('--pause-positions', nargs='*', type=float, default=[0.72, 1.04, 1.36])
    parser.add_argument('--output', required=True)
    asyncio.run(main(parser.parse_args()))
