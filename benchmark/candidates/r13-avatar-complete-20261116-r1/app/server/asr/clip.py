"""FunASR 短句喂音：去掉前导静音，并在流式/离线稿之间择一。"""
from __future__ import annotations

import re

import numpy as np

# int16 峰值低于此值当成前导静音。句末语气词更轻，只切开头、不切尾巴。
_LEAD_PEAK = 400.0
_PUNCT = re.compile(r"[\s，,。.！!？?、；;：:।]")


def _as_float_wav(speech: np.ndarray) -> np.ndarray:
    wav = np.asarray(speech).reshape(-1).astype(np.float32)
    if wav.size and float(np.max(np.abs(wav))) > 1.5:
        wav = wav / 32768.0
    return wav


def first_speech_frame_index(frames, pad_frames: int = 1) -> int:
    """preroll 里第一帧有声音的位置；前面的静音不要喂给流式 Paraformer。"""
    for i, frame in enumerate(frames):
        peak = float(np.max(np.abs(np.asarray(frame).reshape(-1)))) if frame is not None else 0.0
        if peak >= _LEAD_PEAK:
            return max(0, i - pad_frames)
    return len(frames)


def trim_leading_silence(speech: np.ndarray, sr: int = 16000, pad_ms: int = 80) -> np.ndarray:
    """去掉前导静音，保留 pad_ms 给起始辅音。尾巴原样留下，避免切掉「啊」「好」。"""
    wav = np.asarray(speech).reshape(-1)
    if wav.size == 0:
        return wav
    peak_th = _LEAD_PEAK if float(np.max(np.abs(wav))) > 1.5 else _LEAD_PEAK / 32768.0
    hop = max(1, int(sr * 0.02))
    pad = int(sr * pad_ms / 1000)
    for i in range(0, wav.size, hop):
        sl = wav[i : i + hop]
        if sl.size and float(np.max(np.abs(sl))) >= peak_th:
            start = max(0, i - pad)
            return wav[start:]
    return wav


def pick_asr_text(streamed: str, refined: str) -> str:
    """流式和离线二遍择一。二遍常砍句末语气词；流式有时末字复读。

    一边是另一边的前缀时取更长的，复读末字（没有有）仍信二遍。
    中间改字（你干嘛 / 你在干嘛）仍信二遍。
    """
    stream = (streamed or "").strip()
    final = (refined or "").strip()
    if not final:
        return stream
    if not stream:
        return final
    ns = _PUNCT.sub("", stream)
    nf = _PUNCT.sub("", final)
    if not nf:
        return stream
    if ns == nf:
        return final
    if ns.startswith(nf):
        extra = ns[len(nf):]
        if extra and nf and extra == nf[-1] * len(extra):
            return final
        return stream
    # 同长度短句二遍常改坏（意思说 → 思是说），中间多字才信二遍。
    if len(ns) == len(nf) and len(ns) <= 8:
        return stream
    return final
