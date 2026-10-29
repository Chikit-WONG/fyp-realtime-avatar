"""Whisper（transformers）整段识别，套 StreamingASR 接口，给中文以外的语言用（印地语等）。

Whisper 不是真流式：`feed` 只攒音频，`peek_final`（进入 ARMED 时，做文本 EOT / 投机）和
`finish`（COMMIT）各解一次整段。两次之间音频没变化就复用结果，COMMIT→定稿几乎 0 ms。
turbo 版解码器只有 4 层，3 s 语音在 GPU 上 ~150–250 ms。
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import unicodedata
from typing import Optional

import numpy as np

from .context import strip_prompt_leak

log = logging.getLogger(__name__)

_MODEL = None
_PROCESSOR = None
_DEVICE = "cuda:0"
_MODEL_PATH = ""
_LOCK = threading.Lock()       # 加载
_GEN_LOCK = threading.Lock()   # 推理串行化（多会话共享一个模型）

# 语种门放行的近亲语言（Whisper 常把印地语判成乌尔都语/马拉地语等）
_LANG_FAMILY = {
    "hi": {"hi", "ur", "mr", "ne", "pa", "sa", "bn", "gu"},
}
_HI_ALLOW_EN_DEFAULT = False


def _hi_allow_en() -> bool:
    raw = os.getenv("HI_ALLOW_EN")
    if raw is None:
        return _HI_ALLOW_EN_DEFAULT
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _extra_langs(session_lang: str) -> set[str]:
    extra: set[str] = set()
    if (session_lang or "").lower() == "hi" and _hi_allow_en():
        extra.add("en")
    return extra


def _should_drop_other_language(
    session_lang: str,
    detected: str,
    p_top: float,
    p_family: float,
    *,
    short_clip: bool,
) -> bool:
    """长音频明确是未放行的外语才丢；英语可经 HI_ALLOW_EN 放行。"""
    family = _LANG_FAMILY.get(session_lang or "")
    if not family:
        return False
    if detected in family or detected in _extra_langs(session_lang):
        return False
    if p_top < 0.6 or p_family >= 0.2:
        return False
    return not short_clip


def _decode_language(session_lang: str, detected: str | None, p_top: float = 0.0) -> str:
    """印地语默认按 hi 解天城文；HI_ALLOW_EN 且明确是英语时才切 en。"""
    if detected and detected in _extra_langs(session_lang) and p_top >= 0.6:
        return detected
    return session_lang
# 短接话词：语种门常把它们判成单词语种不稳，不能当幻听丢掉。
_HI_KEEP_SHORT = {
    "हाँ", "हां", "जी", "नमस्ते", "नमस्कार", "अच्छा", "ठीक", "ठीक है",
    "धन्यवाद", "शुक्रिया",
}
def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text or "")


def _has_latin(text: str) -> bool:
    return any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in text or "")


def _hi_non_devanagari_action(text: str) -> str:
    """hi 解码出非天城文：retry_en / drop。"""
    if not text:
        return "drop"
    if _hi_allow_en() and _has_latin(text):
        return "retry_en"
    return "drop"
# 太短的片段不解码（Whisper 对 <0.4 s 的输入几乎必幻听）。
_MIN_SEC = 0.4
# 只保留最近这么多秒：Whisper 单窗 30 s，回合也不该更长。
_MAX_SEC = 28.0


def _resolve(model: str) -> str:
    """允许指向 HF cache 的 snapshots 目录：取其中唯一的 hash 子目录。"""
    import os

    if os.path.isdir(model) and not os.path.exists(os.path.join(model, "config.json")):
        subs = [d for d in sorted(os.listdir(model)) if os.path.isdir(os.path.join(model, d))]
        if subs:
            return os.path.join(model, subs[-1])
    return model


def load_model(model: str, device: str, dtype: str = "float16"):
    global _MODEL, _PROCESSOR, _DEVICE, _MODEL_PATH
    model = _resolve(model)
    with _LOCK:
        if _MODEL is None:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            log.info("loading Whisper %s on %s", model, device)
            torch_dtype = getattr(torch, dtype)
            _PROCESSOR = WhisperProcessor.from_pretrained(model)
            _MODEL = WhisperForConditionalGeneration.from_pretrained(
                model, torch_dtype=torch_dtype, low_cpu_mem_usage=True
            ).to(device).eval()
            _DEVICE = device
            _MODEL_PATH = model
            # 预热：首次 generate 有 ~1 s 的图/内核初始化（纯零会被静音短路，用弱噪声）
            _transcribe_sync(np.random.default_rng(0).normal(0, 0.02, 16000 * 2).astype(np.float32), "hi")
            log.info("Whisper ready (hi decode=hi)")
    return _MODEL


def _prompt_kwargs(prompt: str):
    text = (prompt or "").strip()
    if not text or _PROCESSOR is None:
        return {}
    try:
        ids = _PROCESSOR.get_prompt_ids(text, return_tensors="pt")
        if hasattr(ids, "to"):
            ids = ids.to(_DEVICE)
        return {"prompt_ids": ids, "prompt_condition_type": "first-segment"}
    except Exception as exc:  # noqa: BLE001
        log.debug("whisper prompt_ids failed: %s", exc)
        return {}


def _transcribe_sync(wav: np.ndarray, language: str, *, keep_short: bool = False, prompt: str = "") -> str:
    import torch

    if _MODEL is None or _PROCESSOR is None:
        return ""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size < int(_MIN_SEC * 16000):
        return ""
    if wav.size > int(_MAX_SEC * 16000):
        wav = wav[-int(_MAX_SEC * 16000):]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak < 1e-3:
        return ""
    feats = _PROCESSOR(wav, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(_DEVICE, dtype=next(_MODEL.parameters()).dtype)
    p_family = 1.0
    decode_lang = language
    with _GEN_LOCK, torch.inference_mode():
        encoder_outputs = None
        # 语种门：环境噪声 / 别的语言（比如对着印地语页说中文）硬按 hi 解码只会出一串幻听，
        # 先用一步解码看语种，不像目标语（及其近亲）就当没说话。
        if language in _LANG_FAMILY:
            try:
                if os.getenv("WHISPER_REUSE_ENCODER", "1").strip().lower() not in {"0", "false", "no", "off"}:
                    # 同一段音频只编码一次；结果仅供本次语种判断和转写使用。
                    encoder_outputs = _MODEL.model.encoder(feats)
                detected, p_top, p_family = _detect_language(
                    feats, _LANG_FAMILY[language], encoder_outputs=encoder_outputs
                )
            except Exception as exc:  # noqa: BLE001
                log.debug("whisper language detection failed: %s", exc)
                detected, p_top, p_family = language, 0.0, 1.0
            # 只有「明确是别的语言」才丢：非母语口音的印地语常被判成 ur/mr 甚至别的，
            # 家族概率还有一些时照样按 hi 解。
            # 短句的语种检测很不稳：印地语「ताली बजाओ」常被判成 id/ms/es。
            # 3 秒以内仍按目标语解码，解码结果不是天城文再丢。
            # HI_ALLOW_EN 时英语放行，并按 en 转写，再交给 LLM（人设仍用天城文印地语答）。
            lang_mismatch = (
                detected not in _LANG_FAMILY[language]
                and detected not in _extra_langs(language)
                and p_top >= 0.6
                and p_family < 0.2
            )
            short_clip = wav.size < int(3.0 * 16000)
            if _should_drop_other_language(
                language, detected, p_top, p_family, short_clip=short_clip,
            ):
                log.info("whisper gate: %.1fs audio detected %s (%.2f, %s-family %.2f) -> drop",
                         wav.size / 16000.0, detected, p_top, language, p_family)
                return ""
            decode_lang = _decode_language(language, detected, p_top)
            if lang_mismatch:
                log.info("whisper gate: short %.1fs detected %s (%.2f), decode as %s",
                         wav.size / 16000.0, detected, p_top, decode_lang)
            elif decode_lang != language:
                log.info(
                    "whisper gate: %.1fs audio detected %s (%.2f), decode as %s",
                    wav.size / 16000.0, detected, p_top, decode_lang,
                )
        extra = {"encoder_outputs": encoder_outputs} if encoder_outputs is not None else {}
        extra.update(_prompt_kwargs(prompt))
        ids = _MODEL.generate(
            feats,
            language=decode_lang,
            task="transcribe",
            num_beams=1,
            do_sample=False,
            max_new_tokens=128,
            # 只给转写，不要时间戳；抑制静音幻听
            return_timestamps=False,
            no_repeat_ngram_size=4,
            **extra,
        )
    text = _clean(strip_prompt_leak(_PROCESSOR.batch_decode(ids, skip_special_tokens=True)[0].strip(), prompt))
    if language == "hi" and decode_lang == "en" and not text:
        log.info("whisper gate: en decode empty -> retry hi")
        decode_lang = "hi"
        with _GEN_LOCK, torch.inference_mode():
            ids = _MODEL.generate(
                feats,
                language="hi",
                task="transcribe",
                num_beams=1,
                do_sample=False,
                max_new_tokens=128,
                return_timestamps=False,
                no_repeat_ngram_size=4,
                **extra,
            )
        text = _clean(strip_prompt_leak(_PROCESSOR.batch_decode(ids, skip_special_tokens=True)[0].strip(), prompt))
    if language == "hi" and decode_lang == "hi" and text and not _has_devanagari(text):
        action = _hi_non_devanagari_action(text)
        if action == "retry_en":
            log.info("whisper gate: non-devanagari %r -> retry en", text[:40])
            decode_lang = "en"
            with _GEN_LOCK, torch.inference_mode():
                ids = _MODEL.generate(
                    feats,
                    language="en",
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=128,
                    return_timestamps=False,
                    no_repeat_ngram_size=4,
                    **extra,
                )
            text = _clean(strip_prompt_leak(_PROCESSOR.batch_decode(ids, skip_special_tokens=True)[0].strip(), prompt))
            if text and not _has_devanagari(text) and not _has_latin(text):
                log.info("whisper gate: non-devanagari %r -> drop", text[:40])
                text = ""
        else:
            log.info("whisper gate: non-devanagari %r -> drop", text[:40])
            text = ""
    core = text.strip("।.!?… ")
    if language == "hi" and (core in _HI_KEEP_SHORT or core.lower() in _HI_KEEP_SHORT):
        return text
    # 语种拿不准（噪声常判成 en 0.3–0.5）又只解出一个词：基本是幻听
    # 预览阶段的单词多半是半截幻听。已经提交的回合保留，否则「ताली」这类短指令会被丢掉。
    # 已放行并按 en 解的英语单词不要再按 hi 族概率丢掉。
    if (
        text
        and not keep_short
        and decode_lang == language
        and p_family < 0.5
        and len(text.split()) <= 1
    ):
        log.info("whisper gate: single word %r with %s-family %.2f -> drop", text, language, p_family)
        text = ""
    if (prompt or "").strip() and not text:
        log.info("whisper prompt empty -> retry bare")
        return _transcribe_sync(wav, language, keep_short=keep_short, prompt="")
    return text


_LANG_TOKEN_IDS: dict[int, str] = {}


def _detect_language(feats, family: set[str], *, encoder_outputs=None):
    """一步解码取语种分布：返回 (最可能语种, 其概率, 目标语族概率和)。"""
    import torch

    global _LANG_TOKEN_IDS
    tok = _PROCESSOR.tokenizer
    if not _LANG_TOKEN_IDS:
        lang_to_id = getattr(_MODEL.generation_config, "lang_to_id", None) or {}
        for t, i in lang_to_id.items():
            _LANG_TOKEN_IDS[int(i)] = t.strip("<|>")
        if not _LANG_TOKEN_IDS:
            raise RuntimeError("generation_config.lang_to_id missing")
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    enc = (
        encoder_outputs.last_hidden_state
        if encoder_outputs is not None
        else _MODEL.model.encoder(feats).last_hidden_state
    )
    dec_in = torch.tensor([[sot]], device=feats.device)
    logits = _MODEL(encoder_outputs=(enc,), decoder_input_ids=dec_in).logits[0, -1]
    ids = torch.tensor(list(_LANG_TOKEN_IDS.keys()), device=logits.device)
    probs = torch.softmax(logits[ids].float(), dim=-1)
    codes = list(_LANG_TOKEN_IDS.values())
    top = int(torch.argmax(probs))
    p_family = float(sum(probs[i] for i, c in enumerate(codes) if c in family))
    return codes[top], float(probs[top]), p_family


def _clean(text: str) -> str:
    # Whisper 在噪声上常吐出的固定幻听
    junk = ("Thank you.", "Thanks for watching", "सब्सक्राइब", "Subscribe", "धन्यवाद।", "[संगीत]", "[Music]")
    t = text.strip()
    if any(t.lower().startswith(j.lower()) and len(t) <= len(j) + 4 for j in junk):
        return ""
    # 幻听特征：大量重复短语，或一长串 1–2 个字的碎片（"इब इड़ इप इफ ..."）
    words = t.split()
    if len(words) >= 8 and len(set(words)) <= max(2, len(words) // 4):
        return ""
    visible_lengths = [
        sum(not unicodedata.category(char).startswith("M") for char in word)
        for word in words
    ]
    if len(words) >= 6 and sum(visible_lengths) / len(words) <= 2.2:
        return ""
    return t


def _rms(samples) -> float:
    n = len(samples)
    if n <= 0:
        return 0.0
    acc = 0.0
    for x in samples:
        acc += float(x) * float(x)
    return (acc / n) ** 0.5


class WhisperASR:
    def __init__(self, model: str, device: str, language: str = "hi"):
        load_model(model, device)
        self.language = language
        self._buf = np.zeros(0, dtype=np.float32)
        self._text = ""
        self._cache_len = -1
        self._cache_text = ""
        self._last_decode_at = 0.0
        self._lock = asyncio.Lock()
        self._turn_epoch = object()
        self._prompt = ""

    def set_bias(self, *, hotword: str = "", prompt: str = "") -> None:
        del hotword
        self._prompt = (prompt or "").strip()

    PREVIEW_MIN_GAP_SEC = 0.45
    # 停顿之后新进来的样本若只是静音，稿子不会变。端点预览直接用上次解码，
    # 不再把整段重跑一遍。有声音的尾巴仍会解码，避免吃掉最后一个词。
    ENDPOINT_SILENCE_RMS = 0.015

    @property
    def text(self) -> str:
        return self._text

    async def start(self) -> None:
        self._turn_epoch = object()
        self._buf = np.zeros(0, dtype=np.float32)
        self._text = ""
        self._cache_len = -1
        self._cache_text = ""
        self._last_decode_at = 0.0

    async def feed(self, frame: np.ndarray) -> str:
        self._buf = np.concatenate([self._buf, frame.astype(np.float32) / 32768.0])
        return ""

    async def _decode_all(
        self, *, final: bool, endpoint_epoch=None, min_gap: float | None = None,
        fresh_only: bool = False,
    ) -> str | None:
        async with self._lock:
            if endpoint_epoch is not None and endpoint_epoch is not self._turn_epoch:
                return ""
            n = len(self._buf)
            if n == self._cache_len:
                return self._cache_text
            if (
                endpoint_epoch is not None
                and self._cache_len > 0
                and self._cache_text
                and n > self._cache_len
                and _rms(self._buf[self._cache_len:]) < self.ENDPOINT_SILENCE_RMS
            ):
                tail_ms = (n - self._cache_len) / 16000 * 1000
                log.info("whisper endpoint reuse cache, silent tail %.0fms", tail_ms)
                return self._cache_text
            # 说话期间的滚动预览限频：Whisper 一次 ~200 ms，别让排队的 peek 越积越多
            gap = self.PREVIEW_MIN_GAP_SEC if min_gap is None else min_gap
            if not final and (time.monotonic() - self._last_decode_at) < gap:
                return None if fresh_only else self._cache_text
            t0 = time.monotonic()
            text = await asyncio.to_thread(
                _transcribe_sync, self._buf.copy(), self.language, prompt=self._prompt,
            )
            if endpoint_epoch is not None and endpoint_epoch is not self._turn_epoch:
                return ""  # 新回合已开始，旧端点结果不能写入新回合缓存。
            self._last_decode_at = time.monotonic()
            log.debug("whisper decode %.1fs audio in %.0f ms -> %r", n / 16000.0, (self._last_decode_at - t0) * 1000, text[:60])
            self._cache_len, self._cache_text = n, text
            if text:
                self._text = text  # 当 partial 用，前端能看到预览
            return text

    async def peek_final(self) -> str:
        return await self._decode_all(final=False) or ""

    async def peek_fresh(self, *, min_gap: float) -> str | None:
        """新的一次解码。限频没轮到时返回 None，避免把旧稿当成「又稳定了一次」。"""
        return await self._decode_all(final=False, min_gap=min_gap, fresh_only=True)

    async def peek_endpoint(self) -> str:
        """每次停顿的端点预览：绕过预览限频，同长度结果及推理锁仍共用。"""
        return await self._decode_all(final=True, endpoint_epoch=self._turn_epoch)

    async def finish(self) -> str:
        self._text = await self._decode_all(final=True)
        return self._text

    async def transcribe_pcm(self, pcm: np.ndarray) -> str:
        """识别调用方已经截下的整段 PCM，不读会被新回合清掉的内部缓冲。"""
        return await asyncio.to_thread(
            transcribe_offline, pcm, self.language, keep_short=True, prompt=self._prompt,
        )


def transcribe_offline(
    speech: np.ndarray, language: str = "hi", *, keep_short: bool = False, prompt: str = "",
) -> str:
    """整段（int16 或 float）→ 文本，给克隆参考音频等用。"""
    wav = np.asarray(speech).reshape(-1).astype(np.float32)
    if wav.size and float(np.max(np.abs(wav))) > 1.5:
        wav = wav / 32768.0
    return _transcribe_sync(wav, language, keep_short=keep_short, prompt=prompt)
