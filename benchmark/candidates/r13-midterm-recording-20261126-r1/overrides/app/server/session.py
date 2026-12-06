"""单个 WebSocket 会话的编排层：把 VAD / Smart Turn / 文本 EOT / OpenTurn / ASR / LLM / TTS 串起来。

数据流（对应架构图）:
    浏览器 16k PCM 80ms 帧
      → VAD(prob) ─┬→ OpenTurn.on_frame → 动作
      → ASR.feed  ─┘   ├ USER_SPEECH_START: 开新 ASR 流（含 pre-roll）
                       ├ REQUEST_EOT_CHECK: Smart Turn + 文本 EOT → 回填状态机
                       ├ SPECULATIVE: 中文在停顿定稿上先跑 LLM，并预合成首片（交卷前不播放）；印地语默认关
                       ├ COMMIT: 复用停顿定稿，否则再跑 ASR 二遍 → LLM → 句切分 → TTS → 下发音频
                       └ INTERRUPT: 取消 LLM/TTS，通知客户端清空播放
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from fastapi import WebSocket

from .asr.clip import first_speech_frame_index, pick_asr_text, trim_leading_silence
from .asr.context import build_asr_bias
from .config import Config, persona_style_speed, speaker_lock_threshold_for, turn_for_lang
from .llm.control import (
    NATURAL_ACTIONS,
    ReplyControl,
    explicit_action,
    fill_natural_action,
    settle_host_face,
    reply_holds_still,
    liveact_prompt,
    strip_control,
    tts_instruct,
)
from .turn.speaker_lock import FirstSpeakerLock
from .turn.state_machine import Action, OpenTurn, State
from .turn.text_eot import _heuristic_score, looks_incomplete
from .avatar.live import LiveActLease

log = logging.getLogger(__name__)

_INTERRUPT_MARK = "…（被打断）"
# 用户说了一段时间，并在停顿后继续说，才给一次轻微的倾听点头。
_LISTEN_CUE_MIN_SPEECH_MS = int(os.getenv("LIVEACT_LISTEN_CUE_MIN_SPEECH_MS", "1200") or 1200)
_SKIP_TTS = re.compile(
    r"^(…|\.\.\.)?（被打断）$|^\[interrupted\]$|^[\[【].*[\]】]\s*$"
    r"|^[。！？!?，,、；;：:।\s…\.]+$",
    re.I,
)
_SENT_END = re.compile(r"([。！？!?；;।\n]|(?<!\.)\.(?:\s|$))")  # । / 句末英文句点；不把 ... 当说完
# 软切分门槛必须够高：CosyVoice 前端自身按 ~60–80 token 切句且 comma_split=False。
# 以前在 len>=10 就按逗号切开，短片段 + stream=True 会吞尾字（听感上的「漏字」）。
_SOFT_END = re.compile(r"([，,、：:])")
_SOFT_MIN_CHARS = 40
_FORCE_MIN_CHARS = 72
# 首片段最短长度。CosyVoice3 合成 2~3 个字的片段不可靠：音色跑偏，偶发整段静音。
# 首包要抢，但不能拿这个换，逗号软切必须落在这个长度之后。
_FIRST_MIN_CHARS = 8


def repeated_phrase_end(text: str, *, min_repeats: int = 3, min_unit: int = 4) -> int | None:
    """尾部同一短语连说至少 min_repeats 次时，返回循环开始的位置。

    返回值之前的文字保留，循环本身全部丢掉。正常的「नहीं नहीं」只有两遍，不会被切。
    """
    if min_repeats < 2 or not text:
        return None
    start = max(0, len(text) - 240)
    window = text[start:]
    size = len(window)
    best: int | None = None
    for period in range(min_unit, size // min_repeats + 1):
        index = size - 1
        while index - period >= 0 and window[index] == window[index - period]:
            index -= 1
        # 比较失败的位置再往前一个周期，才是这段循环的真正开头。
        span_start = index + 1 - period
        if span_start < 0:
            continue
        copies = (size - span_start) // period
        if copies < min_repeats:
            continue
        unit = window[size - period:size]
        core = "".join(ch for ch in unit if not ch.isspace() and ch not in "，,。！？!?；;：:、।")
        if len(core) < min_unit:
            continue
        # 按结尾对齐会在最后一遍没写完时切进词里。循环从 span 开头算。
        cut = start + span_start
        if best is None or cut < best:
            best = cut
    return best


def _pcm_quiet(pcm: bytes, floor: float = 0.008) -> bool:
    if len(pcm) < 4:
        return True
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return True
    return float(np.sqrt(np.mean((x / 32768.0) ** 2))) < floor


def _first_cut(buf: str) -> int:
    """回复首个片段的切点。

    投机 TTS 和真实回复必须用同一套规则：切点不一致时两边文本不同，去重就失效，
    开头那半句会被念两遍。首片段允许在逗号处切（比整句先出声），后续片段仍按整句切。
    """
    m = _SENT_END.search(buf)
    if m is None:
        m = _SOFT_END.search(buf, _FIRST_MIN_CHARS)
    return m.end() if m else 0


_HI_PHRASE_MIN_CHARS = int(os.getenv("HI_FIRST_PHRASE_MIN_CHARS", "24"))
_HI_PHRASE_MIN_WORDS = int(os.getenv("HI_FIRST_PHRASE_MIN_WORDS", "6"))


def _chatterbox_first_cut(buf: str, *, phrase_stream: bool = False) -> int:
    """已去控制标签的首片文本；开启时只在足够长的自然短语后提前切一次。"""
    if not phrase_stream:
        m = _SENT_END.search(buf)
        return m.end() if m else 0
    # 分号在短语模式下也需要足够上下文；真正句末仍可直接结束短回复。
    hard_end = re.search(r"([。！？!?।\n]|(?<!\.)\.(?:\s|$))", buf)
    hard_cut = hard_end.end() if hard_end else 0
    for boundary in re.finditer(r"[，,；;]", buf):
        if hard_cut and boundary.end() >= hard_cut:
            break
        phrase = buf[:boundary.end()].strip()
        if len(phrase) >= _HI_PHRASE_MIN_CHARS and len(phrase.split()) >= _HI_PHRASE_MIN_WORDS:
            return boundary.end()
    # 逗号来得晚时，够长的词边界也可以先合成，不用等整句句号。
    if os.getenv("HI_PHRASE_WORD_CUT", "0").strip().lower() not in {"0", "false", "no", "off"}:
        word_cut = _complete_word_cut(buf, _HI_PHRASE_MIN_WORDS, _HI_PHRASE_MIN_CHARS)
        if word_cut and (not hard_cut or word_cut < hard_cut):
            return word_cut
    return hard_cut


_ZH_FIRST_COMMA_MIN = 3
_ZH_COMPACT = re.compile(r"[\s，,。.!！？?、；;：:]")


def _voxcpm_hard_cut(buf: str) -> int:
    if not strip_control(buf).strip():
        return 0
    m = _SENT_END.search(buf)
    if m and strip_control(buf[: m.end()]).strip():
        return m.end()
    return 0


def _voxcpm_comma_candidate(buf: str) -> tuple[int, str]:
    """首句逗号切点：够长、不像悬挂半句。语义分由调用方用 FireRed/启发式再卡。"""
    if not strip_control(buf).strip():
        return 0, ""
    hard = _SENT_END.search(buf)
    hard_at = hard.end() if hard else 0
    for boundary in re.finditer(r"[，,]", buf):
        if hard_at and boundary.end() >= hard_at:
            break
        raw = buf[: boundary.end()]
        core = strip_control(raw).strip().rstrip("，,、；; ")
        if len(_ZH_COMPACT.sub("", core)) < _ZH_FIRST_COMMA_MIN:
            continue
        if looks_incomplete(core):
            continue
        return boundary.end(), core
    return 0, ""


_ZH_FIRST_LEN = 8
# 印地语逗号后至少这么多词才交给 VoxCPM；「हाँ,」太短，等句号。
_HI_VOXCPM_COMMA_WORDS = 3


def _voxcpm_len_cut(buf: str) -> int:
    """还没有标点时，先把前 8 个字交给 TTS。后面的字接着合成，不在这里截断整句。"""
    if not strip_control(buf).strip():
        return 0
    compact = 0
    for i, ch in enumerate(buf):
        if _ZH_COMPACT.match(ch):
            continue
        compact += 1
        if compact < _ZH_FIRST_LEN:
            continue
        core = strip_control(buf[: i + 1]).strip()
        if len(_ZH_COMPACT.sub("", core)) < _ZH_FIRST_LEN or looks_incomplete(core):
            return 0
        return i + 1
    return 0


def _hi_comma_ready(core: str) -> bool:
    """印地语逗号片：完整词够数，且不是 तो/और 这种悬挂。"""
    spoken = (core or "").strip()
    if not spoken or looks_incomplete(spoken):
        return False
    words = [w.strip(".,!?।;:\"'“”") for w in spoken.split() if w.strip(".,!?।;:\"'“”")]
    return len(words) >= _HI_VOXCPM_COMMA_WORDS


def _hi_early_comma_safe(core: str) -> bool:
    """Keep a negated clause for its verb instead of synthesizing its prefix."""
    return core.split()[-1] not in {"नहीं", "नही", "ना"}


def _hi_early_comma_candidate(buf: str) -> tuple[int, str]:
    """Ignore the control parser's leading newline when finding a comma."""
    offset = len(buf) - len(buf.lstrip())
    cut, core = _voxcpm_comma_candidate(buf[offset:])
    return (cut + offset, core) if cut else (0, "")


def _hi_voxcpm_first_cut(
    buf: str, *, comma_eot: float | None = None, eot_threshold: float = 0.55,
    early_comma: bool = False,
) -> int:
    """印地语 VoxCPM 首片：।!? 立刻切；逗号要词够且语义分够。绝不按 8 个字切。"""
    if early_comma:
        cut, core = _hi_early_comma_candidate(buf)
        if cut and _hi_comma_ready(core) and _hi_early_comma_safe(core):
            return cut
    hard = _voxcpm_hard_cut(buf)
    if hard:
        return hard
    cut, core = _voxcpm_comma_candidate(buf)
    if not cut or not _hi_comma_ready(core):
        return 0
    score = _heuristic_score(core) if comma_eot is None else comma_eot
    return cut if score >= eot_threshold else 0


def _hi_voxcpm_shadow_cut(buf: str) -> tuple[int, str]:
    """Record an earlier Hindi phrase boundary without changing synthesis."""
    hard = _voxcpm_hard_cut(buf)
    if hard:
        return hard, "sentence"
    comma, core = _hi_early_comma_candidate(buf)
    if comma and _hi_comma_ready(core):
        return comma, "comma_without_eot"
    word = _complete_word_cut(buf, _HI_PHRASE_MIN_WORDS, _HI_PHRASE_MIN_CHARS)
    return (word, "word_boundary") if word else (0, "")


def _voxcpm_first_cut(buf: str, *, comma_eot: float | None = None, eot_threshold: float = 0.55) -> int:
    """中文 VoxCPM 首片：句号立刻切；逗号要语义分够；没有标点就先切 8 个字。"""
    hard = _voxcpm_hard_cut(buf)
    if hard:
        return hard
    cut, core = _voxcpm_comma_candidate(buf)
    if cut:
        score = _heuristic_score(core) if comma_eot is None else comma_eot
        return cut if score >= eot_threshold else 0
    return _voxcpm_len_cut(buf)


def _complete_word_cut(buf: str, words: int, chars: int) -> int:
    """第 N 个词已经写完（后面有空白）时的切点。不切在词中间。"""
    if words <= 0:
        return 0
    count = 0
    i = 0
    size = len(buf)
    while i < size:
        while i < size and buf[i].isspace():
            i += 1
        if i >= size:
            break
        while i < size and not buf[i].isspace():
            i += 1
        count += 1
        if count >= words and i < size and buf[i].isspace() and i >= chars:
            return i
    return 0


def _strip_spoken_prefix(sent: str, spoken: str) -> Optional[str]:
    """投机已经播过 spoken；若 sent 以它开头，返回还没播的剩余部分。

    切分规则万一又跑偏（比如 LLM 输出被重新分段），这里兜住重复朗读。
    """
    a, b = _norm(sent), _norm(spoken)
    if not b or not a.startswith(b):
        return None
    n = i = 0
    while i < len(sent) and n < len(b):
        if _norm(sent[i]):
            n += 1
        i += 1
    rest = sent[i:].lstrip("，,、：: ")
    if rest and _SKIP_TTS.match(rest):
        return ""
    return rest


_HISTORY_MAX_MESSAGES = 16
_REPEAT_COMPLAINT_RE = re.compile(
    r"(?:别老|老是|总是|一直|反复|重复|只会回|只会说|怎么会说|退化|"
    r"换一个.{0,10}(?:说|答|回|回复))"
)
_REPEAT_GUARD = (
    "上一轮或更早的助手回复可能出现了重复。本轮如果用户是在指出重复，"
    "必须用陈述句直接承认刚才回复重复；如果用户问是不是能力退化，要明确回答："
    "不是能力退化，是重复上下文把生成带偏。随后给出新的具体回答。"
    "不要反问，不要复述用户原句，也不要使用最近助手已经说过的短句。"
)
_HI_ASR_FIXES = (
    ("दूरदार जश्न", "जोरदार जश्न"),
    ("दूर दार जश्न", "जोरदार जश्न"),
    ("जानबूज कर", "जानबूझकर"),
    ("यहे गलत", "यह गलत"),
    ("बढ़ाई दो", "बधाई दो"),
    ("मुझे बढ़ाई", "मुझे बधाई"),
)


def _is_complete_reply(text: str) -> bool:
    spoken = strip_control(text or "").strip()
    return len(spoken) >= 4 and _SENT_END.search(spoken) is not None


def _keeps_turn(text: str) -> bool:
    """说过的回复即使没有句号，也要留在历史里，挡住上一问和下一句合并。"""
    spoken = strip_control(
        (text or "").replace(_INTERRUPT_MARK, "").replace("（被打断）", "")
    ).strip()
    return len(spoken) >= 4


_HI_FILLER = {
    "पर", "को", "का", "की", "के", "में", "से", "ने", "और", "तो", "भी", "ही",
    "यह", "वो", "वह", "ना", "नहीं", "है", "हैं", "था", "थी", "थे", "अ", "ए",
    "उम्", "हम्म", "हां", "हाँ", "एक",
}
_HI_TURN_ACK = {
    "हाँ", "हां", "जी", "नमस्ते", "नमस्कार", "ठीक", "ठीक है", "अच्छा",
    "धन्यवाद", "शुक्रिया",
}
_EN_TURN_ACK = {
    "yes", "yeah", "yep", "ok", "okay", "hello", "hi", "hey",
    "thanks", "thank you", "take care", "huh",
}


def _is_asr_fragment(text: str, lang: str | None) -> bool:
    """空识别或印地语虚词半截才丢掉。中文单字接话（是、好、嗯）要发出去。"""
    spoken = (text or "").strip()
    if not spoken:
        return True
    if (lang or "").lower() != "hi":
        return False
    core = spoken.strip("।.!?… ")
    if core in _HI_TURN_ACK or core.lower() in _HI_TURN_ACK:
        return False
    if spoken.lower().strip(".!?… ") in _EN_TURN_ACK:
        return False
    if _SENT_END.search(spoken):
        return False
    words = [w.strip(".,!?।;:\"'“”") for w in spoken.split()]
    words = [w for w in words if w]
    if not words:
        return True
    if len(words) == 1 and len(words[0]) >= 4:
        return False
    return all(w in _HI_FILLER for w in words) or (
        len(words) == 1 and len(words[0]) < 4
    )


def _repair_user_text(text: str, lang: str | None) -> str:
    if (lang or "").lower() != "hi":
        return text
    out = text
    for src, dst in _HI_ASR_FIXES:
        out = out.replace(src, dst)
    return out


def _clean_history(messages: list[dict]) -> list[dict]:
    """送给 LLM 的历史：去打断残句、合并未回复的连续用户句、去掉复读。"""
    out: list[dict] = []
    for m in messages:
        role = m.get("role") or ""
        content = m.get("content") or ""
        if role == "assistant":
            content = strip_control(
                content.replace(_INTERRUPT_MARK, "").replace("（被打断）", "")
            ).strip()
        else:
            content = content.strip()
        if not content:
            continue
        if role == "system":
            out.append({"role": "system", "content": content})
            continue
        if out and out[-1].get("role") == role:
            prev = out[-1]["content"]
            if _norm(prev) == _norm(content):
                continue
            if role == "user":
                if _norm(content) and _norm(content) in _norm(prev):
                    continue
                out[-1] = {"role": "user", "content": f"{prev}\n{content}"}
                continue
            if _keeps_turn(content):
                out[-1] = {"role": "assistant", "content": content}
            continue
        if role == "assistant" and not _keeps_turn(content):
            continue
        out.append({"role": role, "content": content})
    if out and out[-1].get("role") == "assistant" and not _keeps_turn(out[-1]["content"]):
        out.pop()
    # 同一句助手回复出现多次时，只留最后一次。更早的副本会把贪心解码锁在原句上，
    # 但全部删掉会让前后问题粘成一条，下一轮就不再对应当前这句话。
    assistant_counts = Counter(
        _norm(m["content"]) for m in out if m["role"] == "assistant"
    )
    repeated = {k for k, n in assistant_counts.items() if k and n >= 2}
    if repeated:
        kept: set[str] = set()
        trimmed: list[dict] = []
        for m in reversed(out):
            if m["role"] == "assistant" and _norm(m["content"]) in repeated:
                key = _norm(m["content"])
                if key in kept:
                    continue
                kept.add(key)
            trimmed.append(m)
        out = list(reversed(trimmed))
        merged: list[dict] = []
        for m in out:
            if (
                merged
                and m["role"] == "user"
                and merged[-1].get("role") == "user"
            ):
                merged[-1] = {
                    "role": "user",
                    "content": f"{merged[-1]['content']}\n{m['content']}",
                }
            else:
                merged.append(m)
        out = merged
    system = [m for m in out if m["role"] == "system"][:1]
    rest = [m for m in out if m["role"] != "system"]
    if len(rest) > _HISTORY_MAX_MESSAGES:
        rest = rest[-_HISTORY_MAX_MESSAGES:]
        if rest and rest[0]["role"] == "assistant":
            rest = rest[1:]
    return system + rest


def _norm(s: str) -> str:
    return re.sub(r"[\s，,。.！!？?、；;：:।]", "", s)


class FragmentCache:
    """完整合成的文本片段 → PCM 缓存。

    投机 LLM 用的是 ASR 未定稿的文本，整句转写常常对不上；但回复的**第一个片段**
    （"好的，" "谢谢夸奖，"）复用率很高。把每次投机合成出来的片段音频留下，
    真实回复的首片段一旦文字相同就能零延迟出声——文本仍由真实 LLM 决定，只复用音频。
    """

    def __init__(self, max_items: int = 64):
        self.max_items = max_items
        self._d: "OrderedDict[str, list[bytes]]" = OrderedDict()

    @staticmethod
    def key(text: str) -> str:
        # 标点会改变停顿和语气，不能与 ASR 投机比对一样把它删除。
        # 只统一空白，保留词边界、原文字与标点。
        return " ".join((text or "").split())

    @staticmethod
    def _usable(chunks: list[bytes]) -> bool:
        """坏合成（内部 LLM 提前 EOS 出来的静音）不能进缓存，否则会被一直复用。"""
        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
        if pcm.size < 2400:  # < 0.1s @24k
            return False
        return float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768) ** 2))) >= 0.01

    def _full_key(self, text: str, spk: str = "", emo: str = "") -> str:
        return f"{spk or ''}::{emo or 'calm'}::{self.key(text)}"

    def put(self, text: str, chunks: list[bytes], spk: str = "", emo: str = ""):
        chunks = [chunk for chunk in chunks if len(chunk) >= 2]
        if not text or not chunks:
            return
        k = self._full_key(text, spk, emo)
        if k.endswith("::"):
            return
        if not self._usable(chunks):
            log.warning("fragment not cached (silent/too short): %r", text[:20])
            return
        self._d[k] = list(chunks)
        self._d.move_to_end(k)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    def get(self, text: str, spk: str = "", emo: str = "") -> Optional[list[bytes]]:
        k = self._full_key(text, spk, emo)
        if k.endswith("::"):
            return None
        chunks = self._d.get(k)
        if not chunks or not any(len(chunk) >= 2 for chunk in chunks):
            self._d.pop(k, None)
            return None
        if chunks is not None:
            self._d.move_to_end(k)
        return chunks

    def drop_text(self, text: str) -> None:
        """丢掉这段文字的全部缓存。停顿被推翻后的合成不能再被下一句拿去拼接。"""
        key = self.key(text)
        if not key:
            return
        suffix = f"::{key}"
        for k in [item for item in self._d if item.endswith(suffix)]:
            self._d.pop(k, None)


def stable_reply_decision(
    previous: str,
    text: str,
    eot: float | None,
    *,
    endpoint: bool,
    eot_threshold: float,
) -> str:
    """印地语提前回复该走到哪一步。

    返回 ``tts``：出现句末标点，或用户已经停顿，可以合成。
    返回空字符串：继续听。

    不在每个 40ms 残句上开工。残句在提交时对不上，合成还会占住声卡。
    """
    del previous, eot, eot_threshold
    spoken = (text or "").strip()
    if _is_asr_fragment(spoken, "hi"):
        return ""
    # 说话过程中只在出现句末标点时开工。同一稿等第二次再合成会把首包往后推，
    # 实测 first_chunk 中位数从 1775ms 退到 1907ms。
    if endpoint or _SENT_END.search(spoken) is not None:
        return "tts"
    return ""


def _one_edit_apart(a: str, b: str) -> bool:
    """差一个字：流式把「你在干嘛」听成「你干嘛」，或把「刷」听成「搜」。

    两字及更短的不放行，「你对」和「你是」不能当成同一句。
    """
    if len(a) < 3 or len(b) < 3 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    skipped = False
    i = 0
    for ch in b:
        if i < len(a) and a[i] == ch:
            i += 1
        elif skipped:
            return False
        else:
            skipped = True
    return i == len(a)


def _spec_matches(spec_text: str, final_text: str) -> bool:
    """投机转写与最终转写是否等价。容忍流式冲刷偶发的末字重复（'哟' vs '哟哟'，两个方向都有）。"""
    a, b = _norm(spec_text), _norm(final_text)
    if a == b:
        return True
    if b and a == b + b[-1]:
        return True
    if bool(a) and b == a + a[-1]:
        return True
    if _one_edit_apart(a, b):
        return True
    # 长句里离线识别常补一两个字（「希你」→「希望你」）。回复几乎一样，
    # 丢掉已经合成的声音会让口型再等一整段。短句不放宽，避免「你这里」对上「你是你」。
    return len(a) >= 12 and len(b) >= 12 and _edit_distance_at_most(a, b, 2) <= 2


def _edit_distance_at_most(a: str, b: str, limit: int) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        row_min = cur[0]
        for j, cb in enumerate(b, 1):
            best = min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb))
            cur.append(best)
            if best < row_min:
                row_min = best
        if row_min > limit:
            return limit + 1
        prev = cur
    return prev[-1]


@dataclass
class Components:
    vad_factory: Any
    asr_factory: Any
    llm: Any
    tts: Any
    asr_final: Any = None   # COMMIT 后整段重认的离线 ASR：callable(int16 audio) -> str
    smart_turn: Any = None
    text_eot: Any = None
    frag_cache: Any = None   # 进程级共享的首片段音频缓存（见 FragmentCache）
    avatar: Any = None
    liveact_lease: LiveActLease = field(default_factory=LiveActLease)
    avatar_live: Any = None  # process-level AvatarLive; survives browser refresh
    # 额外语言档：lang -> LangBundle；会话按 ?lang= 选用，其余组件共享
    langs: dict = field(default_factory=dict)
    base: Any = None         # 会话级视图指回进程级 Components（avatar_live 要写回去）
    speaker_embedder: Any = None


@dataclass
class LangBundle:
    """一个语言档独有的部分：ASR / TTS / 文本判停 / 片段缓存 / 模型配置（人设、音色）。"""
    lang: str
    models: Any
    asr_factory: Any
    tts: Any
    text_eot: Any = None
    frag_cache: Any = None
    asr_final: Any = None    # 第二遍离线识别；印地语 Whisper 已是整段识别，不需要


@dataclass
class FirstCutTrace:
    attempt_id: str
    turn_seq: int
    shadow_at: float = 0.0
    actual_at: float = 0.0
    shadow_kind: str = ""


@dataclass
class SpecRun:
    """投机 LLM（+ 可选首句 TTS）运行：边生成边缓存，COMMIT 时若转写一致可直接复用。"""
    prompt_text: str
    started_at: float = 0.0
    deltas: list[str] = field(default_factory=list)
    done: bool = False
    error: Optional[BaseException] = None
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: Optional[asyncio.Task] = None
    first_token_at: float = 0.0
    # 投机 TTS：首句 PCM（int16 bytes）缓存，COMMIT 命中后可立刻下发
    first_sent: str = ""
    sent_at: float = 0.0
    tts_requested_at: float = 0.0
    pcm_chunks: list[bytes] = field(default_factory=list)
    pcm_sr: int = 24000
    first_pcm_at: float = 0.0
    tts_task: Optional[asyncio.Task] = None
    tts_starter: Any = None      # 延迟启动首片段合成（用户停下后再开，避免抢 GPU）
    tts_done: bool = False
    tts_complete: bool = False   # 首片段完整合成（未被取消），音频可入缓存复用
    abandoned: bool = False      # 用户接着说，这次停顿的合成作废
    tts_error: Optional[BaseException] = None
    pcm_cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    ctrl: Optional[ReplyControl] = None
    first_cut_trace: Optional[FirstCutTrace] = None

    async def iter(self):
        i = 0
        while True:
            async with self.cond:
                while i >= len(self.deltas) and not self.done:
                    await self.cond.wait()
                if i < len(self.deltas):
                    d = self.deltas[i]
                    i += 1
                else:
                    if self.error:
                        raise self.error
                    return
            yield d

    async def iter_first_pcm(self):
        """流式产出已投机合成的首句 PCM；若尚未开始则立即返回。"""
        i = 0
        while True:
            async with self.pcm_cond:
                while i >= len(self.pcm_chunks) and not self.tts_done:
                    await self.pcm_cond.wait()
                if i < len(self.pcm_chunks):
                    c = self.pcm_chunks[i]
                    i += 1
                else:
                    if self.tts_error:
                        raise self.tts_error
                    return
            yield c


async def wait_for_claimed_audio(spec, flush_task, delivered, *, first_timeout=2.5, drain_timeout=8.0):
    """Give a matched, issued TTS request its own bounded first-packet window.

    The language model and acoustic model have different start times. A slow
    first sentence must not consume most of the acoustic request's allowance.
    The original consumer owns the PCM throughout, including during a barge-in.
    """
    start = time.monotonic()
    ready, _ = await asyncio.wait({flush_task}, timeout=first_timeout)
    if not ready and not delivered() and not spec.first_pcm_at:
        issued = spec.tts_requested_at
        if (issued and not spec.abandoned and spec.tts_task is not None
                and not spec.tts_task.done()):
            deadline = min(start + 2 * first_timeout, issued + first_timeout)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                log.info("claimed acoustic request still in flight: giving the original request %.0f ms", remaining * 1000)
                ready, _ = await asyncio.wait({flush_task}, timeout=remaining)
    if not ready and (delivered() or spec.first_pcm_at):
        ready, _ = await asyncio.wait({flush_task}, timeout=drain_timeout)
    if not ready:
        raise asyncio.TimeoutError()
    return flush_task.result()


@dataclass
class TurnMetrics:
    turn_seq: int = 0
    t_speech_end: float = 0.0
    t_commit: float = 0.0
    t_asr_final: float = 0.0
    t_llm_first: float = 0.0
    t_first_sentence: float = 0.0   # first valid fragment enqueued by produce
    t_tts_request: float = 0.0      # first live TTS request before any PCM
    t_tts_response_first_pcm: float = 0.0  # nonempty PCM from that same request
    t_tts_first: float = 0.0
    t_avatar_first_frame: float = 0.0  # stage-0 1-latent JPEG
    t_avatar_first_latent: float = 0.0  # first DiT+VAE chunk after this turn began
    first_latent_elapsed_ms: Optional[float] = None  # LiveAct stage-0 chunk only
    t_avatar_first_chunk: float = 0.0  # first chunk covering this turn's speech
    t_avatar_play: float = 0.0         # lips + audio start together
    client_play_wait_ms: Optional[float] = None  # 客户端收到开播信号后，等口型缓冲才出声
    ttff_ms: Optional[float] = None    # LiveAct server_ttff_ms, from run start
    speculative_hit: bool = False
    # 投机链路细分：定位「说完→出声」里到底谁在花时间
    t_spec_start: float = 0.0
    t_spec_llm_first: float = 0.0
    t_spec_sent: float = 0.0        # 投机 LLM 吐出可合成的首个片段
    t_spec_tts_request: float = 0.0
    t_spec_pcm: float = 0.0         # 投机 TTS 首块 PCM 就绪
    audio_source: str = ""          # spec_pcm / frag_cache / live
    first_sentence_source: str = ""  # live / frag_cache / spec_pcm / pending_frag
    t_first_cut_shadow: float = 0.0
    t_first_cut_actual: float = 0.0
    first_cut_shadow_kind: str = ""

    def mark_first_frame(self, t: float | None = None) -> None:
        when = t or time.monotonic()
        # A persistent AvatarLive object still carries timestamps from the
        # parked/previous run while a fresh per-turn run is being created.
        # Never let those stale values occupy this turn's one-shot fields.
        if self.t_speech_end and when < self.t_speech_end:
            return
        if not self.t_avatar_first_frame:
            self.t_avatar_first_frame = when

    def mark_first_latent(self, t: float | None = None) -> None:
        when = t or time.monotonic()
        if self.t_speech_end and when < self.t_speech_end:
            return
        if not self.t_avatar_first_latent:
            self.t_avatar_first_latent = when

    def mark_first_chunk(self, t: float | None = None) -> None:
        when = t or time.monotonic()
        if self.t_speech_end and when < self.t_speech_end:
            return
        if not self.t_avatar_first_chunk:
            self.t_avatar_first_chunk = when
        self.mark_first_latent(self.t_avatar_first_chunk)

    def mark_play(self, t: float | None = None) -> None:
        now = t or time.monotonic()
        if self.t_speech_end and now < self.t_speech_end:
            return
        if not self.t_avatar_play:
            self.t_avatar_play = now
        self.mark_first_chunk(now)

    def to_dict(self) -> dict:
        def ms(a, b):
            return int((b - a) * 1000) if a and b and b >= a else None

        return {
            "turn_seq": self.turn_seq,
            "first_cut_shadow_kind": self.first_cut_shadow_kind or None,
            "first_cut_shadow_lead_ms": ms(self.t_first_cut_shadow, self.t_first_cut_actual),
            "speech_end_to_commit_ms": ms(self.t_speech_end, self.t_commit),
            "commit_to_asr_final_ms": ms(self.t_commit, self.t_asr_final),
            "commit_to_llm_first_ms": ms(self.t_commit, self.t_llm_first),
            "commit_to_first_sentence_ms": ms(self.t_commit, self.t_first_sentence),
            "llm_first_to_first_sentence_ms": ms(self.t_llm_first, self.t_first_sentence),
            "first_sentence_to_tts_request_ms": (
                ms(self.t_first_sentence, self.t_tts_request)
                if self.first_sentence_source == "live" else None
            ),
            "tts_request_to_first_pcm_ms": (
                ms(self.t_tts_request, self.t_tts_response_first_pcm)
                if self.first_sentence_source == "live" else None
            ),
            "first_sentence_source": self.first_sentence_source,
            "commit_to_first_audio_ms": ms(self.t_commit, self.t_tts_first),
            "speech_end_to_first_audio_ms": ms(self.t_speech_end, self.t_tts_first),
            "ttff_ms": int(round(self.ttff_ms)) if self.ttff_ms is not None else None,
            "first_frame_ms": ms(self.t_speech_end, self.t_avatar_first_frame),
            "first_latent_ms": (
                int(round(self.first_latent_elapsed_ms))
                if self.first_latent_elapsed_ms is not None else None
            ),
            "first_chunk_ms": ms(self.t_speech_end, self.t_avatar_first_chunk),
            "commit_to_first_chunk_ms": ms(self.t_commit, self.t_avatar_first_chunk),
            "liveact_ms": ms(self.t_tts_first, self.t_avatar_first_chunk),
            # 客户端已经拿到口型块，还要等本地缓冲才真正出声/动嘴。这段在
            # 服务器侧看不到，只有浏览器回报才知道。
            "client_play_wait_ms": (
                int(round(self.client_play_wait_ms))
                if self.client_play_wait_ms is not None else None
            ),
            "speech_end_to_lip_play_ms": (
                ms(self.t_speech_end, self.t_avatar_first_chunk) + int(round(self.client_play_wait_ms))
                if self.client_play_wait_ms is not None
                and ms(self.t_speech_end, self.t_avatar_first_chunk) is not None else None
            ),
            "speculative_hit": self.speculative_hit,
            "audio_source": self.audio_source,
            "spec_start_to_llm_first_ms": ms(self.t_spec_start, self.t_spec_llm_first),
            "spec_llm_first_to_sent_ms": ms(self.t_spec_llm_first, self.t_spec_sent),
            "spec_sent_to_pcm_ms": ms(self.t_spec_sent, self.t_spec_pcm),
            "spec_request_to_pcm_ms": ms(self.t_spec_tts_request, self.t_spec_pcm),
            "speech_end_to_spec_start_ms": ms(self.t_speech_end, self.t_spec_start),
        }


class Session:
    # 640ms 预滚：VAD 在嘈杂/远场下起始判定偏晚，400ms 会把首字吞掉（离线重认也救不回来）。
    PREROLL_FRAMES = 8

    def __init__(self, ws: WebSocket, cfg: Config, comps: Components, sid: str, lang: Optional[str] = None):
        self.ws = ws
        self.lang = (lang or cfg.models.lang or "zh").lower()
        bundle = comps.langs.get(self.lang) if self.lang != cfg.models.lang else None
        if bundle is not None:
            # 会话级视图：换掉 ASR/TTS/判停/人设，其它（LLM、数字人、租约）指向同一批对象
            cfg = dataclasses.replace(cfg, models=bundle.models)
            comps = dataclasses.replace(
                comps,
                asr_factory=bundle.asr_factory,
                asr_final=bundle.asr_final,
                tts=bundle.tts,
                text_eot=bundle.text_eot,
                frag_cache=bundle.frag_cache or comps.frag_cache,
                base=comps,
            )
        cfg = dataclasses.replace(cfg, turn=turn_for_lang(cfg.turn, self.lang))
        self.cfg = cfg
        self.comps = comps
        self.sid = sid
        self.turn = OpenTurn(cfg.turn, cfg.audio.frame_ms)
        self.vad = comps.vad_factory()
        self.asr = comps.asr_factory()
        self.spk_gate = FirstSpeakerLock(
            comps.speaker_embedder,
            threshold=speaker_lock_threshold_for(cfg.models, self.lang),
            min_lock_sec=cfg.models.speaker_lock_min_sec,
            sample_rate=cfg.audio.sample_rate,
            frame_ms=cfg.audio.frame_ms,
        )
        self._spk_ignore_at = 0.0
        self.history: list[dict] = [{"role": "system", "content": cfg.models.system_prompt}]

        self._preroll: list[np.ndarray] = []
        self._turn_audio: list[np.ndarray] = []
        self._collecting = False
        self._last_speech_at = 0.0
        self._frame_i = 0
        self._turn_seq = 0
        self._first_cut_attempt_seq = 0

        self._eot_task: Optional[asyncio.Task] = None
        self._preview_lock = asyncio.Lock()
        self._preview: tuple[int, str] = (-1, "")   # (frame_i, 预览文本) 缓存，同一帧内 EOT 与投机共用
        self._spec: Optional[SpecRun] = None
        # 片段缓存跨会话共享：开场词（"好的，" "嗯，"）在任何一次对话里合成过，
        # 之后所有人都能零延迟复用
        self._frag_cache: FragmentCache = comps.frag_cache or FragmentCache()
        self._spec_started_at = 0.0
        self._spec_text = ""
        self._last_rolling_check = 0.0
        self._spec_start_lock = asyncio.Lock()
        self._hi_refresh_spec_on_eot = os.getenv(
            "HI_REFRESH_SPEC_ON_EOT", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._hi_early_endpoint_preview = os.getenv(
            "HI_EARLY_ENDPOINT_PREVIEW", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._endpoint_preview_key = None
        self._hi_tts_phrase_stream = os.getenv(
            "HI_TTS_PHRASE_STREAM", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._hi_voxcpm_shadow = os.getenv(
            "HI_VOXCPM_FIRST_CUT_SHADOW", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._hi_voxcpm_early_comma = os.getenv(
            "HI_VOXCPM_EARLY_COMMA", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        # 停顿的端点预览一出来就开首片段合成，和判停、定稿并行。
        self._hi_armed_spec_tts = os.getenv(
            "HI_ARMED_SPEC_TTS", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        # 端点预览之后没有新语音时，COMMIT 直接沿用它，不再整段重解一次 Whisper。
        self._hi_reuse_endpoint_text = os.getenv(
            "HI_REUSE_ENDPOINT_TRANSCRIPT", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        # 稿子连续两次一样、或已经停顿时，提前把回复算好。不是 40ms 滚动投机。
        self._hi_stable_reply = os.getenv(
            "HI_STABLE_REPLY", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._stable_prev_text = ""
        self._last_stable_check = 0.0
        self._endpoint_text: Optional[tuple[TurnMetrics, float, asyncio.Future]] = None
        self._zh_endpoint_task: Optional[asyncio.Task] = None
        self._spec_tts_inflight = False
        self._pending_frag: Optional[SpecRun] = None
        self._last_text_eot = 0.0
        self._reply_task: Optional[asyncio.Task] = None
        self._avatar_task: Optional[asyncio.Task] = None
        self._avatar_run_id: Optional[str] = None
        self._avatar_play_ready: Optional[asyncio.Event] = None
        self._avatar_live = None  # AvatarLive when persistent push mode is on
        self._bot_done_timer: Optional[asyncio.Task] = None
        self._audio_sent_sec = 0.0
        self._playback_seq = 0
        self._open_playback_id = 0
        self._speak_started_at = 0.0
        self._send_lock = asyncio.Lock()
        self.metrics = TurnMetrics()
        self._closed = False
        self._defer_translations = os.getenv(
            "TRANSLATION_DEFER_UNTIL_REPLY_DONE", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._translation_pending: list[tuple[str, str, str]] = []
        self._translation_tasks: set[asyncio.Task] = set()
        self._translation_epoch = 0
        self._reuse_all_fragments = os.getenv(
            "TTS_REUSE_ALL_FRAGMENTS", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self.last_activity = time.monotonic()
        self.spk_id = cfg.models.tts_default_spk
        self._tts_instruct = tts_instruct("calm", cfg.models.persona_style, self.lang)
        self._tts_emo = "calm"
        self._applied_act: Optional[str] = None
        self._last_natural_act: Optional[str] = None
        self._listen_nudged = False
        self._listen_cue_task: Optional[asyncio.Task] = None
        self._listen_reset_task: Optional[asyncio.Task] = None
        self._bc_pcm: Optional[list[bytes]] = None
        self._bc_played_turn = False
        self._bc_task: Optional[asyncio.Task] = None

    def _style_emo(self, emo: str | None = None) -> str:
        style = f"{self.cfg.models.persona_style}:{emo or self._tts_emo}"
        # 旧缓存是按逗号切开、句尾还带着底噪的片段，不能再拼进新的整句。
        if self.cfg.models.tts_impl == "voxcpm":
            style += ":edge2"
        return style

    def _reply_messages(self, user_text: str) -> list[dict]:
        '''为当前回复构造上下文，并隔离明确的复读投诉。'''
        history = list(self.history)
        if not history or history[-1].get("role") != "user" or _norm(
            history[-1].get("content") or ""
        ) != _norm(user_text):
            history.append({"role": "user", "content": user_text})
        messages = _clean_history(history)
        if _REPEAT_COMPLAINT_RE.search(user_text or ""):
            system = messages[0] if messages and messages[0].get("role") == "system" else {
                "role": "system",
                "content": self.cfg.models.system_prompt,
            }
            return [
                {"role": "system", "content": f"{system['content']}\n{_REPEAT_GUARD}"},
                {"role": "user", "content": user_text},
            ]
        return messages

    def _tts(
        self,
        text: str,
        preempt: bool = False,
        instruct: Optional[str] = None,
        emotion: Optional[str] = None,
    ):
        text = strip_control(text or "").strip()
        if not text or _SKIP_TTS.match(text):
            async def _empty():
                if False:
                    yield b""
            return _empty()
        # CosyVoice instruct2 会把「请用xx语气说」或英文角色句念出来，中文只走克隆音色。
        if self.cfg.models.tts_impl == "cosyvoice":
            ins = ""
        else:
            ins = self._tts_instruct if instruct is None else instruct
        speed = persona_style_speed(self.cfg.models.persona_style, self.lang)
        return self.comps.tts.synth(
            text,
            preempt=preempt,
            spk_id=self.spk_id,
            instruct=ins or None,
            emotion=emotion or self._tts_emo,
            speed=speed,
        )

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def _heard_transcript(self, metrics, text, *, final=False):
        callback = getattr(self, "_observe_hand_transcript", None)
        if callback is not None and metrics is self.metrics and not self._closed:
            callback(metrics.turn_seq, text, final=final)

    # ------------------------------------------------------------------ io
    async def send_json(self, obj: dict):
        if self._closed:
            return
        async with self._send_lock:
            if self._closed:
                return
            try:
                await self.ws.send_text(json.dumps(obj, ensure_ascii=False))
            except Exception:  # noqa: BLE001
                self._closed = True

    async def send_bytes(self, data: bytes):
        if self._closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_bytes(data)
            except Exception:  # noqa: BLE001
                self._closed = True

    def _metrics_payload(self) -> dict:
        """Refresh LiveAct timestamps from the persistent run, then serialize."""
        live = self._avatar_live
        if live is not None:
            if live.ttff_ms is not None:
                self.metrics.ttff_ms = live.ttff_ms
            if live.t_first_frame:
                self.metrics.mark_first_frame(live.t_first_frame)
            turn = live.turn
            if turn is not None:
                if turn.first_latent_at:
                    self.metrics.mark_first_latent(turn.first_latent_at)
                if turn.first_chunk_at:
                    self.metrics.mark_first_chunk(turn.first_chunk_at)
        return self.metrics.to_dict()

    async def hello(self):
        await self.send_json(
            {
                "type": "hello",
                "sid": self.sid,
                "in_sample_rate": self.cfg.audio.sample_rate,
                "frame_samples": self.cfg.audio.frame_samples,
                "tts_sample_rate": getattr(self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate),
                "components": {
                    "vad": type(self.vad).__name__,
                    "asr": type(self.asr).__name__,
                    "llm": type(self.comps.llm).__name__,
                    "tts": type(self.comps.tts).__name__,
                    "smart_turn": type(self.comps.smart_turn).__name__ if self.comps.smart_turn else None,
                    "text_eot": type(self.comps.text_eot).__name__ if self.comps.text_eot else None,
                    "avatar": type(self.comps.avatar).__name__ if self.comps.avatar else None,
                    "speaker_lock": "CAM++ 200k zh-en" if self.spk_gate.enabled else None,
                },
                "speaker_lock": self.spk_gate.enabled,
                "speaker_lock_threshold": self.spk_gate.threshold,
                "speaker_lock_thresholds": {
                    "zh": self.cfg.models.speaker_lock_threshold_zh,
                    "en": self.cfg.models.speaker_lock_threshold_en,
                    "hi": self.cfg.models.speaker_lock_threshold_hi,
                },
                "turn_cfg": self.cfg.turn.__dict__,
                "client": self.cfg.client.__dict__,
                "voice": {"spk_id": self.spk_id},
            }
        )
        live = self._live_avatar()
        if live is not None:
            # Pre-roll now, while the user is still talking, so the first
            # reply lands on a warm generator.
            asyncio.create_task(self._start_live_avatar(live))

    def _owns_live(self, live) -> bool:
        return live is not None and live.sid == self.sid and not live._closed

    # --------------------------------------------------------- translation
    _TRANSLATE_PROMPT = {
        "hi": (
            "你是翻译。把用户给出的印地语原文翻成简洁、自然的中文。只输出译文，"
            "不要解释、不要拼音、不要加引号。原文若含标记或乱码，忽略它们。"
            "这是和一个会做手势的数字人的对话，固定译法："
            "ताली बजाना=鼓掌，दिल बनाना=比心，हाथ हिलाना=挥手，सिर हिलाना=点头/摇头，"
            "अंगूठा दिखाना=点赞，झुकना=鞠躬，आँख मारना=眨眼，सैल्यूट=敬礼。"
        ),
    }

    def _translate_later(self, role: str, text: str) -> None:
        """先记下字幕，主回复完成后再使用同一块 GPU 上的 LLM。"""
        prompt = self._TRANSLATE_PROMPT.get(self.lang)
        text = (text or "").strip()
        if not prompt or not text or self._closed:
            return
        if self._defer_translations:
            self._translation_pending.append((role, text, prompt))
        else:
            # A/B 对照保留原来的立即翻译时机，但仍清理被打断的请求。
            self._track_translation(asyncio.create_task(
                self._translate_and_send(role, text, prompt, self._translation_epoch)
            ))

    def _track_translation(self, task: asyncio.Task) -> None:
        self._translation_tasks.add(task)
        task.add_done_callback(self._translation_tasks.discard)

    def _flush_translations(self) -> None:
        if self._closed or not self._translation_pending:
            return
        if any(not task.done() for task in self._translation_tasks):
            return
        epoch = self._translation_epoch

        async def worker() -> None:
            while self._translation_pending and not self._closed and epoch == self._translation_epoch:
                role, text, prompt = self._translation_pending.pop(0)
                await self._translate_and_send(role, text, prompt, epoch)

        self._track_translation(asyncio.create_task(worker()))

    def _cancel_translations(self) -> None:
        # 同步清空，不能在文本提交和创建回复任务之间让旧字幕插队。
        self._translation_epoch += 1
        self._translation_pending.clear()
        for task in tuple(self._translation_tasks):
            if not task.done():
                task.cancel()
        self._translation_tasks.clear()

    async def _translate_and_send(self, role: str, text: str, prompt: str, epoch: int) -> None:
        t0 = time.monotonic()
        try:
            parts: list[str] = []
            async for d in self.comps.llm.stream(
                [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
            ):
                parts.append(d)
            zh = strip_control("".join(parts)).strip().strip('"“”')
        except Exception as exc:  # noqa: BLE001
            log.debug("[%s] translate failed: %s", self.sid, exc)
            return
        if not zh or self._closed or epoch != self._translation_epoch:
            return
        await self.send_json({"type": "translation", "role": role, "src": text, "text": zh,
                              "ms": int((time.monotonic() - t0) * 1000)})

    def _live_avatar(self):
        """Return the process-level parked avatar (creating it lazily) or None."""
        if self.comps.avatar is None:
            return None
        m = self.cfg.models
        if m.liveact_transport != "push" or not m.liveact_persistent:
            return None
        if self._avatar_live is not None:
            return self._avatar_live
        live = self.comps.avatar_live
        if live is None:
            from .avatar import AvatarLive

            sr = int(getattr(self.comps.tts, "sample_rate", m.tts_sample_rate))
            live = AvatarLive(
                self.comps.avatar, sr=sr, fps=20, sid="parked",
                send_json=self.send_json, send_bytes=self.send_bytes,
                on_playback_start=self._on_live_playback_start,
                on_timing=self._on_live_timing,
                lease=self.comps.liveact_lease,
            )
            self.comps.avatar_live = live
            if self.comps.base is not None:
                self.comps.base.avatar_live = live
        self._avatar_live = live
        return live

    def _mark_playback_closed(self) -> None:
        self._open_playback_id = 0
        self._speak_started_at = 0.0
        if self._bot_done_timer and not self._bot_done_timer.done():
            self._bot_done_timer.cancel()
        self._bot_done_timer = None

    def _playback_is_early(self) -> bool:
        """True when the browser reports done before WebAudio could have finished."""
        if self._audio_sent_sec < 0.4 or self._speak_started_at <= 0:
            return False
        elapsed = time.monotonic() - self._speak_started_at
        return elapsed < self._audio_sent_sec - 0.40

    def _browser_audio_may_be_playing(self) -> bool:
        if self._open_playback_id:
            return True
        live = self._avatar_live
        if live is not None and live.turn is not None and not live.turn.aborted:
            if live.turn.started.is_set() and (
                live.turn.playback_task is None or not live.turn.playback_task.done()
            ):
                return True
        if self._speak_started_at <= 0 or self._audio_sent_sec < 0.15:
            return False
        return (time.monotonic() - self._speak_started_at) < self._audio_sent_sec + 0.15

    async def _cut_lingering_playback(self, reason: str) -> None:
        """Stop leftover WebAudio / LiveAct speech from a previous sentence.

        TTS finishes sending far ahead of the speaker.  A new user turn then
        looks like LISTENING, so INTERRUPT never fires, the old sentence keeps
        playing, and truncating LiveAct freezes the last JPEG until it ends.
        """
        playing = self._browser_audio_may_be_playing()
        live = self._avatar_live
        leftover = live is not None and live._turn_has_unplayed_speech()
        if not playing and not leftover:
            return
        self._mark_playback_closed()
        if live is None:
            await self.send_json({"type": "cut_audio", "hard": True})
            log.info("[%s] cut lingering playback (%s, no live)", self.sid, reason)
            return
        if not self._owns_live(live):
            await self.send_json({"type": "cut_audio", "hard": True})
            return
        live.abort_playback()
        await self.send_json(self._interrupt_client_payload("cut_audio", live, {"hard": True}))
        try:
            await live.interrupt()
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] cut lingering playback failed (%s): %s", self.sid, reason, exc)
            return
        log.info("[%s] cut lingering playback (%s)", self.sid, reason)

    async def _on_live_playback_start(self):
        live = self._avatar_live
        now = time.monotonic()
        if live is not None and live.turn is not None and live.turn.first_chunk_at:
            self.metrics.mark_first_chunk(live.turn.first_chunk_at)
        self.metrics.mark_play(now)
        self._playback_seq += 1
        self._open_playback_id = self._playback_seq
        self._speak_started_at = now
        self.turn.on_bot_speaking()
        await self.send_json({"type": "metrics", **self._metrics_payload()})
        await self.send_json({"type": "bot_speaking"})

    async def _on_live_timing(self, kind: str, extra: dict):
        t = extra.get("t") or time.monotonic()
        if extra.get("ttff_ms") is not None:
            self.metrics.ttff_ms = extra["ttff_ms"]
        if kind == "first_frame":
            self.metrics.mark_first_frame(t)
        elif kind == "first_latent":
            self.metrics.mark_first_latent(t)
            if extra.get("elapsed_ms") is not None:
                try:
                    self.metrics.first_latent_elapsed_ms = float(extra["elapsed_ms"])
                    log.info(
                        "[%s] stage0 1-latent elapsed %.1f ms",
                        self.sid,
                        self.metrics.first_latent_elapsed_ms,
                    )
                except (TypeError, ValueError):
                    pass
        if self.metrics.t_speech_end:
            await self.send_json({"type": "metrics", **self._metrics_payload()})

    async def _start_live_avatar(self, live):
        try:
            if self._closed:
                return
            await live.attach_session(
                sid=self.sid,
                send_json=self.send_json,
                send_bytes=self.send_bytes,
                on_playback_start=self._on_live_playback_start,
                on_timing=self._on_live_timing,
            )
            if self._closed:
                await live.detach_session(self.sid)
                return
            await live.ensure_started()
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] live avatar pre-roll failed: %s", self.sid, exc)

    def _interrupt_client_payload(self, msg_type: str, live, extra: Optional[dict] = None) -> dict:
        payload = {"type": msg_type, "splice": True}
        if extra:
            payload.update(extra)
        if live is not None:
            payload.update(live.interrupt_client_fields())
        return payload

    # --------------------------------------------------------------- inbound
    async def on_control(self, msg: dict):
        t = msg.get("type")
        if t not in ("playback_done", "avatar_play_ready"):
            self.touch()
        if t == "playback_done":
            await self._finish_playback()
            if self._avatar_live is not None:
                asyncio.create_task(self._avatar_live.resume_idle())
        elif t == "avatar_play_ready":
            if msg.get("run_id") == self._avatar_run_id and self._avatar_play_ready:
                self._avatar_play_ready.set()
        elif t == "client_timing":
            # 浏览器报回「收到开播信号 → 真正出声」的等待，用来评估首播 lookahead。
            try:
                wait_ms = float(msg.get("lip_wait_ms"))
            except (TypeError, ValueError):
                return
            if 0 <= wait_ms <= 60000:
                self.metrics.client_play_wait_ms = wait_ms
                log.info(
                    "[%s] client lip wait %dms (lookahead %sms, turn_seq %s)",
                    self.sid, round(wait_ms), msg.get("lookahead_ms"), msg.get("turn_seq"),
                )
        elif t == "avatar_stop":
            # Park the persistent run; do not destroy it.  Same as barge-in.
            # Tell the browser to cut sound before LiveAct HTTP / TTS cancel.
            live = self._avatar_live
            self._mark_playback_closed()
            if live is not None:
                live.abort_playback()
                await self.send_json(self._interrupt_client_payload("interrupt", live))
            await self._cancel_reply("user stop")
            if live is not None:
                await live.interrupt()
            else:
                await self._cancel_avatar("user stop")
        elif t == "avatar_test":
            text = (msg.get("text") or "").strip()
            if text and self.comps.avatar is not None:
                await self._cancel_avatar("replacement")
                self._avatar_task = asyncio.create_task(self._run_avatar_test(text))
        elif t == "reset":
            await self._cancel_reply("reset")
            self.history = self.history[:1]
            self.turn = OpenTurn(self.cfg.turn, self.cfg.audio.frame_ms)
            self.vad.reset()
            self.spk_gate.reset()
            self._listen_nudged = False
            self._cancel_listen_cue()
            await self.send_json({"type": "speaker_lock", "state": "reset"})
            await self.send_json({"type": "log", "msg": "session reset"})
        elif t == "set_voice":
            spk = (msg.get("spk_id") or "").strip()
            if not spk:
                return
            prev = self.spk_id
            self.spk_id = spk
            self._bc_pcm = None
            await self.send_json({"type": "voice", "spk_id": spk, "prev": prev})
            await self.send_json({"type": "log", "msg": f"voice -> {spk}"})
        elif t == "set_persona":
            # 对话设置：自定义人设 + 稳定人物风格；每轮情绪仍由控制标记动态叠加。
            from .persona_store import apply_persona
            persona = apply_persona(
                msg.get("text"),
                translation=msg.get("persona_zh"),
                style=msg.get("style"),
                persist=bool(msg.get("persist", True)),
                lang=self.lang, models=self.cfg.models,
            )
            await self._cancel_reply("persona change")
            self.history = [{"role": "system", "content": self.cfg.models.system_prompt}]
            self._tts_instruct = tts_instruct("calm", self.cfg.models.persona_style, self.lang)
            await self.send_json({
                "type": "persona",
                "text": persona,
                "persona_zh": self.cfg.models.persona_translation,
                "style": self.cfg.models.persona_style,
            })
            await self.send_json({
                "type": "log",
                "msg": f"persona -> style={self.cfg.models.persona_style} {persona[:40]}…",
            })
        elif t == "text":
            # 文本直接提问（调试用），走同一条回复链路
            text = (msg.get("text") or "").strip()
            if text:
                await self._cancel_reply("text input")
                await self._cut_lingering_playback("text input")
                self.turn.state = State.SPEAKING
                self._turn_seq += 1
                self.metrics = TurnMetrics(turn_seq=self._turn_seq, t_speech_end=time.monotonic(), t_commit=time.monotonic())
                await self.send_json({"type": "asr_final", "text": text})
                self._translate_later("user", text)
                self._reply_task = asyncio.create_task(self._run_reply(text, None))

    async def _run_avatar_test(self, text: str):
        """Direct TTS -> LiveAct test path, independent of the LLM loop."""
        try:
            await self.send_json({"type": "avatar_status", "state": "tts", "text": text})
            chunks = [chunk async for chunk in self._tts(text, preempt=True)]
            if not chunks:
                raise RuntimeError("TTS returned no PCM")
            sr = int(getattr(self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate))
            live = self._live_avatar()
            if live is not None:
                play_q: asyncio.Queue = asyncio.Queue()
                turn = await live.begin_turn(play_q)
                for chunk in chunks:
                    await live.feed(chunk)
                    await play_q.put(chunk)
                await play_q.put(None)
                await live.end_turn()
                await live.wait_turn_sent(turn)
                await self.send_json({"type": "bot_done", "audio_sec": round(
                    sum(len(c) for c in chunks) / 2 / sr, 2)})
            else:
                await self._stream_avatar(chunks, sr)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("avatar test failed")
            await self.send_json({"type": "avatar_error", "message": str(exc)})
        finally:
            self._avatar_task = None

    async def _stream_avatar(self, chunks: list[bytes], sr: int):
        """Submit one complete reply and play muxed A/V HLS with one browser clock."""
        run_id = None
        duration = sum(len(chunk) for chunk in chunks) / 2 / sr
        try:
            await self.send_json({
                "type": "avatar_status", "state": "submitting", "audio_sec": round(duration, 3)
            })
            created = await self.comps.avatar.create_run(chunks, sr)
            run_id = str(created["run_id"])
            self._avatar_run_id = run_id
            self._avatar_play_ready = asyncio.Event()
            await self.send_json({"type": "avatar_status", "state": "generating", "run_id": run_id})

            stream_started = False
            async for event, payload in self.comps.avatar.events(run_id):
                if event == "first_frame":
                    self.metrics.ttff_ms = payload.get("server_ttff_ms")
                    self.metrics.mark_first_frame()
                    await self.send_json({
                        "type": "avatar_first_frame", "run_id": run_id,
                        "image_base64": payload.get("inline_jpeg_base64"),
                        "ttff_ms": payload.get("server_ttff_ms"),
                    })
                    await self.send_json({"type": "metrics", **self._metrics_payload()})
                elif event == "chunk":
                    unseen_latent = not self.metrics.t_avatar_first_latent
                    self.metrics.mark_first_latent()
                    await self.send_json({
                        "type": "avatar_chunk", "run_id": run_id,
                        "index": payload.get("index"), "frames": payload.get("frames"),
                        "elapsed_ms": payload.get("elapsed_ms"),
                    })
                    if unseen_latent:
                        await self.send_json({"type": "metrics", **self._metrics_payload()})
                elif event == "hls_ready" and not stream_started:
                    await self.send_json({
                        "type": "avatar_stream_ready", "run_id": run_id,
                        "url": f"/avatar/{run_id}/hls/live.m3u8",
                    })
                    try:
                        await asyncio.wait_for(self._avatar_play_ready.wait(), timeout=10.0)
                    except asyncio.TimeoutError:
                        log.warning("[%s] avatar player readiness timeout", self.sid)
                    else:
                        self.turn.on_bot_speaking()
                        await self.send_json({"type": "metrics", **self._metrics_payload()})
                        await self.send_json({"type": "bot_speaking"})
                    await self.send_json({
                        "type": "avatar_audio_start", "run_id": run_id, "sr": sr,
                        "muxed_hls": True,
                    })
                    stream_started = True
                elif event in {"completed", "cancelled", "failed"}:
                    await self.send_json({
                        "type": "avatar_done", "run_id": run_id, "state": event
                    })
                    break
        except asyncio.CancelledError:
            if run_id:
                await self.comps.avatar.cancel(run_id)
            raise
        finally:
            if self._avatar_run_id == run_id:
                self._avatar_run_id = None
                self._avatar_play_ready = None

    async def _consume_stream_avatar(
        self,
        run_id: str,
        sr: int,
        playback_q: "asyncio.Queue[Optional[bytes]]",
    ):
        """Forward LiveAct events; video goes by frame push (default) or muxed HLS."""
        import base64

        playback_task = None
        frames_task = None
        push_transport = self.cfg.models.liveact_transport == "push"

        async def send_playback():
            while True:
                chunk = await playback_q.get()
                if chunk is None:
                    return
                await self.send_json({
                    "type": "pcm", "sr": sr,
                    "data": base64.b64encode(chunk).decode("ascii"),
                })

        async def forward_frames():
            # Binary WS messages; the browser distinguishes them from PCM by
            # the AVF1 magic.  Includes the stage-0 frame, so the poster path
            # and the canvas share the same first picture.
            count = 0
            started = time.monotonic()
            try:
                async for record in self.comps.avatar.frames(run_id):
                    await self.send_bytes(record)
                    count += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] avatar frame forward ended: %s", self.sid, exc)
            log.info(
                "[%s] avatar frames forwarded: %d in %.2fs",
                self.sid, count, time.monotonic() - started,
            )

        async def start_browser_playback(*, muxed_hls: bool):
            nonlocal playback_task
            self.metrics.mark_play()
            self.turn.on_bot_speaking()
            await self.send_json({"type": "metrics", **self._metrics_payload()})
            await self.send_json({"type": "bot_speaking"})
            await self.send_json({
                "type": "avatar_audio_start", "run_id": run_id, "sr": sr,
                "muxed_hls": muxed_hls, "transport": "push" if push_transport else "hls",
            })
            playback_task = asyncio.create_task(
                discard_separate_playback()
                if muxed_hls else send_playback()
            )

        async def discard_separate_playback():
            # The identical PCM is already inside the HLS AAC track.  Drain
            # this queue so the producer lifecycle remains unchanged, but do
            # not create a second browser audio clock.
            while await playback_q.get() is not None:
                pass

        try:
            if push_transport:
                frames_task = asyncio.create_task(forward_frames())
                await self.send_json({
                    "type": "avatar_stream_ready", "run_id": run_id,
                    "transport": "push", "muxed_hls": False,
                })
                # Avatar-Forever 首块要数秒；不能把 TTS 挂在口型后面，否则听起来像没声音。
                await start_browser_playback(muxed_hls=False)
            async for event, payload in self.comps.avatar.events(run_id):
                if event == "first_frame":
                    self.metrics.ttff_ms = payload.get("server_ttff_ms")
                    self.metrics.mark_first_frame()
                    await self.send_json({
                        "type": "avatar_first_frame", "run_id": run_id,
                        "image_base64": payload.get("inline_jpeg_base64"),
                        "ttff_ms": payload.get("server_ttff_ms"),
                    })
                    await self.send_json({"type": "metrics", **self._metrics_payload()})
                elif event == "chunk":
                    await self.send_json({
                        "type": "avatar_chunk", "run_id": run_id,
                        "index": payload.get("index"), "frames": payload.get("frames"),
                        "elapsed_ms": payload.get("elapsed_ms"),
                    })
                    unseen_latent = not self.metrics.t_avatar_first_latent
                    self.metrics.mark_first_latent()
                    if unseen_latent:
                        await self.send_json({"type": "metrics", **self._metrics_payload()})
                    # Push transport: the first motion chunk (stage 1) covers
                    # the opening ~0.75 s of speech, so audio may start now.
                    # The browser renders frames against its WebAudio clock.
                    if (
                        push_transport and playback_task is None
                        and int(payload.get("index") or 0) >= 1
                    ):
                        self.metrics.mark_first_chunk()
                        await start_browser_playback(muxed_hls=False)
                elif event == "hls_ready" and playback_task is None:
                    muxed_hls = bool(payload.get("muxed_hls"))
                    if push_transport:
                        # Chunk event arrived out of order or was skipped;
                        # start audio anyway rather than stalling the turn.
                        self.metrics.mark_first_chunk()
                        await start_browser_playback(muxed_hls=False)
                        continue
                    await self.send_json({
                        "type": "avatar_stream_ready", "run_id": run_id,
                        "url": f"/avatar/{run_id}/hls/live.m3u8",
                        "muxed_hls": muxed_hls, "transport": "hls",
                    })
                    # Player startup is a network/UI concern.  Waiting for its
                    # acknowledgement here used to stop this coroutine from
                    # consuming LiveAct events for up to ten seconds.  That
                    # coupled browser/tunnel jitter back into reply lifecycle
                    # and made interrupts look like a wedged GPU worker.
                    await start_browser_playback(muxed_hls=muxed_hls)
                elif event in {"completed", "cancelled", "failed"}:
                    await self.send_json({
                        "type": "avatar_done", "run_id": run_id, "state": event
                    })
                    break
            if playback_task is None and push_transport:
                # Run ended before any motion chunk (very short reply or
                # failure): still flush the PCM so the user hears the answer.
                await start_browser_playback(muxed_hls=False)
            if playback_task is not None:
                await playback_task
            if frames_task is not None:
                try:
                    await asyncio.wait_for(frames_task, timeout=5.0)
                except asyncio.TimeoutError:
                    frames_task.cancel()
        except asyncio.CancelledError:
            await self.comps.avatar.cancel(run_id)
            if playback_task and not playback_task.done():
                playback_task.cancel()
            if frames_task and not frames_task.done():
                frames_task.cancel()
            raise
        finally:
            if self._avatar_run_id == run_id:
                self._avatar_run_id = None
                self._avatar_play_ready = None

    async def _cancel_avatar(self, reason: str):
        task, self._avatar_task = self._avatar_task, None
        run_id = self._avatar_run_id
        had_active_avatar = bool(run_id or (task and not task.done()))
        if run_id and self.comps.avatar is not None:
            await self.comps.avatar.cancel(run_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._avatar_run_id = None
        self._avatar_play_ready = None
        live = self._avatar_live
        if self._owns_live(live) and live.turn is not None and not live.turn.ended:
            # Persistent run stays; only this turn's audio stops.
            await live.interrupt()
            had_active_avatar = True
        if had_active_avatar:
            await self.send_json(self._interrupt_client_payload(
                "avatar_stopped",
                live,
                {"run_id": run_id, "reason": reason, "persistent": live is not None},
            ))

    async def on_audio(self, data: bytes):
        self.touch()
        pcm = np.frombuffer(data, dtype=np.int16)
        n = self.cfg.audio.frame_samples
        for i in range(0, len(pcm) - n + 1, n):
            await self._on_frame(pcm[i : i + n])

    async def _emit_speaker_lock(self, event: str) -> None:
        if event == "ignore":
            now = time.monotonic()
            if now - self._spk_ignore_at < 1.5:
                return
            self._spk_ignore_at = now
            await self.send_json({
                "type": "speaker_lock",
                "state": "ignore",
                "sim": round(self.spk_gate.last_sim, 3),
            })
            return
        if event == "locked":
            await self.send_json({"type": "speaker_lock", "state": "locked"})

    async def _on_frame(self, frame: np.ndarray):
        self._frame_i += 1
        vad_prob = self.vad(frame)
        keep, action = self.spk_gate.decide(frame, vad_prob, self.cfg.turn.vad_threshold)
        event = None
        if action == "enroll":
            keep, event = await asyncio.to_thread(self.spk_gate.enroll)
        elif action == "check":
            keep, event = await asyncio.to_thread(self.spk_gate.check)
        if not keep:
            vad_prob = 0.0
            frame = np.zeros_like(frame)
        if event:
            await self._emit_speaker_lock(event)

        self._preroll.append(frame)
        if len(self._preroll) > self.PREROLL_FRAMES:
            self._preroll.pop(0)

        if self._collecting:
            self._turn_audio.append(frame)
            input_metrics = self.metrics
            delta = await self.asr.feed(frame)
            if delta:
                self._heard_transcript(input_metrics, self.asr.text)
                await self.send_json({"type": "asr_partial", "text": self.asr.text})

        if vad_prob >= self.cfg.turn.vad_threshold:
            self._last_speech_at = time.monotonic()

        if self._should_rolling_spec():
            asyncio.create_task(self._maybe_rolling_spec())
        if self._should_stable_reply():
            asyncio.create_task(self._maybe_stable_reply())

        actions = self.turn.on_frame(vad_prob)
        for a in actions:
            await self._dispatch(a)

        if self._frame_i % 2 == 0 or actions:
            snap = self.turn.snapshot().__dict__
            snap["type"] = "state"
            await self.send_json(snap)

    # -------------------------------------------------------------- actions
    async def _dispatch(self, action: Action):
        await self.send_json({"type": "action", "name": action.value})
        log.info("[%s] %s (%s)", self.sid, action.value, self.turn.last_reason)

        if action == Action.INTERRUPT:
            live = self._avatar_live
            self._mark_playback_closed()
            if self._owns_live(live):
                live.abort_playback()
            # Cut browser WebAudio before waiting on TTS cancel or LiveAct
            # truncate.  Otherwise the whole remaining sentence — already
            # scheduled in AudioContext — keeps playing against a parked face.
            await self.send_json(self._interrupt_client_payload("interrupt", live if self._owns_live(live) else None))
            await self._cancel_reply("barge-in")
            if self._owns_live(live):
                await live.interrupt()

        elif action == Action.USER_SPEECH_START:
            self._cancel_listen_cue()
            self._listen_nudged = False
            self._stable_prev_text = ""
            self._last_stable_check = 0.0
            self._cancel_translations()
            await self._cut_lingering_playback("user speech")
            self._pending_frag = None
            await self._cancel_spec()
            self._collecting = True
            self._turn_audio = list(self._preroll)
            self._turn_seq += 1
            self.metrics = TurnMetrics(turn_seq=self._turn_seq)
            self._bc_played_turn = False
            if self._bc_task is None or self._bc_task.done():
                self._bc_task = asyncio.create_task(self._backchannel_after_listen())
            bias = build_asr_bias(self.history, self.lang)
            if hasattr(self.asr, "set_bias"):
                self.asr.set_bias(hotword=bias.hotword, prompt=bias.prompt)
            if bias.hotword or bias.prompt:
                log.info("[%s] asr bias hotword=%r prompt=%r", self.sid, bias.hotword, bias.prompt)
            await self.asr.start()
            # 640ms preroll 多半是静音。流式 Paraformer 第一片 480ms 吃到静音
            # 后，短句末字（没有啊、没想好）会丢。只从第一帧有声音处开始喂。
            # 开口当帧在 on_frame 时还没开始收集，必须一并喂进去，不能 [:-1] 丢掉。
            preroll = self._preroll
            for f in preroll[first_speech_frame_index(preroll):]:
                await self.asr.feed(f)
            # Cut-lingering may have stopped a previous listen burst. Start
            # 2,2 now so the in-flight 4 can finish before TTS arrives.
            self._start_listen_burst()

        elif action == Action.REQUEST_EOT_CHECK:
            if self._eot_task is None or self._eot_task.done():
                self._eot_task = asyncio.create_task(self._eot_check())

        elif action == Action.SPECULATIVE:
            # 别在帧回调里等 peek_final / 取消旧任务，否则下一帧的 COMMIT 判定被推迟
            asyncio.create_task(self._start_spec())

        elif action == Action.CANCEL_SPECULATIVE:
            self._cancel_listen_cue()
            spec = self._spec
            had_tts = spec is not None and spec.tts_task is not None
            self._cancel_spec_nowait()
            live = self._avatar_live
            if (self.cfg.turn.speculative or had_tts) and self._owns_live(live):
                self._listen_reset_task = asyncio.create_task(
                    live.reset_listen_prompt(delay=0.0, force=True)
                )
            # User resumed talking; keep the 2,2 listen burst running.

        elif action == Action.USER_SPEECH_RESUME:
            if (
                not self._host_holds_still()
                and self.turn.turn_speech_ms >= _LISTEN_CUE_MIN_SPEECH_MS
            ):
                await self._nudge_listen()

        elif action == Action.COMMIT:
            self._cancel_listen_cue()
            self._listen_nudged = False
            await self._commit()

    def _host_holds_still(self) -> bool:
        """中文主播：普通回合不笑、不点头，倾听也不晃。"""
        return self.lang == "zh" and self.cfg.models.persona_style == "host"

    def _cancel_listen_cue(self) -> None:
        task = getattr(self, "_listen_cue_task", None)
        if task is not None and not task.done():
            task.cancel()
        self._listen_cue_task = None

    def _start_listen_burst(self) -> None:
        """Optionally queue 2-latent idle during this user turn."""
        live = self._avatar_live
        if self._owns_live(live):
            asyncio.create_task(live.set_user_speech_burst(True))

    async def _nudge_listen(self) -> None:
        if self._listen_nudged:
            return
        self._listen_nudged = True
        live = self._avatar_live
        if not self._owns_live(live):
            return
        self._cancel_listen_cue()
        self._listen_cue_task = asyncio.create_task(self._delayed_listen_cue())

    async def _delayed_listen_cue(self) -> None:
        reset = self._listen_reset_task
        try:
            if reset is not None:
                await asyncio.shield(reset)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] listen reset before cue failed: %s", self.sid, exc)
        live = self._avatar_live
        if not self._owns_live(live) or live._speaking() or self.turn.state != State.LISTENING:
            return
        await live.nudge_listen()

    async def _apply_reply_control(self, ctrl: ReplyControl) -> None:
        if not ctrl.ready:
            return
        # 台词先放行时情绪标记还没到。标记到了就再落一次，别停在默认 calm。
        if ctrl.applied and ctrl.emo == self._tts_emo and ctrl.act == self._applied_act:
            return
        ctrl.applied = True
        # 用户点名的大动作照做；其余按情绪补自然小动作，相邻两轮换一个。
        if explicit_action(ctrl.user_text) is None:
            if reply_holds_still(getattr(ctrl, "spoken", "")):
                ctrl.act = "none"
            elif self._host_holds_still():
                ctrl.emo, ctrl.act = settle_host_face(ctrl.act, ctrl.emo)
            else:
                ctrl.act = fill_natural_action(ctrl.act, ctrl.emo, self._last_natural_act)
        if ctrl.act in NATURAL_ACTIONS:
            self._last_natural_act = ctrl.act
        else:
            self._last_natural_act = None
        self._tts_emo = ctrl.emo
        self._applied_act = ctrl.act
        self._tts_instruct = tts_instruct(
            ctrl.emo, self.cfg.models.persona_style, self.lang
        )
        prompt = liveact_prompt(ctrl.act)
        live = self._avatar_live
        if self._owns_live(live):
            if prompt:
                # Register the action before the first speech turn can open.
                # apply_action only sends HTTP when that turn is already speaking.
                await live.apply_action(prompt)
            elif ctrl.act == "none":
                asyncio.create_task(live.reset_listen_prompt(delay=0.0, force=True))
        await self.send_json({
            "type": "log",
            "msg": f"ctrl emo={ctrl.emo} act={ctrl.act}",
        })

    async def _spoken_stream(self, source, ctrl: ReplyControl):
        async for d in source:
            spoken = ctrl.feed(d)
            if spoken:
                ctrl.spoken = getattr(ctrl, "spoken", "") + spoken
            if ctrl.ready and not ctrl.defer:
                await self._apply_reply_control(ctrl)
            if spoken:
                yield spoken
        tail = ctrl.flush()
        if tail:
            ctrl.spoken = getattr(ctrl, "spoken", "") + tail
        if ctrl.ready and not ctrl.defer:
            await self._apply_reply_control(ctrl)
        if tail:
            yield tail

    async def _ensure_backchannel(self) -> list[bytes]:
        if self._bc_pcm:
            return self._bc_pcm
        chunks: list[bytes] = []
        try:
            async for chunk in self._tts("嗯。", instruct="", emotion="calm"):
                chunks.append(chunk)
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] backchannel synth failed: %s", self.sid, exc)
            return []
        if chunks:
            self._bc_pcm = chunks
        return chunks

    async def _play_backchannel(self) -> None:
        if self._bc_played_turn or self.turn.state == State.SPEAKING:
            return
        chunks = await self._ensure_backchannel()
        if not chunks:
            return
        self._bc_played_turn = True
        import base64
        sr = getattr(self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate)
        live = self._avatar_live
        if self._owns_live(live):
            try:
                await live.play_backchannel(b"".join(chunks))
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] backchannel feed failed: %s", self.sid, exc)
        for chunk in chunks:
            await self.send_json({
                "type": "pcm",
                "sr": sr,
                "data": base64.b64encode(chunk).decode("ascii"),
                "backchannel": True,
            })
        await self.send_json({"type": "log", "msg": "backchannel: 嗯"})

    async def _backchannel_after_listen(self) -> None:
        if not getattr(self.cfg.turn, "backchannel", False):
            return
        await asyncio.sleep(0.70)
        if self._closed or not self._collecting or self.turn.state == State.SPEAKING:
            return
        if self.turn.turn_speech_ms < 600:
            return
        # 克隆音色回灌麦克风更容易误打断，接话词只在默认音色用。
        if self.spk_id != self.cfg.models.tts_default_spk:
            return
        await self._play_backchannel()

    def _endpoint_preview_current(self, turn_metrics: TurnMetrics, speech_at: float) -> bool:
        # 静音第一帧就转写时状态仍是 LISTENING。这次停顿的稿子要登记下来，
        # 提交时直接复用，不要等进入 ARMED 后再解一遍。
        return (
            not self._closed
            and self._collecting
            and self.metrics is turn_metrics
            and not turn_metrics.t_commit
            and self.turn.state in (State.LISTENING, State.ARMED)
            and self.turn.user_speaking
            and self._last_speech_at == speech_at
        )

    async def _preview_text(
        self, *, endpoint: bool = False,
        turn_metrics: Optional[TurnMetrics] = None, speech_at: Optional[float] = None,
    ) -> str:
        """普通预览同帧复用；每次停顿的一次端点预览绕过同帧和 Whisper 限频。"""
        turn_metrics = self.metrics if turn_metrics is None else turn_metrics
        speech_at = self._last_speech_at if speech_at is None else speech_at
        if endpoint and not self._endpoint_preview_current(turn_metrics, speech_at):
            return ""
        async with self._preview_lock:
            if endpoint and not self._endpoint_preview_current(turn_metrics, speech_at):
                return ""
            if not endpoint and self._preview[0] == self._frame_i:
                return self._preview[1]
            peek = getattr(self.asr, "peek_endpoint" if endpoint else "peek_final", None)
            pending = None
            if endpoint:
                # Smart Turn 常在这次解码返回前就 COMMIT；登记在途结果让 COMMIT 等它，
                # 不再对同一段音频并行解码第二遍。
                pending = asyncio.get_running_loop().create_future()
                self._endpoint_text = (turn_metrics, speech_at, pending)
            text = ""
            try:
                text = (await peek()) if peek else self.asr.text
            finally:
                if pending is not None and not pending.done():
                    pending.set_result(text or "")
            if endpoint and not self._endpoint_preview_current(turn_metrics, speech_at):
                return ""
            self._preview = (self._frame_i, text)
            if text and text != self.asr.text:
                self._heard_transcript(turn_metrics, text)
                await self.send_json({"type": "asr_partial", "text": text, "preview": True})
            return text

    async def _eot_check(self):
        """音频判停和文本判停各跑各的，谁先出结果谁先回填证据。

        文本那路要先等 ASR 预览（peek_final ~70ms）；如果串在前面，Smart Turn 的
        结果也要等它，COMMIT 因此凭空晚一帧。
        """
        t0 = time.monotonic()
        turn_metrics = self.metrics  # 身份用于拒绝跨回合的迟到预览。
        speech_at = self._last_speech_at
        previous_endpoint = self._endpoint_preview_key
        endpoint = (
            self.lang == "hi" and self._hi_early_endpoint_preview
            and callable(getattr(self.asr, "peek_endpoint", None))
            and self._endpoint_preview_current(turn_metrics, speech_at)
            and not (previous_endpoint is not None
                     and previous_endpoint[0] is turn_metrics and previous_endpoint[1] == speech_at)
        )
        if endpoint:
            self._endpoint_preview_key = (turn_metrics, speech_at)
        raw = np.concatenate(self._turn_audio) if self._turn_audio else np.zeros(0, np.int16)
        audio = trim_leading_silence(raw) if raw.size else raw
        timings: dict[str, float] = {}
        scored_text = ""

        async def audio_branch():
            if self.comps.smart_turn is None or len(audio) == 0:
                return
            p = await asyncio.to_thread(self.comps.smart_turn.predict, audio)
            timings["audio"] = (time.monotonic() - t0) * 1000
            if p is not None and self._eot_pause_current(speech_at):
                self.turn.update_audio_eot(float(p))

        async def text_branch():
            nonlocal scored_text
            zh_final = (
                self.lang == "zh"
                and (getattr(self.comps, "asr_final", None) is not None
                     or getattr(self.cfg.models, "asr_impl", "") == "firered")
                and len(audio) > 0
                and self._endpoint_preview_current(turn_metrics, speech_at)
            )
            if self.comps.text_eot is None and not zh_final:
                return
            if zh_final:
                # 停顿一出现就拿整句定稿，文本 EOT 和 LLM 共用，提交时再复用。
                text = await self._zh_endpoint_text(audio, turn_metrics, speech_at)
            else:
                text = await self._preview_text(
                    endpoint=True, turn_metrics=turn_metrics, speech_at=speech_at,
                ) if endpoint else await self._preview_text()
            if (zh_final or endpoint) and not self._endpoint_preview_current(turn_metrics, speech_at):
                return
            scored_text = text or ""
            timings["preview"] = (time.monotonic() - t0) * 1000

            async def score_text():
                if self.comps.text_eot is None or not text:
                    return
                p = await self.comps.text_eot.predict(text)
                timings["text"] = (time.monotonic() - t0) * 1000
                if p is not None and self._eot_pause_current(speech_at):
                    self.turn.update_text_eot(float(p), text=text)

            # 定稿到达后，趁判停还在进行就开 LLM。TTS 仍等到 COMMIT，避免说错的半句出声。
            jobs = [score_text()]
            if zh_final:
                jobs.append(self._arm_zh_draft(text, turn_metrics, speech_at))
            else:
                jobs.append(self._start_spec(preview_text=text, preview_metrics=turn_metrics))
                jobs.append(self._arm_endpoint_reply(text))
            await asyncio.gather(*jobs)

        try:
            await asyncio.gather(audio_branch(), text_branch())
            ev = self.turn.evidence
            log.info(
                "[%s] eot check: smart=%.2f firered=%.2f %r audio@%.0fms preview@%.0fms text@%.0fms (audio=%.1fs)",
                self.sid,
                -1.0 if ev.audio_eot is None else ev.audio_eot,
                -1.0 if ev.text_eot is None else ev.text_eot,
                scored_text[:40],
                timings.get("audio", -1), timings.get("preview", -1),
                timings.get("text", -1), len(audio) / self.cfg.audio.sample_rate,
            )
            if self._eot_pause_current(speech_at):
                # 两路都已判停时，静音窗口里剩下的几十毫秒不再空等。
                actions = self.turn.maybe_joint_commit()
                actions.extend(self.turn.try_commit())
                for action in actions:
                    await self._dispatch(action)
        except Exception as e:  # noqa: BLE001
            log.warning("eot check failed: %s", e)

    def _eot_pause_current(self, speech_at: float | None) -> bool:
        """静音期间提前跑的判停，用户已经接着说就不许回填。"""
        return (
            speech_at is not None
            and speech_at == self._last_speech_at
            and self.turn.state in (State.LISTENING, State.ARMED)
            and self.turn.user_speaking
            and self.turn.silence_ms > 0
        )

    def _should_stable_reply(self) -> bool:
        """说话过程中偶尔看一眼定稿，不每帧解码。"""
        if not self._hi_stable_reply or self.lang != "hi" or not self._collecting:
            return False
        if self.turn.state != State.LISTENING or not self.turn.user_speaking:
            return False
        if self.turn.turn_speech_ms < 700:
            return False
        # 一出现静音就把 Whisper 让给端点预览，避免提交被排在预览后面。
        if self.turn.silence_ms >= 40:
            return False
        now = time.monotonic()
        if self._last_stable_check and (now - self._last_stable_check) < 0.20:
            return False
        self._last_stable_check = now
        return True

    async def _maybe_stable_reply(self) -> None:
        if not self._should_keep_stable():
            return
        peek = getattr(self.asr, "peek_fresh", None)
        if peek is None:
            return
        observed_at = time.monotonic()
        text = await peek(min_gap=0.22)
        if text is None or not self._should_keep_stable():
            return
        text = _repair_user_text(text.strip(), self.lang)
        eot = None
        if text and self.comps.text_eot is not None:
            try:
                scored = await self.comps.text_eot.predict(text)
                eot = None if scored is None else float(scored)
            except Exception as exc:  # noqa: BLE001
                log.debug("stable reply eot failed: %s", exc)
        decision = stable_reply_decision(
            self._stable_prev_text, text, eot, endpoint=False,
            eot_threshold=self.cfg.turn.eot_threshold,
        )
        self._stable_prev_text = text
        if decision:
            log.info("[%s] stable reply %s on %r", self.sid, decision, text[:60])
            await self._start_spec(
                preview_text=text, stable=True, arm_tts=decision == "tts",
                observed_at=observed_at,
            )
            # 话没说完就拼接口型会让 WAN 空等，实测 first_chunk 变慢，先不开。
        elif (
            self._spec is not None
            and _norm(self._spec_text) != _norm(text)
            and self._spec.started_at <= observed_at
        ):
            await self._cancel_spec()

    def _should_keep_stable(self) -> bool:
        return (
            self._hi_stable_reply
            and self.lang == "hi"
            and not self._closed
            and self._collecting
            and self.turn.state == State.LISTENING
            and self.turn.user_speaking
            and not self.metrics.t_commit
        )

    async def _zh_endpoint_text(
        self, audio: np.ndarray, turn_metrics: TurnMetrics, speech_at: float,
    ) -> str:
        """这次停顿的离线定稿。同一段静音只解一次，COMMIT 直接复用。"""
        pending = self._zh_endpoint_future(audio, turn_metrics, speech_at)
        try:
            text = (await asyncio.wait_for(asyncio.shield(pending), 2.5) or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] zh endpoint transcript failed: %s", self.sid, exc)
            return ""
        if not self._endpoint_preview_current(turn_metrics, speech_at):
            return ""
        self._preview = (self._frame_i, text)
        if text and text != (self.asr.text or ""):
            self._heard_transcript(turn_metrics, text)
            await self.send_json({"type": "asr_partial", "text": text, "preview": True})
        return text

    def _zh_endpoint_future(
        self, audio: np.ndarray, turn_metrics: TurnMetrics, speech_at: float,
    ) -> asyncio.Future:
        existing = self._endpoint_text
        if (
            existing is not None
            and existing[0] is turn_metrics
            and existing[1] == speech_at
        ):
            return existing[2]
        loop = asyncio.get_running_loop()
        pending: asyncio.Future = loop.create_future()
        self._endpoint_text = (turn_metrics, speech_at, pending)
        snap = np.array(audio, copy=True)

        async def work() -> None:
            streamed = (getattr(self.asr, "text", "") or "").strip()
            refined = ""
            try:
                if getattr(self.cfg.models, "asr_impl", "") == "firered":
                    chosen = (await self.asr.transcribe_pcm(snap) or "").strip()
                else:
                    peek = getattr(self.asr, "peek_final", None)
                    final_task = asyncio.create_task(asyncio.to_thread(self.comps.asr_final, snap))
                    if peek is not None:
                        streamed_res, refined_res = await asyncio.gather(
                            peek(), final_task, return_exceptions=True,
                        )
                        if isinstance(streamed_res, Exception):
                            log.warning("[%s] zh endpoint peek failed: %s", self.sid, streamed_res)
                        else:
                            streamed = (streamed_res or "").strip() or streamed
                        if isinstance(refined_res, Exception):
                            log.warning("[%s] zh endpoint final failed: %s", self.sid, refined_res)
                        else:
                            refined = (refined_res or "").strip()
                    else:
                        refined = (await final_task or "").strip()
                    chosen = pick_asr_text(streamed, refined) if refined else streamed
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] zh endpoint transcript failed: %s", self.sid, exc)
                chosen = streamed
            if not pending.done():
                pending.set_result(chosen or "")

        self._zh_endpoint_task = asyncio.create_task(work())
        return pending

    async def _arm_zh_draft(self, text: str, turn_metrics: TurnMetrics, speech_at: float) -> None:
        """用停顿定稿先跑 LLM，并预合成首片。交卷前不播放；用户接着说就取消。"""
        if self.lang != "zh":
            return
        text = (text or "").strip()
        if not text or not self._endpoint_preview_current(turn_metrics, speech_at):
            return
        async with self._spec_start_lock:
            if not self._endpoint_preview_current(turn_metrics, speech_at):
                return
            if _norm(text) == _norm(self._spec_text) and self._spec is not None:
                return
            await self._cancel_spec()
            if not self._endpoint_preview_current(turn_metrics, speech_at):
                return
            self._spec_text = text
            self._spec_started_at = time.monotonic()
            await self._launch_spec(text, arm_tts=True)
            log.info("[%s] zh draft llm+tts on %r", self.sid, text[:40])

    async def _arm_endpoint_reply(self, text: str) -> None:
        """停顿预览和提交用的是同一段音频，这时合成不会在定稿时被丢掉。"""
        if not self._hi_stable_reply or self.lang != "hi":
            return
        text = _repair_user_text((text or "").strip(), self.lang)
        if stable_reply_decision(
            text, text, None, endpoint=True, eot_threshold=self.cfg.turn.eot_threshold,
        ) != "tts":
            return
        await self._start_spec(preview_text=text, stable=True, arm_tts=True)

    def _should_rolling_spec(self) -> bool:
        """便宜的门槛判断，跑在帧回调里；真正的 peek/投机放到后台任务。"""
        cfg = self.cfg.turn
        every = getattr(cfg, "rolling_spec_ms", 0) or 0
        if every <= 0 or not cfg.speculative or not self._collecting:
            return False
        if self.turn.state != State.LISTENING or not self.turn.user_speaking:
            return False
        if self.turn.turn_speech_ms < getattr(cfg, "rolling_spec_min_speech_ms", 600):
            return False
        now = time.monotonic()
        # 节流的是「检查」本身：peek_final 要拷 ASR cache 再解一次，别每帧都做
        if self._last_rolling_check and (now - self._last_rolling_check) * 1000 < every:
            return False
        self._last_rolling_check = now
        return True

    async def _maybe_rolling_spec(self):
        """用户还在说的时候就滚动投机。

        整句转写要等说完才定稿，但回复首片段对「少最后一个词」的前缀往往是同一句
        （"好的，" / "谢谢夸奖，"）。提前跑一轮把片段音频算进 FragmentCache，
        COMMIT 后真实 LLM 的首片段一命中就能立刻出声。
        """
        text = (await self._preview_text()).strip()
        if len(text) < 4:
            return
        # 顺手判一下「这句听起来说完了吗」，用来决定能不能提前开投机合成
        if self.comps.text_eot is not None and getattr(self.cfg.turn, "spec_tts_text_eot", 0.0):
            try:
                p = await self.comps.text_eot.predict(text)
                if p is not None:
                    self._last_text_eot = float(p)
            except Exception as e:  # noqa: BLE001
                log.debug("rolling text eot failed: %s", e)
        await self._start_spec()

    # ----------------------------------------------------------- speculative
    def _spec_tts_allowed(self) -> bool:
        """只有在用户已经停下（ARMED / 静音够久）时才允许投机合成。

        说话期间也合成的话，一轮对话会发出好几个合成请求，GPU 串行排队，
        最后那个（文本最准、真正会被用的）反而被堵在后面。
        """
        if not getattr(self.cfg.turn, "speculative_tts", True):
            return False
        if self._spec_tts_inflight:
            return False
        if (
            self.turn.state == State.ARMED
            or self.turn.silence_ms >= getattr(self.cfg.turn, "speculative_early_ms", 40)
        ):
            return True
        # 还在说，但文本判停认为这句已经说完了：提前合成，抢在 COMMIT 之前把音频备好
        thr = getattr(self.cfg.turn, "spec_tts_text_eot", 0.0)
        return bool(thr) and self._last_text_eot >= thr

    def _hi_armed_tts_allowed(self, eot_refresh: bool) -> bool:
        """印地语只对端点预览那一次投机合成：文本和 COMMIT 定稿同源，停顿被推翻时整轮取消。"""
        return (
            eot_refresh
            and self._hi_armed_spec_tts
            and self._hi_llm_refresh_enabled()
            and self.turn.state == State.ARMED
            and not self._spec_tts_inflight
        )

    def _hi_llm_refresh_enabled(self) -> bool:
        return (
            self._hi_refresh_spec_on_eot
            and self.lang == "hi"
            and self.cfg.turn.speculative
            and not self.cfg.turn.speculative_tts
        )

    def _spec_turn_current(self, turn_metrics: TurnMetrics, *, eot_refresh: bool) -> bool:
        states = (State.ARMED,) if eot_refresh else (State.LISTENING, State.ARMED)
        return (
            not self._closed
            and self._collecting
            and self.metrics is turn_metrics
            and not turn_metrics.t_commit
            and self.turn.state in states
        )

    async def _start_spec(
        self, *, preview_text: Optional[str] = None,
        preview_metrics: Optional[TurnMetrics] = None,
        stable: bool = False,
        arm_tts: bool | None = None,
        observed_at: float = 0.0,
    ):
        eot_refresh = preview_metrics is not None and not stable
        guarded = self._hi_llm_refresh_enabled()
        if not self.cfg.turn.speculative and not stable:
            return
        if stable:
            if not self._hi_stable_reply or self.lang != "hi":
                return
            if not self._spec_turn_current(self.metrics, eot_refresh=False):
                return
        elif eot_refresh and not guarded:
            return
        turn_metrics = self.metrics if stable or not eot_refresh else preview_metrics
        if guarded and not stable and not self._spec_turn_current(turn_metrics, eot_refresh=eot_refresh):
            return
        async with self._spec_start_lock:
            if stable:
                if not self._spec_turn_current(self.metrics, eot_refresh=False):
                    return
                if (
                    observed_at
                    and self._spec is not None
                    and self._spec.started_at > observed_at
                ):
                    return
            elif guarded and not self._spec_turn_current(turn_metrics, eot_refresh=eot_refresh):
                return
            if preview_text is not None:
                text = preview_text.strip()
            elif eot_refresh:
                text = ""
            else:
                text = (await self._preview_text()).strip()
            if guarded and not stable:
                if not self._spec_turn_current(turn_metrics, eot_refresh=eot_refresh):
                    return
                text = _repair_user_text(text, self.lang)
            if not text:
                return
            if eot_refresh and _norm(text) != _norm(_repair_user_text(self._preview[1], self.lang)):
                # 等锁期间可能已有更新的 Whisper 预览，不能退回旧文本。
                return
            if _norm(text) == _norm(self._spec_text):
                # 文本没变，LLM 不用重跑；但如果这会儿刚允许合成，就用它已经生成好的
                # 首片段立刻开 TTS——LLM 等待时间为 0。
                spec = self._spec
                if spec is not None and spec.tts_task is None and (
                    self._spec_tts_allowed()
                    or self._hi_armed_tts_allowed(eot_refresh)
                    or arm_tts
                ):
                    spec.tts_task = asyncio.create_task(spec.tts_starter())
                    await self.send_json(
                        {"type": "log", "msg": "speculative TTS armed on buffered LLM output"}
                    )
                return
            if guarded:
                previous = self._spec
                # 只刷新尚未合成音频的 LLM；已开始 TTS 的投机保持原有生命周期。
                if previous is not None and previous.tts_task is not None:
                    return
                self._spec = None
                self._spec_text = ""
                if previous is not None and previous.task is not None:
                    if not previous.task.done():
                        previous.task.cancel()
                    await asyncio.shield(asyncio.gather(previous.task, return_exceptions=True))
                # 等 HTTP 流关闭期间可能 COMMIT、断线或开启了下一轮。
                if not self._spec_turn_current(turn_metrics, eot_refresh=eot_refresh):
                    return
                if eot_refresh and _norm(text) != _norm(_repair_user_text(self._preview[1], self.lang)):
                    return
            else:
                await self._cancel_spec()
            self._spec_text = text
            self._spec_started_at = time.monotonic()
            await self._launch_spec(
                text,
                arm_tts=bool(arm_tts) or self._hi_armed_tts_allowed(eot_refresh),
            )

    async def _launch_spec(self, text: str, *, arm_tts: bool = False):
        spec = SpecRun(prompt_text=text, started_at=time.monotonic())
        spec.first_cut_trace = self._new_first_cut_trace("spec")
        messages = self._reply_messages(text)
        do_tts = arm_tts or self._spec_tts_allowed()
        sr = getattr(self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate)
        spec.pcm_sr = sr

        async def run_llm():
            try:
                ctrl = ReplyControl(user_text=text, defer=True)
                spec.ctrl = ctrl
                async for d in self._spoken_stream(self.comps.llm.stream(messages), ctrl):
                    if not spec.first_token_at:
                        spec.first_token_at = time.monotonic()
                    async with spec.cond:
                        spec.deltas.append(d)
                        spec.cond.notify_all()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                spec.error = e
            finally:
                async with spec.cond:
                    spec.done = True
                    spec.cond.notify_all()

        async def run_tts():
            """等 LLM 吐出首句后立刻合成，与 EOT 等待重叠。"""
            buf = ""
            cache_spk = ""
            cache_style_emo = ""
            spec_cut_eot: dict[str, float] = {}
            try:
                async for d in spec.iter():
                    buf += d
                    if self.cfg.models.tts_impl == "voxcpm":
                        cut = await self._zh_tts_first_cut(buf, spec_cut_eot, spec.first_cut_trace)
                    elif self.cfg.models.tts_impl == "chatterbox":
                        cut = _chatterbox_first_cut(
                            buf, phrase_stream=self.lang == "hi" and self._hi_tts_phrase_stream,
                        )
                    else:
                        cut = _first_cut(buf)
                    if not cut:
                        continue
                    sent = strip_control(buf[:cut]).strip()
                    buf = buf[cut:]
                    if not sent or _SKIP_TTS.match(sent):
                        continue
                    spec.first_sent = sent
                    spec.sent_at = time.monotonic()
                    emo = spec.ctrl.emo if spec.ctrl else self._tts_emo
                    cache_spk, cache_style_emo = self.spk_id, self._style_emo(emo)
                    cached = self._frag_cache.get(sent, cache_spk, cache_style_emo)
                    if cached and any(len(chunk) >= 2 for chunk in cached):
                        # 这个片段之前投机过，音频直接拿来用
                        async with spec.pcm_cond:
                            spec.pcm_chunks.extend(cached)
                            spec.first_pcm_at = time.monotonic()
                            spec.pcm_cond.notify_all()
                        spec.tts_complete = True
                        await self.send_json(
                            {"type": "log", "msg": f"speculative TTS (cached): {sent}"}
                        )
                        break
                    # TTS 只有一块 GPU：同时挤进多个投机合成，谁都慢。让在跑的那个跑完
                    # （它的音频也会进缓存），本轮只记下片段文本。
                    if self._spec_tts_inflight:
                        await self.send_json(
                            {"type": "log", "msg": f"speculative TTS skipped (busy): {sent}"}
                        )
                        break
                    await self.send_json({"type": "log", "msg": f"speculative TTS: {sent}"})
                    self._spec_tts_inflight = True
                    cache_spk, cache_style_emo = self.spk_id, self._style_emo(emo)
                    t_req = time.monotonic()
                    spec.tts_requested_at = t_req
                    try:
                        async for chunk in self._tts(
                            sent,
                            instruct=tts_instruct(emo, self.cfg.models.persona_style, self.lang),
                            emotion=emo,
                        ):
                            if len(chunk) < 2:
                                continue
                            if not spec.first_pcm_at:
                                spec.first_pcm_at = time.monotonic()
                                log.info(
                                    "[%s] spec tts: queue %.0fms + first pcm %.0fms for %r",
                                    self.sid, (t_req - spec.sent_at) * 1000,
                                    (spec.first_pcm_at - t_req) * 1000, sent[:20],
                                )
                            async with spec.pcm_cond:
                                spec.pcm_chunks.append(chunk)
                                spec.pcm_cond.notify_all()
                        spec.tts_complete = bool(spec.pcm_chunks)
                    finally:
                        self._spec_tts_inflight = False
                    break
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                spec.tts_error = e
                log.warning("speculative TTS failed: %s", e)
            finally:
                async with spec.pcm_cond:
                    spec.tts_done = True
                    spec.pcm_cond.notify_all()
                # 即使这次投机的整句转写没命中，片段音频也留给真实回复复用。
                # 只缓存完整合成的片段：被取消的是截断音频，复用会听出断字。
                if (
                    not spec.abandoned
                    and spec.tts_complete
                    and spec.first_sent
                    and spec.pcm_chunks
                ):
                    self._frag_cache.put(spec.first_sent, spec.pcm_chunks, cache_spk, cache_style_emo)

        spec.task = asyncio.create_task(run_llm())
        spec.tts_starter = run_tts
        if do_tts:
            spec.tts_task = asyncio.create_task(run_tts())
        self._spec = spec
        await self.send_json({"type": "log", "msg": f"speculative LLM started on: {text}"})

    def _abandon_spec(self, spec: SpecRun) -> None:
        """这次停顿被推翻。正在合成的不要再写入缓存，已经写入的也丢掉。"""
        spec.abandoned = True
        if spec.first_sent:
            self._frag_cache.drop_text(spec.first_sent)

    def _cancel_spec_nowait(self):
        """只发取消信号，不等回收：帧回调里不能被 HTTP 流关闭卡住。"""
        spec, self._spec = self._spec, None
        self._spec_text = ""
        if spec is None:
            return
        self._abandon_spec(spec)
        for t in (spec.tts_task, spec.task):
            if t and not t.done():
                t.cancel()

    async def _cancel_spec(self):
        spec, self._spec = self._spec, None
        self._spec_text = ""
        if spec is None:
            return
        self._abandon_spec(spec)
        for t in (spec.tts_task, spec.task):
            if t and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    # ---------------------------------------------------------------- commit
    async def _commit(self):
        self.metrics.t_commit = time.monotonic()
        self.metrics.t_speech_end = self._last_speech_at or self.metrics.t_commit
        self._collecting = False
        # 先拿走本回合音频再把识别丢到后台。下一帧若是后半句，会 start() 清掉
        # ASR 缓冲；这里留下的快照才是这一轮真正要识别的声音。
        turn_audio = self._turn_audio
        self._turn_audio = []
        audio = np.concatenate(turn_audio) if turn_audio else None
        asyncio.create_task(self._commit_async(
            audio, endpoint_preview=self._reusable_endpoint_text(), input_metrics=self.metrics))

    def _reusable_endpoint_text(self) -> Optional[asyncio.Future]:
        """本次停顿的端点预览（可能仍在解码）；预览之后 VAD 再没听到语音时，它就是整段转写。"""
        zh = self.lang == "zh" and self._endpoint_text is not None
        hi = self._hi_reuse_endpoint_text and self.lang == "hi" and self._endpoint_text is not None
        if not (zh or hi):
            return None
        metrics, speech_at, pending = self._endpoint_text
        if metrics is not self.metrics or speech_at != self._last_speech_at:
            return None
        return pending

    async def _commit_async(
        self, audio: np.ndarray | None = None, *, endpoint_preview: Optional[asyncio.Future] = None,
        input_metrics: Optional[TurnMetrics] = None,
    ):
        input_metrics = self.metrics if input_metrics is None else input_metrics
        try:
            # 中文停顿稿已缓存时直接复用；未缓存则识别提交时截取的整段音频。
            # 旧 FunASR 配置仍支持流式和离线二遍。
            endpoint_text = ""
            if endpoint_preview is not None:
                try:
                    endpoint_text = (await asyncio.wait_for(asyncio.shield(endpoint_preview), 3.0)).strip()
                except Exception:  # noqa: BLE001
                    endpoint_text = ""
            # 中文停顿稿已是本轮定稿，交卷时不再占一次 ASR。
            zh_reused = self.lang == "zh" and bool(endpoint_text)
            stream_task = None
            if endpoint_text:
                log.info("[%s] asr reuse endpoint preview %r", self.sid, endpoint_text[:80])
            elif audio is not None and hasattr(self.asr, "transcribe_pcm"):
                stream_task = asyncio.create_task(self.asr.transcribe_pcm(audio))
            else:
                stream_task = asyncio.create_task(self.asr.finish())
            final_task = None
            if (
                not zh_reused
                and audio is not None
                and getattr(self.comps, "asr_final", None) is not None
            ):
                final_task = asyncio.create_task(asyncio.to_thread(self.comps.asr_final, audio))
            streamed = (await stream_task).strip() if stream_task is not None else endpoint_text
            final = streamed
            if final_task is not None:
                try:
                    refined = (await final_task).strip()
                except Exception as exc:  # noqa: BLE001
                    log.warning("[%s] asr final-pass failed: %s", self.sid, exc)
                    refined = ""
                if refined:
                    chosen = pick_asr_text(streamed, refined)
                    if _norm(chosen) != _norm(streamed):
                        log.info("[%s] asr final-pass %r <- stream %r", self.sid, chosen[:80], streamed[:80])
                    elif _norm(chosen) != _norm(refined):
                        log.info("[%s] asr keep stream %r over final %r", self.sid, streamed[:80], refined[:80])
                    final = chosen
            self.metrics.t_asr_final = time.monotonic()
            repaired = _repair_user_text(final, self.lang)
            if repaired != final:
                log.info("[%s] asr repair %r <- %r", self.sid, repaired[:80], final[:80])
                final = repaired
            log.info("[%s] asr_final %r (%.1fs)", self.sid, final[:80], self.turn.turn_speech_ms / 1000.0)
            self._heard_transcript(input_metrics, final, final=True)
            await self.send_json({"type": "asr_final", "text": final})
            self._translate_later("user", final)

            if not final or _is_asr_fragment(final, self.lang):
                await self._cancel_spec()
                self.turn.on_bot_done()
                await self.send_json({
                    "type": "log",
                    "msg": "empty or fragment transcript, back to listening",
                })
                if final:
                    log.info("[%s] drop asr fragment %r", self.sid, final[:40])
                return

            spec = self._spec
            self._spec = None
            if spec is not None and _spec_matches(spec.prompt_text, final) and spec.error is None:
                self.metrics.speculative_hit = True
                if spec.ctrl is not None:
                    # 转写定稿：按最终文本重算动作，并解除延迟，让还在流的控制块能落地。
                    spec.ctrl.rebind(final)
                    spec.ctrl.defer = False
                    # 用户点名的动作不靠模型标签。标签改到台词后面之后，先把动作定下来。
                    if not spec.ctrl.ready and explicit_action(final):
                        spec.ctrl._mark_ready(explicit_action(final))
                if spec.tts_task is None and spec.tts_starter is not None:
                    # 投机时还没允许合成（说话期间），到这里必然可以了
                    spec.tts_task = asyncio.create_task(spec.tts_starter())
                n_pcm = len(spec.pcm_chunks)
                await self.send_json(
                    {
                        "type": "log",
                        "msg": f"speculative hit: reusing LLM"
                        + (f" + {n_pcm} TTS chunks" if n_pcm or spec.first_sent else ""),
                    }
                )
            else:
                if spec is not None:
                    log.info(
                        "[%s] speculative miss: %r != %r%s", self.sid,
                        spec.prompt_text[:80], final[:80],
                        f" (error: {spec.error})" if spec.error is not None else "",
                    )
                    await self.send_json(
                        {"type": "log", "msg": f"speculative miss: '{spec.prompt_text}' != '{final}'"}
                    )
                    if spec.tts_task is None:
                        # 没启动过 TTS 的投机没有可认领音频。先关闭旧 LLM 请求，
                        # 避免它在正式回复期间继续占用同卡推理资源。
                        self._pending_frag = None
                        if spec.task is not None:
                            if not spec.task.done():
                                spec.task.cancel()
                            await asyncio.gather(spec.task, return_exceptions=True)
                    else:
                        # 已启动的首片段合成仍可能与正式回复相同，保留给 consume。
                        self._pending_frag = spec
                spec = None

            self._reply_task = asyncio.create_task(self._run_reply(final, spec))
        except Exception as e:  # noqa: BLE001
            log.exception("commit failed: %s", e)
            self.turn.on_bot_done()

    def _new_first_cut_trace(self, stage: str) -> FirstCutTrace:
        self._first_cut_attempt_seq += 1
        return FirstCutTrace(
            f"{self.metrics.turn_seq}:{self._first_cut_attempt_seq}:{stage}",
            self.metrics.turn_seq,
        )

    async def _zh_tts_first_cut(
        self, buf: str, cache: dict[str, float], trace: Optional[FirstCutTrace] = None,
    ) -> int:
        """VoxCPM 首片。中文：句号 / 逗号过语义分 / 8 字。印地语：只按 ।!? 或逗号+Namo。"""
        if self.lang == "hi":
            if (self._hi_voxcpm_shadow and trace is not None
                    and trace.turn_seq == self.metrics.turn_seq
                    and self.cfg.models.tts_impl == "voxcpm" and not trace.shadow_at):
                shadow, kind = _hi_voxcpm_shadow_cut(buf)
                if shadow:
                    trace.shadow_at = time.monotonic()
                    trace.shadow_kind = kind
                    log.info("[%s] first_cut_shadow %s", self.sid, json.dumps({
                        "event": "first_cut_shadow", "sid": self.sid,
                        "turn_seq": trace.turn_seq, "attempt_id": trace.attempt_id,
                        "kind": kind,
                        "text": strip_control(buf[:shadow]).strip(),
                        "monotonic_ns": time.monotonic_ns(),
                    }, ensure_ascii=False, separators=(",", ":")))
            if self._hi_voxcpm_early_comma:
                early_cut, early_core = _hi_early_comma_candidate(buf)
                if early_cut and _hi_comma_ready(early_core) and _hi_early_comma_safe(early_core):
                    self._mark_hi_first_cut(buf, early_cut, trace)
                    return early_cut
            hard = _voxcpm_hard_cut(buf)
            if hard:
                self._mark_hi_first_cut(buf, hard, trace)
                return hard
            cut, core = _voxcpm_comma_candidate(buf)
            if not cut or not _hi_comma_ready(core):
                return 0
        else:
            hard = _voxcpm_hard_cut(buf)
            if hard:
                return hard
            cut, core = _voxcpm_comma_candidate(buf)
            if not cut:
                return _voxcpm_len_cut(buf)
        if core not in cache:
            score = _heuristic_score(core)
            eot = self.comps.text_eot
            if eot is not None:
                try:
                    scored = await eot.predict(core)
                    if scored is not None:
                        score = float(scored)
                except Exception as exc:
                    log.debug("[%s] tts first-cut eot failed: %s", self.sid, exc)
            cache[core] = score
        thr = float(getattr(self.cfg.turn, "eot_threshold", 0.55) or 0.55)
        if cache[core] >= thr:
            log.info("[%s] tts first-cut comma %r eot=%.2f", self.sid, core, cache[core])
            if self.lang == "hi":
                self._mark_hi_first_cut(buf, cut, trace)
            return cut
        return 0

    def _mark_hi_first_cut(self, buf: str, cut: int, trace: Optional[FirstCutTrace]) -> None:
        if (not self._hi_voxcpm_shadow or trace is None or trace.actual_at
                or trace.turn_seq != self.metrics.turn_seq):
            return
        trace.actual_at = time.monotonic()
        self.metrics.t_first_cut_shadow = trace.shadow_at
        self.metrics.t_first_cut_actual = trace.actual_at
        self.metrics.first_cut_shadow_kind = trace.shadow_kind
        lead_ms = int((trace.actual_at - trace.shadow_at) * 1000) if trace.shadow_at else None
        log.info("[%s] first_cut_actual %s", self.sid, json.dumps({
            "event": "first_cut_actual", "sid": self.sid,
            "turn_seq": trace.turn_seq, "attempt_id": trace.attempt_id,
            "shadow_lead_ms": lead_ms,
            "text": strip_control(buf[:cut]).strip(),
            "monotonic_ns": time.monotonic_ns(),
        }, ensure_ascii=False, separators=(",", ":")))

    # ----------------------------------------------------------------- reply
    async def _run_reply(self, user_text: str, spec: Optional[SpecRun]):
        await self._cut_lingering_playback("new reply")
        last = self.history[-1] if self.history else None
        if last and last.get("role") == "user" and _norm(last.get("content") or "") == _norm(user_text):
            log.info("[%s] skip duplicate user turn %r", self.sid, user_text[:40])
        else:
            self.history.append({"role": "user", "content": user_text})
        self._tts_instruct = tts_instruct(
            spec.ctrl.emo if spec and spec.ctrl else "calm",
            self.cfg.models.persona_style,
            self.lang,
        )
        self._tts_emo = spec.ctrl.emo if spec and spec.ctrl else "calm"
        if spec and spec.ctrl:
            await self._apply_reply_control(spec.ctrl)
        full: list[str] = []
        sent_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self._audio_sent_sec = 0.0
        first_audio_sent = False
        avatar_reply = self.comps.avatar is not None
        avatar_feed_q: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
        avatar_play_q: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
        avatar_start_lock = asyncio.Lock()
        avatar_start_task: Optional[asyncio.Task] = None
        avatar_feed_task: Optional[asyncio.Task] = None
        avatar_event_task: Optional[asyncio.Task] = None
        avatar_run_id: Optional[str] = None
        avatar_sr = int(getattr(
            self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate
        ))

        avatar_live = self._live_avatar()
        live_turn = None

        async def cancel_avatar_pipeline() -> None:
            tasks = tuple(
                task
                for task in (avatar_start_task, avatar_feed_task, avatar_event_task)
                if task is not None
            )
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        async def ensure_avatar_started():
            nonlocal avatar_run_id, avatar_feed_task, avatar_event_task, live_turn
            if not avatar_reply:
                return None
            async with avatar_start_lock:
                if avatar_run_id is not None or live_turn is not None:
                    return avatar_run_id
                if avatar_event_task is not None:
                    return None
                if avatar_live is not None:
                    delay = 0.4
                    while live_turn is None:
                        try:
                            if avatar_live.sid != self.sid:
                                await avatar_live.attach_session(
                                    sid=self.sid,
                                    send_json=self.send_json,
                                    send_bytes=self.send_bytes,
                                    on_playback_start=self._on_live_playback_start,
                                    on_timing=self._on_live_timing,
                                )
                            live_turn = await avatar_live.begin_turn(avatar_play_q)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            log.warning("[%s] waiting for live avatar: %s", self.sid, exc)
                            await self.send_json({
                                "type": "avatar_status", "state": "waiting",
                                "run_id": avatar_live.run_id,
                            })
                            await self.send_json({"type": "log", "msg": "LiveAct 未就绪，等待数字人"})
                            await asyncio.sleep(delay)
                            delay = min(delay * 1.5, 2.0)

                    async def feed_live():
                        pending = bytearray()
                        # 凑够可见一截嘴的真音频再送；不够就等，不拿尾音垫嘴。
                        real_min = 0.80
                        if avatar_live is not None:
                            real_min = avatar_live._speech_real_min_sec()
                        target_bytes = int(avatar_sr * 2 * real_min)

                        async def _flush(force: bool = False) -> None:
                            if not pending:
                                return
                            if not force and len(pending) < target_bytes:
                                return
                            take = bytes(pending)
                            del pending[:]
                            if len(take) % 2:
                                pending.extend(take[-1:])
                                take = take[:-1]
                            if not take or avatar_live.sid != self.sid:
                                return
                            await avatar_live.feed(take)

                        while True:
                            chunk = await avatar_feed_q.get()
                            if avatar_live.sid != self.sid:
                                return
                            if chunk is None:
                                await _flush(force=True)
                                if avatar_live.sid == self.sid:
                                    await avatar_live.end_turn()
                                return
                            pending.extend(chunk)
                            await _flush(force=False)

                    avatar_feed_task = asyncio.create_task(feed_live())
                    avatar_event_task = asyncio.create_task(
                        avatar_live.wait_turn_sent(live_turn)
                    )
                    return None
                delay = 0.4
                created = None
                while created is None:
                    try:
                        created = await self.comps.avatar.create_stream_run()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        log.warning("[%s] waiting for LiveAct stream run: %s", self.sid, exc)
                        await self.send_json({"type": "avatar_status", "state": "waiting"})
                        await self.send_json({"type": "log", "msg": "LiveAct 未就绪，等待数字人"})
                        await asyncio.sleep(delay)
                        delay = min(delay * 1.5, 2.0)
                avatar_run_id = str(created["run_id"])
                self._avatar_run_id = avatar_run_id
                self._avatar_play_ready = asyncio.Event()
                await self.send_json({
                    "type": "avatar_status", "state": "streaming_audio",
                    "run_id": avatar_run_id,
                })

                async def feed_audio():
                    pending = bytearray()
                    target_bytes = int(avatar_sr * 2 * 0.20)
                    while True:
                        chunk = await avatar_feed_q.get()
                        if chunk is None:
                            if pending:
                                await self.comps.avatar.append_audio(
                                    avatar_run_id, bytes(pending), avatar_sr
                                )
                            await self.comps.avatar.finish_audio(avatar_run_id)
                            return
                        pending.extend(chunk)
                        if len(pending) >= target_bytes:
                            await self.comps.avatar.append_audio(
                                avatar_run_id, bytes(pending), avatar_sr
                            )
                            pending.clear()

                avatar_feed_task = asyncio.create_task(feed_audio())
                avatar_event_task = asyncio.create_task(
                    self._consume_stream_avatar(
                        avatar_run_id, avatar_sr, avatar_play_q
                    )
                )
                return avatar_run_id

        async def produce():
            nonlocal avatar_start_task
            buf = ""
            sent_any = False
            first_cut_eot: dict[str, float] = {}
            first_cut_trace = spec.first_cut_trace if spec is not None else self._new_first_cut_trace("live")
            whole_sentence_tts = self.cfg.models.tts_impl == "chatterbox"
            # VoxCPM 没有上一段的声学上下文。按逗号或从缓冲中间切开，听起来就是两段硬接。
            voxcpm_sentence = self.cfg.models.tts_impl == "voxcpm"

            async def queue_sentence(sent: str) -> None:
                nonlocal avatar_start_task
                if not self.metrics.t_first_sentence:
                    self.metrics.t_first_sentence = time.monotonic()
                    if self.lang == "hi" and voxcpm_sentence:
                        self._mark_hi_first_cut(sent, len(sent), first_cut_trace)
                # 首句已定、TTS 还在出首包：先 splice，让 WAN step0 和合成重叠。
                # 等首包 PCM 再 begin_turn 会把 truncate 堵在 liveact 关键路径上。
                if avatar_reply and avatar_live is not None and avatar_start_task is None:
                    avatar_start_task = asyncio.create_task(ensure_avatar_started())
                await sent_q.put(sent)

            try:
                if spec is not None:
                    source = spec.iter()
                else:
                    ctrl = ReplyControl(user_text=user_text)
                    source = self._spoken_stream(
                        self.comps.llm.stream(self._reply_messages(user_text)), ctrl
                    )
                async for d in source:
                    if not self.metrics.t_llm_first:
                        self.metrics.t_llm_first = spec.first_token_at if spec and spec.first_token_at else time.monotonic()
                    full.append(d)
                    buf += d
                    loop_at = repeated_phrase_end(buf)
                    if loop_at is not None:
                        overflow = len(buf) - loop_at
                        log.warning(
                            "[%s] llm repetition collapsed, drop %r",
                            self.sid, buf[loop_at:loop_at + 24],
                        )
                        buf = buf[:loop_at]
                        joined = "".join(full)
                        full[:] = [joined[: len(joined) - overflow]]
                        emit = d[:-overflow] if overflow < len(d) else ""
                    else:
                        emit = d
                    if emit:
                        await self.send_json({"type": "llm_delta", "text": emit})
                    if loop_at is not None:
                        break
                    # Non-persistent runs can use their audio-independent
                    # stage 0 while TTS prepares. A persistent run must keep
                    # generating real listening motion until the first PCM
                    # exists; begin_turn stops its idle feeder.
                    if avatar_reply and avatar_live is None and avatar_start_task is None:
                        avatar_start_task = asyncio.create_task(
                            ensure_avatar_started()
                        )
                    # 优先按句末硬切；中文首片逗号要过语义分才切，避免半句先合成。
                    while True:
                        if not sent_any:
                            # 首片段和投机 TTS 用同一个切点，否则投机播过的半句会被重念
                            if voxcpm_sentence:
                                cut = await self._zh_tts_first_cut(buf, first_cut_eot, first_cut_trace)
                            elif whole_sentence_tts:
                                cut = _chatterbox_first_cut(
                                    buf,
                                    phrase_stream=self.lang == "hi" and self._hi_tts_phrase_stream,
                                )
                            else:
                                cut = _first_cut(buf)
                            if cut:
                                raw, buf = buf[:cut], buf[cut:]
                                sent = strip_control(raw).strip()
                                if sent and not _SKIP_TTS.match(sent):
                                    sent_any = True
                                    await queue_sentence(sent)
                                continue
                            break
                        m = _SENT_END.search(buf)
                        if (
                            m is None
                            and not whole_sentence_tts
                            and not voxcpm_sentence
                            and len(buf) >= _SOFT_MIN_CHARS
                        ):
                            m = _SOFT_END.search(buf, 12)
                        force_min = 160 if whole_sentence_tts else _FORCE_MIN_CHARS
                        if m is None and not voxcpm_sentence and len(buf) >= force_min:
                            # LLM 长时间无标点：硬切一半，保证不堵死首包
                            cut = len(buf) // 2
                            sent, buf = buf[:cut], buf[cut:]
                            sent = strip_control(sent).strip()
                            if sent and not _SKIP_TTS.match(sent):
                                await queue_sentence(sent)
                            continue
                        if m is None:
                            break
                        sent, buf = buf[: m.end()], buf[m.end() :]
                        sent_any = True
                        sent = strip_control(sent).strip()
                        if sent and not _SKIP_TTS.match(sent):
                            await queue_sentence(sent)
                tail = strip_control(buf).strip()
                if tail and not _SKIP_TTS.match(tail):
                    await queue_sentence(tail)
            finally:
                await sent_q.put(None)

        async def consume():
            nonlocal first_audio_sent
            import base64

            sr = getattr(self.comps.tts, "sample_rate", self.cfg.models.tts_sample_rate)
            skip_sent = ""

            async def emit_pcm(chunk: bytes, _tts_t: float | None = None):
                nonlocal first_audio_sent, avatar_start_task
                if len(chunk) < 2:
                    return
                if avatar_reply and avatar_live is not None and avatar_start_task is None:
                    avatar_start_task = asyncio.create_task(ensure_avatar_started())
                if not first_audio_sent:
                    first_audio_sent = True
                    # 以真正下发到客户端的时刻为准（投机 TTS 只是提前算好）
                    self.metrics.t_tts_first = time.monotonic()
                    if spec is not None:
                        # 用这次真正复用的那轮投机的时间戳（滚动投机会跑很多轮）
                        self.metrics.t_spec_start = spec.started_at
                        self.metrics.t_spec_llm_first = spec.first_token_at
                        self.metrics.t_spec_sent = spec.sent_at
                        self.metrics.t_spec_tts_request = spec.tts_requested_at
                        self.metrics.t_spec_pcm = spec.first_pcm_at
                    if not avatar_reply:
                        self.turn.on_bot_speaking()
                        # metrics 必须先于 bot_speaking，避免客户端见 speaking 就收线丢指标
                        await self.send_json({"type": "metrics", **self._metrics_payload()})
                        await self.send_json({"type": "bot_speaking"})
                    else:
                        # TTS 已就绪；first_chunk / liveact 等口型到了再补一次
                        await self.send_json({"type": "metrics", **self._metrics_payload()})
                self._audio_sent_sec += len(chunk) / 2 / sr
                if avatar_reply:
                    aligned = chunk[: len(chunk) - (len(chunk) % 2)]
                    await avatar_feed_q.put(aligned)
                    hop = int(sr * 2 * 0.40)
                    if hop > 0 and len(aligned) > hop:
                        for i in range(0, len(aligned), hop):
                            piece = aligned[i : i + hop]
                            if len(piece) >= 2:
                                await avatar_play_q.put(piece)
                    else:
                        await avatar_play_q.put(aligned)
                else:
                    await self.send_json(
                        {
                            "type": "pcm",
                            "sr": sr,
                            "data": base64.b64encode(chunk).decode("ascii"),
                        }
                    )

            # COMMIT 命中：冲刷投机 TTS；等待首包过程中可继续收流。
            # 注意：进入时 first_sent 可能尚未就绪，flush 后再读 skip_sent。
            if spec is not None and self.metrics.speculative_hit and (
                not spec.tts_done or spec.pcm_chunks or spec.first_sent
            ):
                flush_task: asyncio.Task | None = None
                try:
                    spec_emitted = False

                    async def _flush_spec_pcm():
                        nonlocal spec_emitted
                        async for chunk in spec.iter_first_pcm():
                            if len(chunk) < 2:
                                continue
                            if not self.metrics.audio_source:
                                self.metrics.audio_source = "spec_pcm"
                            if not first_audio_sent:
                                self.metrics.first_sentence_source = "spec_pcm"
                            await emit_pcm(chunk)
                            spec_emitted = True

                    # 整句合成常常超过 2.5 秒。到点还没声音，才取消并改走正式合成。
                    # 已经播出的这一句不能取消：取消后正式合成会把同一句再念一遍。
                    flush_task = asyncio.create_task(_flush_spec_pcm())
                    await wait_for_claimed_audio(spec, flush_task, lambda: spec_emitted)
                    # GPU 忙时投机可能只记录了 first_sent 而没合成；正常结束
                    # 也不代表有声音。只去重已实际下发且完整生成的首句。
                    skip_sent = (spec.first_sent or "") if spec_emitted and spec.tts_complete else ""
                    if skip_sent:
                        await self.send_json(
                            {
                                "type": "log",
                                "msg": f"speculative TTS flushed ({len(spec.pcm_chunks)} chunks)",
                            }
                        )
                except asyncio.TimeoutError:
                    if spec_emitted and spec.first_sent:
                        # 这一句已经在播。再合成一次就会听成两遍。
                        skip_sent = spec.first_sent
                        log.warning(
                            "[%s] speculative TTS slow, not repeating %r",
                            self.sid, spec.first_sent[:24],
                        )
                    else:
                        log.warning("speculative TTS flush timeout, cancel & fallback")
                        skip_sent = ""
                    if not flush_task.done():
                        flush_task.cancel()
                        await asyncio.gather(flush_task, return_exceptions=True)
                    if spec.tts_task and not spec.tts_task.done():
                        spec.tts_task.cancel()
                        await asyncio.gather(spec.tts_task, return_exceptions=True)
                except asyncio.CancelledError:
                    # Both producer and consumer belong to this reply. Reap both
                    # before returning control to the new turn.
                    pending = [task for task in (flush_task, spec.tts_task)
                               if task is not None and not task.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise
                except Exception as e:  # noqa: BLE001
                    log.warning("flush speculative PCM failed: %s", e)
                    if spec_emitted and spec.first_sent:
                        skip_sent = spec.first_sent
                        log.warning(
                            "[%s] speculative TTS failed after audio started, not repeating %r",
                            self.sid, spec.first_sent[:24],
                        )
                    else:
                        skip_sent = ""
                    if flush_task is not None and not flush_task.done():
                        flush_task.cancel()
                        await asyncio.gather(flush_task, return_exceptions=True)
                    if spec.tts_task and not spec.tts_task.done():
                        spec.tts_task.cancel()

            while True:
                sent = await sent_q.get()
                if sent is None:
                    break
                if _SKIP_TTS.match(sent.strip()):
                    log.info("skip tts marker: %r", sent)
                    continue
                if skip_sent:
                    rest = _strip_spoken_prefix(sent, skip_sent)
                    if rest is not None:
                        # 投机已经把这段（或它的前缀）播出去了，只合成剩下的
                        skip_sent = ""
                        if not rest.strip():
                            continue
                        log.info("dedup spoken prefix, remaining %r", rest[:24])
                        sent = rest.strip()
                # 完整合成过的后续片段也可复用。开关关闭时保留只复用首片段的基线。
                if self._reuse_all_fragments or not first_audio_sent:
                    cached = self._frag_cache.get(sent, self.spk_id, self._style_emo())
                    if cached and any(len(chunk) >= 2 for chunk in cached):
                        if not first_audio_sent:
                            self.metrics.audio_source = "frag_cache"
                            self.metrics.first_sentence_source = "frag_cache"
                        await self.send_json(
                            {"type": "log", "msg": f"fragment cache hit: {sent}"}
                        )
                        for chunk in cached:
                            await emit_pcm(chunk)
                        continue
                # 投机整句没命中时，首片段音频仍可能已经合成好、或正在合成。
                if not first_audio_sent:
                    pend = self._pending_frag
                    if (
                        pend is not None
                        and pend.first_sent
                        and _norm(pend.first_sent) == _norm(sent)
                        and (pend.pcm_chunks or not pend.tts_done)
                    ):
                        self.metrics.audio_source = "pending_frag"
                        self.metrics.t_spec_start = pend.started_at
                        self.metrics.t_spec_sent = pend.sent_at
                        self.metrics.t_spec_tts_request = pend.tts_requested_at
                        await self.send_json(
                            {"type": "log", "msg": f"claiming in-flight fragment: {sent}"}
                        )
                        try:
                            pending_emitted = False

                            async def _flush_pend():
                                nonlocal pending_emitted
                                async for chunk in pend.iter_first_pcm():
                                    if len(chunk) < 2:
                                        continue
                                    if not first_audio_sent:
                                        self.metrics.first_sentence_source = "pending_frag"
                                    await emit_pcm(chunk)
                                    pending_emitted = True

                            await asyncio.wait_for(_flush_pend(), timeout=1.5)
                            self._pending_frag = None
                            if pending_emitted and pend.tts_complete:
                                continue
                        except Exception as e:  # noqa: BLE001
                            log.warning("claim in-flight fragment failed: %s", e)
                    self.metrics.audio_source = "live"
                live: list[bytes] = []
                # Voice/persona controls can arrive while synth is yielding.
                # Store PCM under the identity used by this request.
                cache_spk, cache_style_emo = self.spk_id, self._style_emo()
                measure_request = not first_audio_sent and not self.metrics.t_tts_request
                if not first_audio_sent:
                    self.metrics.first_sentence_source = "live"
                if measure_request:
                    self.metrics.t_tts_request = time.monotonic()
                async for chunk in self._tts(sent, preempt=True):
                    if len(chunk) < 2:
                        continue
                    if measure_request and not self.metrics.t_tts_response_first_pcm:
                        self.metrics.t_tts_response_first_pcm = time.monotonic()
                    live.append(chunk)
                    await emit_pcm(chunk)
                if live:
                    self._frag_cache.put(sent, live, cache_spk, cache_style_emo)
        reply_tasks: tuple[asyncio.Task, asyncio.Task] = (
            asyncio.create_task(produce()),
            asyncio.create_task(consume()),
        )
        try:
            await asyncio.gather(*reply_tasks)
            text = strip_control("".join(full))
            loop_at = repeated_phrase_end(text)
            if loop_at is not None:
                text = text[:loop_at].rstrip()
            self.history.append({"role": "assistant", "content": text})
            log.info("[%s] llm_done %r", self.sid, text[:80])
            await self.send_json({"type": "llm_done", "text": text})
            self._translate_later("bot", text)
            if avatar_reply and first_audio_sent:
                if avatar_start_task is None:
                    avatar_start_task = asyncio.create_task(
                        ensure_avatar_started()
                    )
                await avatar_start_task
                await avatar_feed_q.put(None)
                await avatar_play_q.put(None)
                if avatar_feed_task is not None:
                    await avatar_feed_task
                if avatar_event_task is not None:
                    await avatar_event_task
            elif live_turn is not None and avatar_live is not None:
                # Turn opened on the first LLM delta but no speech followed.
                await cancel_avatar_pipeline()
                live_turn.started.set()
                await avatar_live.end_turn()
            # produce/consume 已结束，头像路径也已等到音画下发。字幕任务此时
            # 才排队，用户和回复译文串行生成，避免拖慢同卡上的首句 TTS。
            final_metrics = self._metrics_payload()
            await self.send_json({"type": "metrics", "final": True, **final_metrics})
            log.info("[%s] latency %s", self.sid, json.dumps({
                "event": "turn_latency", "sid": self.sid, "lang": self.lang,
                "status": "reply_done", **final_metrics,
            }, ensure_ascii=False, separators=(",", ":")))
            self._flush_translations()
            await self.send_json({"type": "bot_done", "audio_sec": round(self._audio_sent_sec, 2)})
            if not first_audio_sent:
                self.turn.on_bot_done()
            else:
                # 客户端会在播完后发 playback_done；这里兜底一个定时器
                self._bot_done_timer = asyncio.create_task(self._bot_done_fallback(self._audio_sent_sec + 1.0))
        except asyncio.CancelledError:
            for task in reply_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*reply_tasks, return_exceptions=True)
            await cancel_avatar_pipeline()
            if avatar_run_id and self.comps.avatar is not None:
                await self.comps.avatar.cancel(avatar_run_id)
            if live_turn is not None and avatar_live is not None:
                # Keep the persistent run; just stop this turn's audio and
                # park the generator (must finish even though we are cancelled).
                await asyncio.shield(avatar_live.interrupt())
            # 已经说出口的回复留下，挡住下一句和旧问题合并。几乎没播出的半截丢掉。
            text = strip_control("".join(full))
            if _keeps_turn(text) and first_audio_sent and self._audio_sent_sec >= 0.6:
                self.history.append({"role": "assistant", "content": text})
            elif self.history and self.history[-1].get("role") == "user":
                log.info("[%s] drop incomplete interrupted reply %r", self.sid, text[:40])
            await self.send_json({"type": "log", "msg": "reply interrupted"})
            raise
        except Exception as e:  # noqa: BLE001
            for task in reply_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*reply_tasks, return_exceptions=True)
            await cancel_avatar_pipeline()
            if avatar_run_id and self.comps.avatar is not None:
                await self.comps.avatar.cancel(avatar_run_id)
            if live_turn is not None and avatar_live is not None:
                await asyncio.shield(avatar_live.interrupt())
            log.exception("reply failed")
            await self.send_json({"type": "log", "msg": f"reply failed: {e}"})
            self.turn.on_bot_done()

    async def _bot_done_fallback(self, delay: float):
        await asyncio.sleep(delay)
        await self._finish_playback(from_fallback=True)

    async def _finish_playback(self, *, from_fallback: bool = False):
        """Leave SPEAKING once this sentence is done (or the safety timer fires)."""
        if self._open_playback_id:
            if self._playback_is_early() and not from_fallback:
                log.info(
                    "[%s] ignore early playback_done (%.2fs into %.2fs audio)",
                    self.sid,
                    time.monotonic() - self._speak_started_at,
                    self._audio_sent_sec,
                )
                return
        elif not from_fallback:
            return
        was_speaking = self.turn.state == State.SPEAKING
        self._mark_playback_closed()
        if self._reply_task is None or self._reply_task.done():
            self.turn.on_bot_done()
        if from_fallback and was_speaking:
            log.info("[%s] playback fallback → listening", self.sid)
            live = self._avatar_live
            if live is not None:
                asyncio.create_task(live.resume_idle())
            else:
                await self.send_json({
                    "type": "avatar_status",
                    "state": "idle",
                    "run_id": None,
                })

    async def _cancel_reply(self, reason: str):
        self._cancel_translations()
        try:
            await self._cancel_spec()
            if self._bot_done_timer and not self._bot_done_timer.done():
                self._bot_done_timer.cancel()
            task, self._reply_task = self._reply_task, None
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
                log.info("[%s] reply cancelled: %s", self.sid, reason)
        finally:
            # 旧回复可能在等待投机任务退出时完成，并重新排入字幕。
            self._cancel_translations()

    async def close(self):
        self._cancel_translations()
        self._cancel_listen_cue()
        if self._closed:
            return
        self._closed = True
        await self._cancel_reply("close")
        live, self._avatar_live = self._avatar_live, None
        if live is not None:
            # Keep the GPU run; only drop this websocket.
            try:
                await asyncio.wait_for(live.detach_session(self.sid), timeout=8.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] live avatar detach failed: %s", self.sid, exc)
        else:
            await self._cancel_avatar("session closed")
        if self._eot_task and not self._eot_task.done():
            self._eot_task.cancel()
