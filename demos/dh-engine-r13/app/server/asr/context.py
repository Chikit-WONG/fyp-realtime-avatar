"""ASR 短偏置：中文热词；印地语不灌 prompt。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..llm.control import strip_control

_INTERRUPT = ("…（被打断）", "（被打断）", "[interrupted]")
_MAX_PROMPT_CHARS = 80
_MAX_HOTWORDS = 6
_MAX_HOTWORD_CHARS = 48

_ZH_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}|[0-9]{2,}")
_ZH_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_ZH_SUFFIX_RE = re.compile(
    r"[\u4e00-\u9fff]{2,4}(?:市|省|区|县|镇|国|公司|大学|学院|医院|银行|酒店|机场|园区|老师|同学|先生|小姐|博士)"
)
_ZH_SPLIT_RE = re.compile(
    r"记得|联系|告诉|"
    r"[的了是在有和与跟把被从到给让比就还都也我你他她它吗呢吧啊呀找去来叫]|"
    r"[，。！？,.!?；;：:\s]+"
)
_HI_TOKEN_RE = re.compile(
    r"[\u0900-\u097f]{2,12}"
    r"|[A-Za-z][A-Za-z'\-]{2,}"
    r"|[0-9]{2,}"
)
_ZH_STOP = {
    "我们", "你们", "他们", "自己", "什么", "怎么", "一下", "这个", "那个",
    "没有", "可以", "因为", "所以", "但是", "如果", "还是", "已经", "现在",
    "今天", "明天", "然后", "就是", "这样", "那样", "一个", "不是", "知道",
    "觉得", "喜欢", "需要", "应该", "问题", "时候", "东西", "地方", "朋友",
    "谢谢", "你好", "请问", "哈哈", "嗯嗯", "下周", "对了", "会还开",
    "地图", "地方",
}
_EN_STOP = {
    "the", "and", "you", "are", "was", "were", "have", "has", "had",
    "this", "that", "with", "for", "not", "but", "what", "how", "why",
    "yes", "yeah", "okay", "just", "from",
}
_HI_STOP = {
    "है", "हैं", "था", "थी", "थे", "मैं", "तुम", "यह", "वो", "वह",
    "और", "का", "की", "के", "में", "से", "को", "भी", "ही", "नहीं",
    "क्या", "कैसे", "अगर", "तो", "एक", "मेरा", "मेरी", "मेरे", "नाम",
    "रहता", "रहती", "रहते", "रहा", "रहे", "हूँ", "हो", "हूं",
    "अच्छा", "अच्छी", "अच्छे", "बहुत", "यहाँ", "वहाँ", "यहां", "वहां",
    "नमस्ते", "नमस्कार", "ठीक", "जैसे", "लोग", "बात", "साथ", "बाद",
    "पहले", "अब", "हाँ", "हां", "जाने", "जाना", "जाते", "लगे", "लगा",
    "रहना", "होता", "होती", "होते", "कैसा", "कैसी", "कैसे", "कहाँ", "कहां",
}
_HI_STOP_ROMAN = {
    "hai", "hain", "tha", "thi", "the", "main", "mein", "tum", "yeh", "woh", "wo",
    "aur", "ka", "ki", "ke", "se", "ko", "bhi", "nahi", "nahin",
    "kya", "kaise", "agar", "to", "toh", "ek", "mera", "meri", "mere", "naam",
    "rahta", "rahti", "rahte", "rehta", "rehti", "rehte", "raha", "rahe", "rahi", "hoon", "hun", "ho",
    "accha", "achha", "acchi", "bahut", "yahan", "wahan", "namaste", "namaskar",
    "theek", "jaise", "log", "baat", "saath", "baad", "pehle", "ab", "haan", "han",
    "jaane", "jana", "jate", "lage", "laga", "rehna", "hota", "hoti", "hote",
    "kaisa", "kaisi", "kahan", "kahaan", "kar", "karta", "karte", "karo",
    "aaj", "kal", "mausam", "din", "raat", "achchha", "achcha", "phir", "kyun",
}


@dataclass(frozen=True)
class AsrBias:
    prompt: str = ""
    hotword: str = ""


def _spoken(text: str) -> str:
    out = strip_control(text or "")
    for mark in _INTERRUPT:
        out = out.replace(mark, "")
    return out.strip()


def _is_stop(token: str) -> bool:
    key = token.lower()
    return token in _ZH_STOP or token in _HI_STOP or key in _EN_STOP or key in _HI_STOP_ROMAN


def _last_spoken(messages: list[dict] | None, role: str) -> str:
    for msg in reversed(messages or []):
        if (msg.get("role") or "") != role:
            continue
        text = _spoken(msg.get("content") or "")
        if text:
            return text
    return ""


def _zh_tokens(text: str) -> list[str]:
    found: list[str] = []
    found.extend(_ZH_LATIN_RE.findall(text or ""))
    for match in _ZH_SUFFIX_RE.finditer(text or ""):
        found.append(match.group(0))
        head = (text or "")[max(0, match.start() - 2): match.start()]
        if len(head) == 2 and _ZH_CJK_RE.match(head):
            found.append(head)
    for part in _ZH_SPLIT_RE.split(text or ""):
        part = part.strip()
        if 2 <= len(part) <= 4:
            found.append(part)
    return found


def _dedup(words: list[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for tok in words:
        key = tok.lower()
        if not tok or _is_stop(tok) or key in seen:
            continue
        if any(stop in tok and stop != tok for stop in _ZH_STOP if len(stop) >= 2):
            continue
        if any(tok != other and tok in other for other in kept):
            continue
        kept = [other for other in kept if not (other != tok and other in tok)]
        seen.add(key)
        kept.append(tok)
    return kept


def _join_hotwords(words: list[str]) -> str:
    kept: list[str] = []
    used = 0
    for w in words:
        add = len(w) + (1 if kept else 0)
        if used + add > _MAX_HOTWORD_CHARS:
            break
        kept.append(w)
        used += add
        if len(kept) >= _MAX_HOTWORDS:
            break
    return " ".join(kept)


def _zh_hotwords(bot: str, user: str) -> list[str]:
    # 数字人上一句优先：用户下一句通常在回应里面的专名
    return _dedup(_zh_tokens(bot) + _zh_tokens(user))


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text or "")


def _hi_name_tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in _HI_TOKEN_RE.findall(text or ""):
        tok = raw.strip("।॥.!?…,، ")
        if _is_stop(tok):
            continue
        dev = _has_devanagari(tok)
        if len(tok) < 3:
            continue
        if not dev and not any(ch.isascii() and ch.isalpha() for ch in tok) and not tok.isdigit():
            continue
        out.append(tok)
    return out


def build_asr_bias(messages: list[dict] | None, lang: str | None = None) -> AsrBias:
    """中文：上一轮专名热词。印地语不灌 prompt。"""
    key = (lang or "").strip().lower()
    last_bot = _last_spoken(messages, "assistant")
    last_user = _last_spoken(messages, "user")
    if key in {"", "zh", "cn"}:
        return AsrBias(prompt="", hotword=_join_hotwords(_zh_hotwords(last_bot, last_user)))
    if key == "hi":
        return AsrBias()
    prompt = last_user
    if len(prompt) > _MAX_PROMPT_CHARS:
        prompt = prompt[:_MAX_PROMPT_CHARS].rsplit(" ", 1)[0] or prompt[:_MAX_PROMPT_CHARS]
    return AsrBias(prompt=prompt, hotword=_join_hotwords(_hi_name_tokens(last_user) + _hi_name_tokens(last_bot)))


def strip_prompt_leak(text: str, prompt: str) -> str:
    """Whisper 偶发把 initial_prompt 抄进输出，去掉前缀。"""
    spoken = (text or "").strip()
    seed = (prompt or "").strip()
    if not spoken or not seed:
        return spoken
    if spoken.startswith(seed):
        return spoken[len(seed):].lstrip(" ,，.。;；:：")
    return spoken
