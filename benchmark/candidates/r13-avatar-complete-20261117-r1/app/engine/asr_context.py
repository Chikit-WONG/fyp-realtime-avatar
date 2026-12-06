"""Conservative per-turn hints for noisy speech-recognition transcripts."""
from __future__ import annotations

import re

_FILLERS = ("呃", "啊", "嗯", "那个", "就是", "然后", "我们", "这个")
_FILLERS_HI = (
    "उम", "अरे", "मतलब", "वो", "फिर", "तो", "ये", "हाँ", "नहीं",
)
_HIGH_RISK = re.compile(
    r"密码|验证码|账号|帐号|银行卡|转账|地址|身份证|手机号|打赏|钱|"
    r"\b(?:password|passcode|otp|pin|cvv|account|bank|upi|address|money)\b|"
    r"पासवर्ड|ओटीपी|पिन|सीवीवी|खाता|बैंक|यूपीआई|एड्रेस|पैसा|पैसे",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z\u0900-\u097f\u4e00-\u9fff]")
_VOCAL_ACK = re.compile(
    r"^[哼嗯唔呃啊]+[，,\s]*(?P<ack>(?:我)?(?:懂(?:你(?:的)?意思)?|明白(?:你(?:的)?意思)?|知道)了)[。.!！\s]*$"
)
_QUESTION = re.compile(
    r"[?？]|什么|怎么|哪|谁|多少|几|是不是|能不能|可不可以|吗|么|呢|"
    r"क्या|कैसे|कौन|कब|कहाँ|क्यों|कितना"
)
_SHORT_COMPLETE = frozenset(
    (
        "嗯", "哦", "好", "行", "是啊", "对", "真的", "不知道", "没事",
        "谢谢", "拜拜", "晚安", "你好", "在吗",
        "हाँ", "नहीं", "ठीक", "अच्छा", "धन्यवाद", "नमस्ते", "माफ़ करें",
    )
)
_BASE_HINT = (
    "The transcript may contain a homophone, clipping or punctuation error. "
    "Use earlier turns and the likely intent before answering. If a term is "
    "clearly inconsistent with the conversation, silently infer the intended "
    "meaning instead of repeating the odd term or asking the user to start over."
)


def _has_repeated_phrase(text: str) -> bool:
    """Find an adjacent six-character phrase repeated inside one ASR result."""
    compact = re.sub(r"\s+", "", text)
    min_size = 6
    for size in range(min_size, min(24, len(compact) // 2) + 1):
        for start in range(len(compact) - size * 2 + 1):
            phrase = compact[start:start + size]
            if (len(set(phrase)) >= 3 and _WORD.search(phrase)
                    and compact.startswith(phrase, start + size)):
                return True
    return False


def reply_text(text: str, language: str = "") -> str:
    """Interpret a complete neutral ack for the LLM, never mutate ASR/history.

    Only ambiguous leading vocalizations on an entire acknowledgement match.
    Questions, quoted speech, explicit anger, facts and additional clauses stay
    byte-for-byte intact. This is a conservative intent view, not a new ASR final.
    """
    match = _VOCAL_ACK.fullmatch(text.strip()) if (language or '').lower() in {'', 'zh'} else None
    return match['ack'] if match else text


def reply_hint(text: str, language: str = "") -> str:
    """Return a short system hint only when the transcript shape warrants it."""
    value = (text or "").strip()
    if not value:
        return ""
    hints: list[str] = [_BASE_HINT]
    if (language or '').lower() in {'', 'zh'}:
        if _VOCAL_ACK.fullmatch(value):
            hints.append(
                "本轮为理解确认的短应答，接着上一话题自然说点内容，不质问或强行追问。"
            )
    if _has_repeated_phrase(value):
        hints.append(
            "本轮转写有相邻重复片段，这是识别重复；只按用户说了一次理解，"
            "不要提语音卡顿、重复或听不清。"
        )
    fillers = _FILLERS + _FILLERS_HI if (language or "").lower() == "hi" else _FILLERS
    letters = sum(1 for char in value if _WORD.match(char))
    if letters >= 45 and sum(value.count(word) for word in fillers) >= 4:
        hints.append(
            "本轮转写较长且口语噪声多；抓整体意图和情绪，不要逐项复述术语，"
            "也不要把每个可疑词都当成事实。"
        )
    if (3 <= letters <= 6 and value not in _SHORT_COMPLETE
            and not _QUESTION.search(value) and len(set(value)) > 1):
        hints.append(
            "本轮可能只是半句；结合上一轮推测它承接的事情并直接回应，"
            "不要追问“话没说完”或要求整句重说。"
        )
    if _HIGH_RISK.search(value):
        hints.append(
            "最新转写含密码、验证码、账号、地址或钱财等高风险词；"
            "不要复述或索取，按最可能的安全意图回应，必要时只确认一个关键点。"
        )
    return "\n".join(hints)
