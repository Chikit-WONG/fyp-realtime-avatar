"""LLM 回复里的情绪/动作控制标记。

标记格式是 ``[emo=happy act=smile]``。印地语先说台词，标记跟在后面；
中文仍可以标记开头。标记只驱动 TTS instruct 和 LiveAct prompt，不进历史、不念出来。
模型常会发明 shake / confused 等词，解析必须放宽，合成前再兜底剥括号。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import persona_style_tts

EMOTIONS = ("happy", "sad", "angry", "surprise", "gentle", "excited", "calm")
ACTIONS = (
    "none", "smile", "laugh", "coverlaugh", "nod", "shake", "wave", "bow", "heart", "wink", "think",
    "thumbsup", "clap", "peace", "ok", "salute",
)
NATURAL_ACTIONS = frozenset(("smile", "laugh", "coverlaugh", "nod", "shake", "think"))
# 模型常因「默认 none」漏掉小动作；按情绪补一个，并避开上一轮用过的。
EMO_NATURAL = {
    "happy": ("smile", "nod"),
    "excited": ("smile", "laugh"),
    "gentle": ("nod", "smile"),
    "sad": ("think", "nod"),
    "surprise": ("think", "smile"),
    "angry": ("shake", "think"),
    "calm": ("nod", "smile"),
}

# 任意 emo/act 取值，不限白名单
CTRL_RE = re.compile(
    r"[\[【]\s*emo\s*[=:：]\s*([^\s\]】,，;；]+)\s*[,，;；]?\s*act\s*[=:：]\s*([^\s\]】]+)\s*[\]】]",
    re.I,
)
LEADING_TAG_RE = re.compile(r"^(?:[\[【][^\]】]{0,120}[\]】][\s]*)+")
OPEN_TAG_RE = re.compile(r"^\s*[\[【]")
# LLM 偶发把旁白写进正文：（温柔地） / 用开心的语气说：
_PAREN_DIR_RE = re.compile(r"[（(][^）)]{0,20}[）)]")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\u2600-\u27BF"
    "\uFE0F"
    "\u200D"
    "]+"
)
_DIDNT_HEAR_RE = re.compile(r"सुनाई नहीं दिया|सुनाई नहीं दी|पूरी बात सुनाई नहीं")
_TONE_LEAD_RE = re.compile(
    r"^(?:请)?(?:用|带着).{0,12}(?:语气|口吻|情绪|声音)(?:说(?:话|着)?|道)?[：:，,.\s]*"
    r"|^(?:开心地|温柔地|难过地|伤心地|生气地|惊讶地|兴奋地|平静地|小声地|轻声|微笑着|叹了口气)"
    r"(?:说(?:着|道)?|道)?[：:，,.\s]*"
)

EMO_ALIAS = {
    "happy": "happy", "joy": "happy", "joyful": "happy", "glad": "happy",
    "开心": "happy", "高兴": "happy", "快乐": "happy",
    "sad": "sad", "unhappy": "sad", "cry": "sad",
    "难过": "sad", "伤心": "sad", "悲伤": "sad",
    "angry": "angry", "mad": "angry", "生气": "angry", "愤怒": "angry",
    "surprise": "surprise", "surprised": "surprise", "confused": "surprise",
    "shock": "surprise", "惊讶": "surprise", "困惑": "surprise", "疑惑": "surprise",
    "gentle": "gentle", "soft": "gentle", "温柔": "gentle",
    "excited": "excited", "兴奋": "excited",
    "calm": "calm", "neutral": "calm", "normal": "calm",
    "平静": "calm", "中性": "calm",
}

ACT_ALIAS = {
    "none": "none", "idle": "none", "still": "none", "listen": "none",
    "smile": "smile", "微笑": "smile",
    "laugh": "laugh", "笑": "laugh",
    "coverlaugh": "coverlaugh", "covermouthlaugh": "coverlaugh",
    "捂嘴笑": "coverlaugh", "掩嘴笑": "coverlaugh",
    "nod": "nod", "点头": "nod",
    "shake": "shake", "shakehead": "shake", "headshake": "shake", "no": "shake", "摇头": "shake",
    "wave": "wave", "挥手": "wave",
    "bow": "bow", "鞠躬": "bow",
    "heart": "heart", "比心": "heart",
    "wink": "wink", "眨眼": "wink",
    "think": "think", "thinking": "think", "思考": "think",
    "thumbsup": "thumbsup", "thumbup": "thumbsup", "thumbs": "thumbsup", "like": "thumbsup",
    "点赞": "thumbsup", "竖拇指": "thumbsup",
    "clap": "clap", "applaud": "clap", "鼓掌": "clap", "拍手": "clap",
    "peace": "peace", "victory": "peace", "yeah": "peace", "比耶": "peace", "耶": "peace",
    "ok": "ok", "okay": "ok",
    "salute": "salute", "敬礼": "salute",
}

# CosyVoice3 instruct2 必须用英文系统提示。中文「请用温和语气说」会被 0.5B 当成正文念出来。
TTS_INSTRUCT = {
    "happy": "You are speaking happily and naturally, without acting.",
    "sad": "You are speaking softly with a little sadness.",
    "angry": "You are speaking firmly and seriously, without shouting.",
    "surprise": "You are speaking with mild surprise.",
    "gentle": "You are speaking gently and kindly.",
    "excited": "You are speaking brightly and excitedly, without shouting.",
    "calm": "",
}

TTS_INSTRUCT_HI = {
    "happy": "स्वाभाविक प्रसन्नता के साथ बोलें, अतिनाटकीय न हों।",
    "sad": "हल्की उदासी और अफ़सोस के साथ स्वाभाविक रूप से बोलें, बनावटी रोना नहीं।",
    "angry": "संयमित और गंभीर नाराज़गी में बोलें, चिल्लाएँ नहीं।",
    "surprise": "स्वाभाविक रूप से हल्के आश्चर्य के साथ बोलें।",
    "gentle": "नम्र और परवाह भरे स्वर में बोलें।",
    "excited": "स्वाभाविक, उजले और उत्साहित स्वर में बोलें, चिल्लाएँ नहीं।",
    "calm": "",
}

# 和待机 prompt 一样用英文细写。短中文感叹号 LiveAct T5 经常当没看见。
LIVEACT_ACTION = {
    "none": None,
    "smile": (
        "A person looking at the camera, smiling once warmly while speaking, "
        "then holding a relaxed face. Do not keep changing the smile."
    ),
    "laugh": (
        "A person gives one short laugh while speaking, then returns to a calm face. "
        "Do not keep laughing."
    ),
    "coverlaugh": (
        "A person gives one short, warm laugh while speaking and lightly covers the mouth "
        "with one hand for a moment, then lowers the hand and returns to a relaxed face. "
        "Do this once only. Do not keep laughing or keep the hand raised."
    ),
    "nod": (
        "A person nods the head twice while speaking, then holds still looking at the camera. "
        "Do not keep nodding."
    ),
    "wave": (
        "A person waves one hand twice toward the camera, then lowers the hand and stays still. "
        "Do not keep waving."
    ),
    "bow": (
        "A person bows once toward the camera, then stays still. "
        "Do not keep bowing."
    ),
    "heart": (
        "A person makes a heart shape with both hands once, then lowers the hands and stays still. "
        "Do not keep making hearts."
    ),
    "wink": (
        "A person winks once at the camera, then looks normally. Do not keep winking."
    ),
    "think": (
        "A person briefly looks thoughtful with a hand near the chin, then looks back at the camera. "
        "Do not keep posing."
    ),
    "shake": (
        "A person shakes the head side to side twice while speaking, then holds still looking at the camera. "
        "Do not keep shaking."
    ),
    "thumbsup": (
        "A person raises one hand and gives a thumbs up toward the camera once, then lowers the hand and stays still. "
        "Do not keep posing."
    ),
    "clap": (
        "A person claps both hands together a few times in front of the chest, then lowers the hands and stays still. "
        "Do not keep clapping."
    ),
    "peace": (
        "A person raises one hand and shows a V sign with two fingers next to the face once, then lowers the hand and stays still. "
        "Do not keep posing."
    ),
    "ok": (
        "A person raises one hand and makes an OK sign with the fingers toward the camera once, then lowers the hand and stays still. "
        "Do not keep posing."
    ),
    "salute": (
        "A person raises one hand to the forehead in a salute once, then lowers the hand and stays still. "
        "Do not keep saluting."
    ),
}


def _key(raw: str) -> str:
    return re.sub(r"[^a-z\u4e00-\u9fff]", "", (raw or "").lower())


def normalize_emo(raw: str) -> str:
    return EMO_ALIAS.get(_key(raw), "calm")


def normalize_act(raw: str) -> str:
    return ACT_ALIAS.get(_key(raw), "none")


def tts_instruct(emo: str, style: str | None = None, lang: str = "zh") -> str:
    """叠加稳定人物风格与本轮情绪；未知值回退自然/平静。"""
    lang = (lang or "zh").lower()
    emotion_map = TTS_INSTRUCT_HI if lang == "hi" else TTS_INSTRUCT
    parts = (
        persona_style_tts(style, lang),
        emotion_map.get((emo or "calm").lower(), ""),
    )
    return " ".join(part.strip() for part in parts if part and part.strip())


def liveact_prompt(act: str) -> str | None:
    return LIVEACT_ACTION.get((act or "none").lower())


# 大动作只在用户这一句点名时才做（和 CONTROL_RULES 的约定一致）。模型经常把
# 上一轮的 wave 带到下一轮，比如讲笑话也挥手，这里在代码层兜底。
EXPLICIT_ACTIONS: dict[str, tuple[str, ...]] = {
    "coverlaugh": ("捂嘴笑", "捂着嘴笑", "掩嘴笑", "捂嘴偷笑", "coverlaugh", "covermouth"),
    "wave": ("挥手", "挥挥手", "挥个手", "挥一下", "招手", "摆手", "wave", "拜拜", "再见", "bye"),
    "bow": ("鞠躬", "鞠个躬", "弯腰", "行礼", "bow"),
    "heart": ("比心", "爱心", "比个心", "比一个心", "heart"),
    "nod": ("点头", "点个头", "点点头", "nod"),
    "shake": ("摇头", "摇个头", "摇摇头", "shake"),
    "wink": ("眨眼", "眨一下", "wink"),
    "thumbsup": ("点赞", "点个赞", "拇指", "大拇指", "thumb"),
    "clap": ("鼓掌", "鼓个掌", "拍手", "拍拍手", "clap"),
    "peace": ("比耶", "比个耶", "比一个耶", "剪刀手", "peace"),
    "ok": ("个ok", "比ok", "okay手势", "ok手势", "好的手势"),
    "salute": ("敬礼", "敬个礼", "salute"),
}
# 印地语关键词（天城文 + 常见罗马拼写）；和中文一样只在用户点名时触发。
EXPLICIT_ACTIONS_HI: dict[str, tuple[str, ...]] = {
    # ASR 常把 हाथ 写成 हात、ज़ 写成 ज，关键词把这些变体都收进来
    "coverlaugh": ("मुँहढककरहँस", "मुंहढककरहंस", "हाथसेमुँहढक", "coverlaugh", "covermouth"),
    "wave": ("हाथहिला", "हातहिला", "हाथलहरा", "हातलहरा", "बायबाय", "अलविदा", "टाटा", "haathhila", "haathila", "byebye", "alvida"),
    "bow": ("झुक", "प्रणामकर", "नमनकर", "jhuk", "pranaamkar", "pranamkar"),
    "heart": ("दिलबना", "हार्टबना", "दिलदिखा", "हार्ट", "dilbana", "heartbana"),
    "nod": ("सिरझुका", "हाँबोल", "हाँमेंसिर", "हांमेंसिर", "sirjhuka", "haanbol", "haanmesir"),
    "shake": ("सिरहिला", "नामेंसिर", "नहींमेंसिर", "नाबोल", "मनाकर", "इनकारकर", "sirhila", "naabol", "manakar"),
    "wink": ("आँखमार", "आंखमार", "पलकझपका", "aankhmaar", "ankhmaar", "wink"),
    "thumbsup": ("अंगूठा", "थम्सअप", "लाइक", "angootha", "anguthа", "thumbsup", "thumbs"),
    "clap": ("ताली", "तालीबजा", "taali", "tali", "clap"),
    "peace": ("विक्ट्री", "पीससाइन", "दोउंगलि", "victory", "peacesign", "peace"),
    "ok": ("ओके", "ओकेसाइन", "okसाइन", "oksign", "okaysign", "ठीकहैकाइशारा"),
    "salute": ("सैल्यूट", "सलामी", "सलामकर", "salute", "salaami", "salaamkar"),
}
for _act, _keys in EXPLICIT_ACTIONS_HI.items():
    EXPLICIT_ACTIONS[_act] = EXPLICIT_ACTIONS.get(_act, ()) + _keys

# 这些幅度较大的动作只能响应用户明确要求；其余 NATURAL_ACTIONS 可由语义和情绪触发。
EXPLICIT_ONLY_ACTIONS = frozenset(
    ("wave", "bow", "heart", "wink", "thumbsup", "clap", "peace", "ok", "salute")
)


def _text_key(user_text: str | None) -> str:
    # ASR 会在中英之间插空格（"比一个 ok"），匹配前去掉。
    return re.sub(r"\s+", "", (user_text or "").lower())


def _negated_action_hit(text: str, pos: int, key: str) -> bool:
    """Ignore a nearby prohibition without hiding a later positive request."""
    prefix = re.split(r"[，,。！？!?；;]", text[:pos])[-1]
    if re.search(r"(?:不要|别|不用|无需|不许|禁止)[^，,。！？!?；;]{0,4}$", prefix):
        return True
    # Hindi often places मत between the gesture name and its verb.
    return text[pos + len(key):].startswith("मत")


def explicit_action(user_text: str | None) -> str | None:
    """用户这一句点名的动作；点了多个取最后一个（"别挥手，比个心" → heart）。"""
    text = _text_key(user_text)
    if not text:
        return None
    best, best_pos = None, -1
    hits: set[str] = set()
    for act, keys in EXPLICIT_ACTIONS.items():
        for k in keys:
            pos = text.rfind(k)
            if pos >= 0 and _negated_action_hit(text, pos, k):
                continue
            if pos >= 0:
                hits.add(act)
            if pos > best_pos:
                best, best_pos = act, pos
    # 印地语 "सिर हिलाओ" 既可点头也可摇头："हाँ में"（说是）→ nod，否则 shake
    if {"nod", "shake"} <= hits and best in ("nod", "shake"):
        best = "nod" if ("हाँ" in text or "हां" in text or "haan" in text) else "shake"
    return best


def gate_action(act: str, user_text: str | None) -> str:
    """用户没点名的大动作降级为 none；自然小动作可由语义/情绪触发。"""
    if act not in EXPLICIT_ONLY_ACTIONS:
        return act
    keys = EXPLICIT_ACTIONS.get(act, ())
    text = _text_key(user_text)
    if not text:
        return act
    return act if any(k in text for k in keys) else "none"


def resolve_act(raw_act: str | None, user_text: str | None) -> str:
    """最终动作：用户点名的动作优先（模型常把摇头写成 nod、或干脆不给标记），
    其余按模型给的动作走点名门控。"""
    named = explicit_action(user_text)
    if named:
        return named
    return gate_action(normalize_act(raw_act or ""), user_text)


def reply_holds_still(text: str | None) -> bool:
    """没听清时不要配点头或微笑，嘴上在请对方重说。"""
    return bool(text and _DIDNT_HEAR_RE.search(text))


def settle_host_face(act: str, emo: str) -> tuple[str, str]:
    """中文主播脸上大多是安静的。只有这句真高兴才笑一次，普通接话不点头、不微笑。"""
    emo = (emo or "calm").lower()
    act = (act or "none").lower()
    if act in EXPLICIT_ONLY_ACTIONS:
        return emo, act
    if emo in ("happy", "excited") and act in ("smile", "laugh", "coverlaugh"):
        voice = "excited" if emo == "excited" else "happy"
        return voice, "smile"
    if emo == "angry" and act == "shake":
        return "angry", "shake"
    if emo in ("sad", "angry", "surprise"):
        return emo, "none"
    return "calm", "none"


def fill_natural_action(act: str, emo: str, last_act: str | None) -> str:
    """用户没点名时：把漏掉的 none 补成小动作，连续相同则换一个。"""
    if act in EXPLICIT_ONLY_ACTIONS:
        return act
    if act in NATURAL_ACTIONS and act != last_act:
        return act
    for cand in EMO_NATURAL.get((emo or "calm").lower(), EMO_NATURAL["calm"]):
        if cand != last_act:
            return cand
    return EMO_NATURAL["calm"][0]


def strip_spoken_extra(text: str) -> str:
    """去掉括号旁白和「用xx语气说」这类不会给用户听的说明。"""
    if not text:
        return text
    new = _PAREN_DIR_RE.sub("", text)
    new = _EMOJI_RE.sub("", new)
    new = _TONE_LEAD_RE.sub("", new)
    if new and not _DIDNT_HEAR_RE.search(new):
        new = re.sub(r"\s*कृपया दोबारा कहें।?\s*$", "", new)
    if new == text:
        return text
    return new.strip(" \t\r\n，,")


def strip_control(text: str) -> str:
    """去掉控制标记；未知 emo/act 也剥，避免被念出来。"""
    if not text:
        return text
    # 只有真的剥掉了标记才顺带去掉标记后的空白。流式 delta 常以空格开头
    # （" आपका"、" you"），无条件 lstrip 会把有空格分词的语言黏成一坨。
    while True:
        new = LEADING_TAG_RE.sub("", CTRL_RE.sub("", text))
        if new == text:
            break
        text = new.lstrip(" \t\r\n")
    return strip_spoken_extra(text)


@dataclass
class ReplyControl:
    emo: str = "calm"
    act: str = "none"
    ready: bool = False
    applied: bool = False
    user_text: str | None = None
    # 投机阶段的控制块先不落地（用户还在说、转写也未定稿），COMMIT 命中后再 rebind+apply。
    defer: bool = False
    raw_act: str | None = None
    spoken: str = ""
    _buf: str = ""

    def rebind(self, user_text: str | None) -> None:
        """转写定稿后按最终文本重算动作（投机时用的是流式预览文本）。"""
        self.user_text = user_text
        if self.ready and not self.applied:
            self.act = resolve_act(self.raw_act, user_text)

    def _mark_ready(self, raw_act: str | None = None) -> None:
        self.raw_act = raw_act
        self.act = resolve_act(raw_act, self.user_text)
        self.ready = True

    def _take_tag(self, raw_act: str, emo: str) -> None:
        self.emo = normalize_emo(emo)
        named = explicit_action(self.user_text)
        self.raw_act = raw_act
        # 用户点名的动作优先；模型标记只补情绪和没点名的小动作。
        self.act = named or resolve_act(raw_act, self.user_text)
        self.ready = True

    def _absorb_late_tag(self, delta: str) -> str:
        """台词已经放行后，标记可能还在后面。剥掉，并补上情绪。"""
        self._buf += delta
        m = CTRL_RE.search(self._buf)
        if m:
            self._take_tag(m.group(2), m.group(1))
            spoken = strip_control(self._buf)
            self._buf = ""
            return spoken
        bracket = self._buf.find("[")
        if bracket < 0:
            bracket = self._buf.find("【")
        if bracket < 0:
            out, self._buf = self._buf, ""
            return out
        if len(self._buf) - bracket > 120:
            spoken = strip_control(self._buf)
            self._buf = ""
            return spoken
        head, self._buf = self._buf[:bracket], self._buf[bracket:]
        return head

    def feed(self, delta: str) -> str:
        """消化一段 LLM delta，返回可以念/展示的正文（标记已剥掉）。"""
        if self.ready:
            return self._absorb_late_tag(delta)
        self._buf += delta
        m = CTRL_RE.search(self._buf)
        if m:
            self._take_tag(m.group(2), m.group(1))
            # 先说话再出标记时，标记前面的台词也要留下。只取 m.end() 之后
            # 会把同一段 delta 里的整句丢掉。
            spoken = strip_control(self._buf)
            self._buf = ""
            return spoken
        if OPEN_TAG_RE.match(self._buf):
            if "]" not in self._buf and "】" not in self._buf:
                if len(self._buf) < 120:
                    return ""
                self._mark_ready()
                spoken = re.sub(r"^\s*[\[【][^\]】]*", "", self._buf)
                self._buf = ""
                return spoken.lstrip(" \t\r\n")
            self._mark_ready()
            spoken = strip_control(self._buf)
            self._buf = ""
            return spoken
        if len(self._buf) >= 8:
            bracket = self._buf.find("[")
            if bracket < 0:
                bracket = self._buf.find("【")
            if bracket >= 0:
                head, self._buf = self._buf[:bracket], self._buf[bracket:]
                self._mark_ready()
                return head
            self._mark_ready()
            out, self._buf = self._buf, ""
            return out
        return ""

    def flush(self) -> str:
        if self.ready:
            return ""
        self._mark_ready()
        out, self._buf = strip_control(self._buf), ""
        return out
