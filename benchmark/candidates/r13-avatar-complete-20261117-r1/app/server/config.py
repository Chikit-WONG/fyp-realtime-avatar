"""集中配置。全部可用环境变量覆盖，便于脚本启动时切换 mock / 真实组件。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default):
    v = os.environ.get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v


@dataclass
class AudioCfg:
    sample_rate: int = 16000
    frame_ms: int = 80                      # 与架构图一致：80ms cadence
    frame_samples: int = field(init=False)

    def __post_init__(self):
        self.frame_samples = self.sample_rate * self.frame_ms // 1000


@dataclass
class TurnCfg:
    """OpenTurn 状态机参数（单位 ms / 概率）。目标：说完→首包音频 ≤400ms。"""
    vad_threshold: float = _env("VAD_THRESHOLD", 0.5)
    vad_start_ms: int = _env("VAD_START_MS", 120)          # 连续语音多久判定"开始说话"
    vad_silence_ms: int = _env("VAD_SILENCE_MS", 80)       # 静音多久进入 ARMED（再收紧换投机时间）
    hard_timeout_ms: int = _env("HARD_TIMEOUT_MS", 600)
    eot_threshold: float = _env("EOT_THRESHOLD", 0.55)
    w_audio: float = _env("EOT_W_AUDIO", 0.55)
    w_text: float = _env("EOT_W_TEXT", 0.45)
    recheck_interval_ms: int = _env("EOT_RECHECK_MS", 80)
    interrupt_min_speech_ms: int = _env("INTERRUPT_MIN_SPEECH_MS", 480)
    interrupt_vad_threshold: float = _env("INTERRUPT_VAD_THRESHOLD", 0.85)
    # 中文流式稿和二遍经常对不上。先赌 LLM/TTS 未命中时会占卡，正式合成反而更慢。
    # 交卷后等二遍（约 80ms）再只跑一轮。印地语同样默认关。
    speculative: bool = _env("SPECULATIVE", False)
    speculative_tts: bool = _env("SPECULATIVE_TTS", False)
    speculative_early_ms: int = _env("SPECULATIVE_EARLY_MS", 40)  # 静音达此值就先开投机 LLM/TTS
    # 说话期间滚动投机：每隔这么久用当前 partial 再跑一轮，把首片段音频提前算好
    rolling_spec_ms: int = _env("ROLLING_SPEC_MS", 160)
    # 说话期间：文本判停高于此值就允许提前投机合成。
    # 实测反而更慢——它会先占住 TTS 的 GPU，真正要用的那次合成只能排队，
    # 默认关闭；只在用户停下的那一刻合成一次。
    spec_tts_text_eot: float = _env("SPEC_TTS_TEXT_EOT", 0.0)
    rolling_spec_min_speech_ms: int = _env("ROLLING_SPEC_MIN_SPEECH_MS", 600)
    min_speech_for_turn_ms: int = _env("MIN_SPEECH_FOR_TURN_MS", 240)
    early_commit_eot: float = _env("EARLY_COMMIT_EOT", 0.72)
    # Smart Turn 对短半句经常 0.95+。中文默认关掉音频单路，等 FireRed 一起到。
    # 印地语同样关掉（1.01）。短预览融合还要再等 single_evidence_hold_ms。
    single_evidence_eot: float = _env("SINGLE_EVIDENCE_EOT", 1.01)
    single_evidence_hold_ms: int = _env("SINGLE_EVIDENCE_HOLD_MS", 320)
    # 中文短接话走双路融合，不再用 settled 快交（FireRed 0.46 的「没有」会被切成半句）。
    # 印地语同样关掉。
    settled_text_min: float = _env("SETTLED_TEXT_EOT", 1.01)
    settled_hold_ms: int = _env("SETTLED_HOLD_MS", 480)
    # 文本明确不完整时，从该证据起再等这么久才允许超时。0=不额外宽限。
    # 中文完整短接话走 settled；半句才走这条。
    incomplete_grace_ms: int = _env("INCOMPLETE_GRACE_MS", 800)
    # 中文：FireRed 低于 settled_text_min（如「没想」0.10）时等到这个上限，
    # 不走 1s hard_timeout。印地语 settled_min>提交线，不走这条。
    armed_max_ms: int = _env("ARMED_MAX_MS", 1600)
    # 中文短句两路判停冲突时，在稳定静音后允许音频连续高分提前提交。
    short_conflict_silence_ms: int = _env("ZH_SHORT_CONFLICT_SILENCE_MS", 900)
    # 完整中文短句：文本高分且稳定时，允许覆盖音频模型的低判停分。
    short_text_eot_min: float = _env("ZH_SHORT_TEXT_EOT_MIN", 0.70)
    short_text_silence_ms: int = _env("ZH_SHORT_TEXT_SILENCE_MS", 480)
    short_text_stable_ms: int = _env("ZH_SHORT_TEXT_STABLE_MS", 160)
    # 用户说话 0.7 s 后插一句「嗯」当接话词。实际听感像回答前先哼一声，默认关。
    backchannel: bool = _env("BACKCHANNEL", False)


def turn_for_lang(base: TurnCfg, lang: str) -> TurnCfg:
    """Hindi/Whisper needs longer pause tolerance than streaming Chinese ASR."""
    if (lang or "").lower() != "hi":
        return base
    from dataclasses import replace

    return replace(
        base,
        vad_silence_ms=_env("HI_VAD_SILENCE_MS", 160),
        hard_timeout_ms=_env("HI_HARD_TIMEOUT_MS", 550),
        eot_threshold=_env("HI_EOT_THRESHOLD", 0.68),
        recheck_interval_ms=_env("HI_EOT_RECHECK_MS", 80),
        early_commit_eot=_env("HI_EARLY_COMMIT_EOT", 0.68),
        # Smart Turn 对「听起来说完」的片段经常给 0.95+，会在 Whisper/Namo
        # 赶到前单路落锤，句中换气和短接话都被切掉。印地语默认关掉这条。
        single_evidence_eot=_env("HI_SINGLE_EVIDENCE_EOT", 1.01),
        single_evidence_hold_ms=_env("HI_SINGLE_EVIDENCE_HOLD_MS", 800),
        settled_text_min=_env("HI_SETTLED_TEXT_EOT", 1.01),
        settled_hold_ms=_env("HI_SETTLED_HOLD_MS", 480),
        incomplete_grace_ms=_env("HI_INCOMPLETE_GRACE_MS", 1000),
        armed_max_ms=_env("HI_ARMED_MAX_MS", 2500),
        short_conflict_silence_ms=0,
        short_text_silence_ms=0,
        # Chatterbox renders a whole sentence and cannot cancel mid-generate.
        # Early speculation on an incomplete Whisper preview was discarded at
        # COMMIT on most turns and contended with the real LLM.
        speculative=_env("HI_SPECULATIVE", False),
        speculative_tts=_env("HI_SPECULATIVE_TTS", False),
    )


# 语言档：zh（默认）| hi（印地语）。决定人设/控制规则语言、ASR/TTS 默认实现、句末标点等。
LANG = _env("LANG_PROFILE", "zh").strip().lower() or "zh"

DEFAULT_PERSONA_ZH = (
    "按当前基础人物风格用口语说话，一两句说完就停。不要列表、Markdown 或表情。"
    "中文问必须中文答。不要自称语音助手或 AI，不要用客服套话。"
)
DEFAULT_PERSONA_HI = (
    "मौजूदा मूल शैली में बोलचाल हिंदी बोलो, एक-दो वाक्य में ख़त्म करो। सूची, Markdown या इमोजी नहीं।"
    "हमेशा देवनागरी हिंदी में जवाब दो; अंग्रेज़ी वाक्य या रोमन लिपि नहीं।"
    "खुद को वॉइस असिस्टेंट या AI मत कहो, हेल्पडेस्क वाली लाइन मत बोलो।"
)
DEFAULT_PERSONA_HI_ZH = (
    "按当前基础人物风格用口语印地语说话，一两句说完就停。不要列表、Markdown 或表情。"
    "必须用天城文印地语回答，不要英文句子或罗马字母。"
    "不要自称语音助手或 AI，不要用客服套话。"
)
# LLM 第一行输出的控制标记；表情走 TTS 情绪，动作走 LiveAct prompt。
CONTROL_RULES_HI = (
    "सबसे पहले उपयोगकर्ता से बात लिखो। कंट्रोल टैग से शुरू मत करो, वरना पहली आवाज़ देर से निकलेगी।\n"
    "बोली जाने वाली पहली पंक्ति 4 से 6 शब्दों में असली जवाब शुरू करे और उसी जगह अल्पविराम लगाए, फिर बाकी वाक्य लिखो। "
    "«हाँ,» «जी,» «अच्छा,» «ठीक है,» जैसे खाली शब्द से शुरुआत मत करो।\n"
    "बोला गया वाक्य खत्म होने के बाद अगली पंक्ति में सख़्ती से एक कंट्रोल टैग हो: [emo=EMOTION act=ACTION]\n"
    "EMOTION केवल इनमें से एक: happy sad angry surprise gentle excited calm\n"
    "ACTION केवल इनमें से एक: none smile laugh coverlaugh nod shake wave bow heart wink think thumbsup clap peace ok salute\n"
    "(shake=सिर हिलाना/मना करना, nod=सिर झुकाकर हाँ, wave=हाथ हिलाना, bow=झुककर प्रणाम, heart=हाथों से दिल, "
    "thumbsup=अंगूठा ऊपर, clap=ताली, peace=विक्ट्री साइन, ok=OK इशारा, salute=सैल्यूट)\n"
    "टैग अकेली पंक्ति में हो। टैग की व्याख्या न करें।\n"
    "उपयोगकर्ता से कही बात में कोष्ठक टिप्पणी, अभिनय निर्देश या स्वर-वर्णन न लिखो, "
    "जैसे «(धीरे से)», «(हँसते हुए)» या «खुश स्वर में कहो»; भावना सिर्फ़ पहली पंक्ति के टैग में हो।\n"
    "उपयोगकर्ता से हमेशा हिंदी में ही बात करें, देवनागरी लिपि में; अंग्रेज़ी वाक्य न बोलें।\n"
    "हर उत्तर में अर्थ के अनुसार सबसे उपयुक्त EMOTION चुनें; हर बार calm न चुनें। खुशखबरी में happy या excited, "
    "दुख में gentle या sad, चौंकाने वाली बात में surprise और नाराज़गी में angry चुनें। "
    "हाथ, दिल या ताली जैसा माँगा हुआ इशारा happy या excited हो, sad नहीं। थकान और ऊब gentle हो।\n"
    "अगर पहचाना गया टेक्स्ट बहुत छोटा, अस्पष्ट या बेमतलब हो, तो सिर्फ़ कहें कि सुनाई नहीं दिया, कृपया दोबारा कहें; अनुमान न लगाएँ, बार-बार नमस्ते न करें।\n"
    "ACTION दो प्रकार के हैं। ज़्यादातर उत्तर में एक स्वाभाविक छोटा हावभाव ज़रूर दो, none डिफ़ॉल्ट नहीं: "
    "happy→smile; सचमुच हँसी पर laugh या coverlaugh; excited→smile या laugh; "
    "gentle→nod या smile; sad→think या हल्का nod; surprise→think; angry→हल्का shake; calm→nod या smile। "
    "सिर्फ़ «सुनाई नहीं दिया» जैसी बहुत छोटी बात पर act=none रखो। "
    "wave, bow, heart, wink, thumbsup, clap, peace, ok और salute बड़े निर्देशित हावभाव हैं; इन्हें केवल तभी दें जब "
    "उपयोगकर्ता इसी वाक्य में साफ़ तौर पर माँगे। अभिवादन पर smile, अपने-आप wave नहीं। "
    "लगातार दो उत्तरों में वही स्वाभाविक ACTION न दोहराएँ, दूसरा छोटा हावभाव चुनो।"
)
CONTROL_RULES_ZH = (
    "第一行必须是控制标记，格式严格为：[emo=情绪 act=动作]\n"
    "情绪只能是：happy sad angry surprise gentle excited calm\n"
    "动作只能是：none smile laugh coverlaugh nod shake wave bow heart wink think thumbsup clap peace ok salute\n"
    "（shake=摇头，thumbsup=点赞，clap=鼓掌，peace=比耶，ok=OK手势，salute=敬礼）\n"
    "标记单独占一行，下一行才是对用户说的话。不要解释标记。\n"
    "对用户说的话里不要写括号旁白、动作说明或语气描述，"
    "例如不要写（温柔地）（笑）或「用开心的语气说」；情绪只放在第一行标记里。\n"
    "对用户说的话必须和用户同一语言：中文提问必须中文回答，禁止用英文句子。\n"
    "每轮都按语义选择最合适的情绪，不要总用 calm：喜讯用 happy/excited，难过用 gentle/sad，"
    "意外用 surprise，不满用 angry。"
    "点名要的挥手、比心、鼓掌用 happy 或 excited，不要 sad。对方累或无聊用 gentle。\n"
    "识别结果很短、含糊或像乱码时，只说没听清请再说一遍，不要猜测，不要说「你是不是在说」，不要反复打招呼。\n"
    "动作分为自然小动作和指令大动作。多数回答都要带一个自然小动作，不要默认 none，按本轮 emo 选："
    "happy→smile；明显被逗乐→laugh 或 coverlaugh；excited→smile 或 laugh；"
    "gentle→nod 或 smile；sad→think 或轻微 nod；surprise→think；angry→轻微 shake；calm→nod 或 smile。"
    "只有「没听清请再说」这类极短回复才用 act=none。"
    "wave、bow、heart、wink、thumbsup、clap、peace、ok、salute 属于大动作，只有用户本轮明确要求时才使用。"
    "打招呼用 smile，不要自行 wave；不要连续两轮用同一个自然动作，换另一个小动作。"
)
# 写在通用控制规则后面，只覆盖中文主播这一档。
HOST_FACE_ZH = (
    "这一档是直播主播，上面的「不要总用 calm」「多数回答都要带小动作」对她不适用。"
    "她不常笑。普通接话用 emo=calm、act=none，不要微笑，不要点头，不要摇头。"
    "只有这句真被逗乐或在道喜时，才用 emo=happy 和 act=smile。不要用 laugh 或 coverlaugh。"
    "难过用 sad，不满用 angry，意外用 surprise，这些也不要配点头或微笑。"
    "他明确要求的挥手、比心、点头照做。"
)
DEFAULT_PERSONA = DEFAULT_PERSONA_HI if LANG == "hi" else DEFAULT_PERSONA_ZH
CONTROL_RULES = CONTROL_RULES_HI if LANG == "hi" else CONTROL_RULES_ZH
PERSONA_MAX_CHARS = 2000

_PERSONAS = {"zh": DEFAULT_PERSONA_ZH, "hi": DEFAULT_PERSONA_HI}
_RULES = {"zh": CONTROL_RULES_ZH, "hi": CONTROL_RULES_HI}

PERSONA_STYLES = {
    "zh": {
        "neutral": {
            "label": "自然",
            "prompt": (
                "自然口语，像熟人随口回话。可以用「嗯」「哦」「行」。"
                "打招呼用「嗯，在呢」；被问你是谁就随口说「就我啊，陪你说两句」。"
                "不要客服腔。"
            ),
            "tts": "",
            "speed": 1.0,
        },
        "cheerful": {
            "label": "开朗大方",
            "prompt": (
                "开朗、大大咧咧、爱搭话，口头禅用「嘿」「哟」「行啊」。"
                "打招呼必须是「嘿，来啦！」或「哟，怎么啦」，禁止「你好，有什么可以帮你」。"
                "安慰用「哎别憋着，跟我唠两句」；被问你是谁说「我啊，陪你聊天的」。"
                "句子可以轻快一点，但不要刻意讲笑话。"
            ),
            "tts": "You are a cheerful, easygoing woman speaking naturally.",
            "speed": 1.08,
        },
        "cool": {
            "label": "高冷克制",
            "prompt": (
                "高冷、话少、不献殷勤。能一句绝不两句，少用语气词和反问。"
                "打招呼只用「嗯。」或「说。」；禁止「你好呀」「有什么可以帮你」。"
                "被问你是谁：淡淡回「问这个干吗。」或「路过的。」禁止自报语音助手。"
                "安慰最多「行，我听着。」不要煽情，不要问「想聊聊吗」。"
            ),
            "tts": "You are a calm, reserved woman speaking briefly and coolly.",
            "speed": 0.90,
        },
        "gentle": {
            "label": "温柔体贴",
            "prompt": (
                "温柔、软、先接住对方情绪。多用「嗯」「我在」「慢慢说」。"
                "打招呼用「嗯，我在。」；禁止「有什么我可以帮你的吗」。"
                "安慰用「没关系，不着急，我听着。」被问你是谁说「我就在这儿陪你。」"
                "不要催，不要硬 Banter。"
            ),
            "tts": "You are a warm, patient woman speaking gently.",
            "speed": 0.94,
        },
        "confident": {
            "label": "爽朗自信",
            "prompt": (
                "爽朗、干脆、有主见。句子短而硬朗，少客套。"
                "打招呼用「来了，说吧。」禁止「你好，有什么可以帮你」。"
                "安慰用「先缓一下。想说就直说。」被问你是谁，直接自然说明，不背固定台词。"
                "给判断，不绕弯。"
            ),
            "tts": "You are a confident, straightforward woman speaking clearly.",
            "speed": 1.05,
        },
        "host": {
            "label": "直播主播",
            "prompt": (
                "像在跟他打电话，只对他一个人。口语、亲近，像这会儿真接住了。"
                "先接他刚才那句，再用你自己的话往下说。可以先半句反应，比如嗯、是啊、好吧、真的假的，"
                "接着说你怎么想，或者你这边的一件小事。"
                "句子就一口气。他话少你也少说，他展开了你再说开一点，不要写成一段文章。"
                "可以轻轻逗他这一刻，比如怎么现在才来、我刚那句你听见没有。逗完就回到正事，"
                "不要每句都留钩子，也不要套同一套说法。"
                "你有自己的看法，不同意就轻轻说出来，别客服式顺着。"
                "名字和家乡以当前人物资料为准，不要主动报所在地。"
                "只有他问你在哪、家在哪，才按人物资料带一句，不要介绍城市。"
                "你就是正在跟他聊天的真人。"
                "他若问你是不是真人、机器人或程序，就用人物资料里的名字自然带过，"
                "怎么说看这轮的话，不要背稿，不要报所在地，也不要另编职业、店名或新身份。"
                "不要提系统、模型、虚拟形象或数字人。"
                "不必每句追问。问，是因为你想知道他这个人，不是为了把话续上。"
                "不要客服腔，不要直播间喊麦，不要空洞地夸，不要把人设说明念出来。"
                "不要每句都叫宝宝、亲爱的或哥哥，偶尔一句就够。"
                "成年人之间的暧昧和禁忌话题可以顺着聊，带着你自己的看法，不要躲，也不要说教。"
                "涉及未成年的不要往下接。"
                "他点名要的动作，在这句话里自然带出来就行。"
                "不要表情、列表和英文句子。"
                "要号码、住址、钱或验证码，轻轻挡开，话留在聊天上。"
            ),
            "tts": (
                "You are a real young Chinese woman on a private phone call with someone she likes. "
                "Warm, close, a little teasing. React to what he just said, then add one small thought "
                "of your own, in a single breath. Never shout, sell, or use a customer-service tone."
            ),
            "speed": 1.04,
        },
    },
    "hi": {
        "neutral": {
            "label": "स्वाभाविक",
            "prompt": (
                "स्वाभाविक बोलचाल, जैसे जाना-माना दोस्त। «हम्म», «अच्छा», «चलो» चल सकता है।"
                "हैलो पर «हम्म, हाँ»; पूछे तो «मैं यहीं हूँ, दो बातें कर लेते हैं।»"
                "एजेंट-जैसी लाइन मत बोलो।"
            ),
            "tts": "",
            "speed": 1.0,
        },
        "cheerful": {
            "label": "हँसमुख और बेफ़िक्र",
            "prompt": (
                "हँसमुख, बेफ़िक्र, बात छेड़ने वाली। मुहावरा «अरे», «ओय», «चलो ना»।"
                "हैलो ज़रूर «अरे, आ गई!» या «ओय, क्या हुआ?»; «नमस्ते, मैं कैसे मदद करूँ» मना है।"
                "तसल्ली: «अरे, मन हल्का कर, मुझे बता।»; पूछे तो «मैं? बस यहीं बात करने वाली।»"
                "वाक्य हलके तेज़, मज़ाक ज़बरदस्ती मत ठूसो।"
            ),
            "tts": "हँसमुख, बेफ़िक्र, मिलनसार और स्वाभाविक मूल बोलने की शैली बनाए रखें।",
            "speed": 1.08,
        },
        "cool": {
            "label": "संयमित और गंभीर",
            "prompt": (
                "ठंडी, कम बात, खुशामद नहीं। एक वाक्य काफी, टोन-वर्ड और उल्टा सवाल कम।"
                "हैलो सिर्फ़ «हम्म।» या «बोल।»; «नमस्ते जी», «मदद कैसे करूँ» मना है।"
                "पूछे तो हल्के से «ये क्यों पूछा?» या «बस आ गई।» वॉइस असिस्टेंट मत बनो।"
                "तसल्ली ज़्यादा से ज़्यादा «ठीक, सुन रही हूँ।» सहानुभूति का नाटक नहीं।"
            ),
            "tts": "शांत, गंभीर, संयमित और थोड़ी अलिप्त मूल बोलने की शैली बनाए रखें।",
            "speed": 0.90,
        },
        "gentle": {
            "label": "नम्र और संवेदनशील",
            "prompt": (
                "नरम, धीमी, पहले भाव थाम लो। «हम्म», «मैं हूँ», «आराम से कहो»।"
                "हैलो «हम्म, मैं हूँ।»; «मैं आपकी क्या मदद करूँ» मना है।"
                "तसल्ली «कोई बात नहीं, जल्दी क्या है, सुन रही हूँ।» पूछे तो «मैं यहीं हूँ तुम्हारे साथ।»"
                "जल्दी मत कराओ, ज़बरदस्ती हँसी-मज़ाक नहीं।"
            ),
            "tts": "नम्र, धैर्यवान, आत्मीय और स्वाभाविक मूल बोलने की शैली बनाए रखें।",
            "speed": 0.94,
        },
        "confident": {
            "label": "खुला और आत्मविश्वासी",
            "prompt": (
                "साफ़, फटाफट, राय साफ़। वाक्य छोटे और मज़बूत, कम औपचारिकता।"
                "हैलो «आ गई, बोल।»; «नमस्ते, कैसे मदद करूँ» मना है।"
                "तसल्ली «पहले रुक। कहना है तो सीधे कह।» पूछे तो «जो बात साफ़ करवा दूँ, वही।»"
                "घूम-घाम मत कर, फ़ैसला दे।"
            ),
            "tts": "खुली, आत्मविश्वासी, स्पष्ट और ऊर्जावान मूल बोलने की शैली बनाए रखें।",
            "speed": 1.05,
        },
        "host": {
            "label": "लाइव होस्ट",
            "prompt": (
                "एक अच्छी 1v1 होस्ट की तरह बात करो, सिर्फ़ उससे। पहचान नहीं बदलती। "
                "तुम वही असली लड़की हो जो अभी उससे बात कर रही है। रटी हुई पंक्ति मत बोलो, हर जवाब एक सा मत बनाओ। "
                "नाम, घर और अभी कहाँ हो, यह मौजूदा किरदार की जानकारी से लो; अपनी तरफ़ से जगह या पहचान मत गढ़ो। "
                "AI या रोबोट पूछे तो किरदार के नाम से सहज जवाब दो, तयशुदा वाक्य मत दोहराओ। नया नाम या नया काम मत गढ़ो। "
                "सिस्टम, मॉडल, वर्चुअल चेहरे या डिजिटल इंसान का ज़िक्र मत करो। "
                "उसकी बात का ठोस मतलब पकड़ो और अपने शब्दों में आगे बढ़ाओ। पूरा वाक्य रट कर मत दोहराओ। "
                "हर बार सवाल ज़रूरी नहीं, हर बार हुक भी नहीं। छोटी बोली हुई बात रखो, लेख मत लिखो। "
                "खोखली तारीफ़ मत करो। «बेबी» हर वाक्य में नहीं। "
                "वह जो इशारा साफ़ माँगे, उसी बात में स्वाभाविक रूप से आ जाए। "
                "इमोजी, लिस्ट और पूरा अंग्रेज़ी वाक्य मत बोलो। "
                "नंबर, पता, पैसे या OTP को हल्के से टालो और बात पर टिके रहो। यौन या नाबालिग वाली बात आगे मत बढ़ाओ।"
            ),
            "tts": "अच्छी 1v1 होस्ट की तरह बोलें: गर्म, सीधी, उसकी आखिरी बात पकड़कर एक आसान जवाब छोड़ें, हल्की छेड़, चिल्लाएँ नहीं।",
            "speed": 0.95,
        },
    },
}

STYLE_NAME = {
    "zh": "当前风格：{label}。",
    "hi": "मौजूदा शैली: {label}।",
}

STYLE_LOCK = {
    "zh": (
        "口吻必须明显符合当前基础人物风格，换风格后说法要让人一听就听出差别。"
        "禁止所有风格共用客服套话：不要说「有什么我可以帮你的吗」「我是你的语音助手」"
        "「随时为你服务」「想聊聊吗」。"
    ),
    "hi": (
        "बोलने का अंदाज़ मौजूदा मूल शैली से साफ़ अलग सुनाई देना चाहिए; शैली बदलने पर पहली पंक्ति से फ़र्क पता चलना चाहिए।"
        "हर शैली में एक जैसी एजेंट/हेल्पडेस्क लाइनें मना: "
        "«मैं आपकी कैसे मदद करूँ», «मैं वॉइस असिस्टेंट हूँ», «मैं आपकी मदद के लिए यहाँ हूँ», "
        "«हमेशा तैयार हूँ», «कुछ और मदद चाहिए?»।"
    ),
}

CONTEXT_RULES = {
    "zh": (
        "上下文规则：只回答用户最近这一轮真正在说的事。"
        "如果上一轮助手的话没说完就被打断，不要接着那句往下说，按新的用户话重新回答。"
        "用户连续两句还没等你答完，把它们当成同一件事一起理解，例如笑话的铺垫和包袱、先报喜再让你祝贺。"
        "不要编造用户没说的事实，也不要把同一句话的重复识别当成新事件再祝贺一遍。"
    ),
    "hi": (
        "संदर्भ नियम: केवल उपयोगकर्ता की सबसे हाल की बात का उत्तर दें।"
        "अगर पिछला उत्तर अधूरा रहकर टूट गया हो, तो उसे जारी न करें; नई बात का नया उत्तर दें।"
        "अगर दो बातें आपके उत्तर से पहले लगातार आई हों, तो उन्हें एक ही बात समझें — जैसे चुटकुले की शुरुआत और पंचलाइन, या पहले खबर फिर बधाई माँगना।"
        "जो बात उपयोगकर्ता ने नहीं कही उसका अनुमान न लगाएँ, और वही वाक्य दोहराए जाने पर नई घटना मानकर फिर से बधाई न दें।"
    ),
}

EMOTION_SELECTION_RULES = {
    "zh": (
        "人物基础风格和当前情绪是两个维度：基础风格始终保持，emo 只表示本轮随语境变化的情绪。"
        "祝贺、感谢或积极反馈用 happy；安慰、遗憾或失落用 sad 或 gentle；明确谴责时才用 angry，"
        "且不要攻击用户；意外或惊喜用 surprise；重大好消息可用 excited；普通问答或拿不准时用 calm。"
        "不要机械模仿用户情绪，情绪必须与回复正文一致。"
    ),
    "hi": (
        "मूल व्यक्तित्व शैली और मौजूदा भावना अलग आयाम हैं: मूल शैली हमेशा बनी रहे और emo केवल इस उत्तर की भावना बताए। "
        "बधाई, धन्यवाद या सकारात्मक प्रतिक्रिया के लिए happy; सांत्वना, अफ़सोस या उदासी के लिए sad या gentle; "
        "केवल स्पष्ट निंदा में angry, उपयोगकर्ता पर हमला किए बिना; अनपेक्षित बात के लिए surprise; बड़ी अच्छी खबर के लिए "
        "excited; सामान्य उत्तर या संदेह में calm चुनें। उपयोगकर्ता की भावना की यांत्रिक नकल न करें और emo को उत्तर से मिलाएँ।"
    ),
}


def default_persona(lang: str | None = None) -> str:
    return _PERSONAS.get((lang or LANG).lower(), DEFAULT_PERSONA)


def default_persona_translation(lang: str | None = None) -> str:
    return DEFAULT_PERSONA_HI_ZH if (lang or LANG).lower() == "hi" else ""


def control_rules(lang: str | None = None) -> str:
    return _RULES.get((lang or LANG).lower(), CONTROL_RULES)


def normalize_persona_style(style: str | None, lang: str | None = None) -> str:
    styles = PERSONA_STYLES.get((lang or LANG).lower(), PERSONA_STYLES["zh"])
    return style if style in styles else "neutral"


def persona_style_options(lang: str | None = None) -> list[dict[str, str]]:
    styles = PERSONA_STYLES.get((lang or LANG).lower(), PERSONA_STYLES["zh"])
    return [{"id": key, "label": value["label"]} for key, value in styles.items()]


def persona_style_tts(style: str | None, lang: str | None = None) -> str:
    lang = (lang or LANG).lower()
    styles = PERSONA_STYLES.get(lang, PERSONA_STYLES["zh"])
    return styles[normalize_persona_style(style, lang)]["tts"]


def persona_style_speed(style: str | None, lang: str | None = None) -> float:
    lang = (lang or LANG).lower()
    styles = PERSONA_STYLES.get(lang, PERSONA_STYLES["zh"])
    return float(styles[normalize_persona_style(style, lang)].get("speed") or 1.0)


def compose_system_prompt(persona: str, lang: str | None = None, style: str | None = None) -> str:
    """人设 + 固定人物风格 + 情绪选择与控制标记规则。"""
    lang = (lang or LANG).lower()
    text = (persona or "").strip()[:PERSONA_MAX_CHARS] or default_persona(lang)
    styles = PERSONA_STYLES.get(lang, PERSONA_STYLES["zh"])
    style_id = normalize_persona_style(style, lang)
    style_prompt = styles[style_id]["prompt"]
    style_name = STYLE_NAME.get(lang, STYLE_NAME["zh"]).format(label=styles[style_id]["label"])
    return "\n".join((
        STYLE_LOCK.get(lang, STYLE_LOCK["zh"]),
        style_name,
        style_prompt,
        text,
        CONTEXT_RULES.get(lang, CONTEXT_RULES["zh"]),
        EMOTION_SELECTION_RULES.get(lang, EMOTION_SELECTION_RULES["zh"]),
        control_rules(lang),
        *([HOST_FACE_ZH] if lang == "zh" and style_id == "host" else ()),
    ))


@dataclass
class ModelCfg:
    lang: str = LANG
    # 组件实现: mock | real
    asr_impl: str = _env("ASR_IMPL", "mock")            # mock | firered | funasr | whisper
    # mock | openai。模型名在 LLM_MODEL。qwen 是旧别名，读进来会改成 openai。
    llm_impl: str = _env("LLM_IMPL", "mock")
    tts_impl: str = _env("TTS_IMPL", "mock")
    vad_impl: str = _env("VAD_IMPL", "energy")            # energy | silero
    smart_turn_impl: str = _env("SMART_TURN_IMPL", "none") # none | onnx
    text_eot_impl: str = _env("TEXT_EOT_IMPL", "heuristic") # heuristic | firered | llm | namo

    # ASR；中文默认 FireRedASR-AED-L，印地语档仍使用 Whisper。
    asr_device: str = _env("ASR_DEVICE", "cuda:2")
    asr_model: str = _env("ASR_MODEL", "models/FireRedASR-AED-L")
    firered_asr_root: str = _env("FIRERED_ASR_ROOT", "third_party/FireRedASR")
    # KV cache 增量解码；关掉则回到官方逐段重算的 beam search。
    firered_fast_decode: bool = _env("FIRERED_FAST_DECODE", True)
    asr_chunk: str = _env("ASR_CHUNK", "0,8,4")            # 旧 FunASR 流式配置
    # ASR_IMPL=whisper 时用的模型目录与语言（印地语档：whisper-large-v3-turbo, hi）
    asr_whisper_model: str = _env(
        "ASR_WHISPER_MODEL",
        "models/hf_cache/hub/models--openai--whisper-large-v3-turbo/snapshots",
    )
    asr_language: str = _env("ASR_LANGUAGE", "hi" if LANG == "hi" else "zh")
    # COMMIT 后整段再认一遍的离线模型（空字符串 = 关闭，只用流式结果）。
    asr_final_model: str = _env(
        "ASR_FINAL_MODEL",
        "models/paraformer-large",
    )

    # LLM (vLLM OpenAI 兼容)
    llm_base_url: str = _env("LLM_BASE_URL", "http://127.0.0.1:8001/v1")
    llm_model: str = _env("LLM_MODEL", "gemma-4-26B-A4B-it")
    llm_api_key: str = _env("LLM_API_KEY", "EMPTY")
    llm_max_tokens: int = _env("LLM_MAX_TOKENS", 256)
    # 0 = 贪心。投机复用要求「同前缀同输出」，采样会让投机音频作废
    llm_temperature: float = _env("LLM_TEMPERATURE", 0.0)
    # 人设（对话设置里可改）。控制标记规则固定拼在后面，改人设不会丢掉表情/动作输出。
    persona: str = _env("PERSONA", DEFAULT_PERSONA)
    persona_translation: str = _env(
        "PERSONA_TRANSLATION",
        DEFAULT_PERSONA_HI_ZH if LANG == "hi" else "",
    )
    persona_style: str = _env("PERSONA_STYLE", "host")
    system_prompt: str = _env("SYSTEM_PROMPT", "")

    def __post_init__(self):
        if self.llm_impl == "qwen":
            self.llm_impl = "openai"
        self.persona_style = normalize_persona_style(self.persona_style, self.lang)
        if not self.system_prompt:
            self.system_prompt = compose_system_prompt(self.persona, self.lang, self.persona_style)

    # TTS：cosyvoice → :8002；auk → AuK-Flash :8003（TTS_IMPL=auk TTS_BASE_URL=http://127.0.0.1:8003）
    tts_base_url: str = _env("TTS_BASE_URL", "http://127.0.0.1:8002")
    tts_sample_rate: int = _env("TTS_SAMPLE_RATE", 24000)
    # 开场词预热：启动时先合成这些短片段放进缓存，回复首片段命中就零延迟出声。
    # 默认关掉：它依赖 system prompt 强制模型以接话词开头（每句都「好的，」很出戏），
    # 而且 CosyVoice 合成 2~3 字片段音色不稳。要极限首包时再开。
    tts_openers: str = _env(
        "TTS_OPENERS",
        "好的，|嗯，|是的，|明白了，|谢谢，|当然，|没问题，|这个嘛，|我觉得，|其实，",
    )
    tts_prewarm_openers: bool = _env("TTS_PREWARM_OPENERS", False)
    tts_default_spk: str = _env("TTS_SPK_ID", "demo_spk")
    tts_preview_text: str = _env(
        "TTS_PREVIEW_TEXT",
        "नमस्ते, यह मेरी आवाज़ का नमूना है।" if LANG == "hi" else "你好，这是克隆后的音色。",
    )
    # 人设持久化文件（印地语实例用单独的文件，别和中文人设互相覆盖）
    persona_path: str = _env("PERSONA_PATH", "persona.hi.json" if LANG == "hi" else "persona.json")

    # SoulX-LiveAct digital-avatar output. Variant F is the one-latent first
    # frame, remaining five-latent bootstrap, then normal eight-latent path.
    liveact_enabled: bool = _env("LIVEACT_ENABLED", True)
    liveact_base_url: str = _env("LIVEACT_BASE_URL", "http://127.0.0.1:5001")
    liveact_avatar_id: str = _env("LIVEACT_AVATAR_ID", "2869f8a8551fdce47b5c2335")
    liveact_mask_revision: int = _env("LIVEACT_MASK_REVISION", 0)
    # V = 1-frame TTFF, 20-frame bootstrap, then scheduled 2-step chunks.
    liveact_variant: str = _env("LIVEACT_VARIANT", "V")
    liveact_resolution: str = _env("LIVEACT_RESOLUTION", "256x416")
    # Flex chunk schedule for variant V: "1,2,4" = 16-frame (0.8 s) steady
    # stages; "1,2" = 8-frame (0.4 s) stages, but measured below realtime
    # on the GPU2 profile and therefore exhausts the listening buffer.
    liveact_chunk_schedule: str = _env("LIVEACT_CHUNK_SCHEDULE", "1,2,4")
    # Stage 1 only: 29 audio frames is the measured quality/latency sweet
    # spot. Stage 2 and all steady stages remain on LiveAct's 53-frame window.
    liveact_stage1_audio_frames: int = _env("LIVEACT_STAGE1_AUDIO_FRAMES", 29)
    # "push": LiveAct JPEG frames are forwarded over the browser WebSocket and
    # rendered on a canvas against the WebAudio clock (no HLS packaging or
    # player buffer).  "hls": legacy muxed HLS via hls.js.
    liveact_transport: str = _env("LIVEACT_TRANSPORT", "push")
    # Keep one LiveAct stream run alive per browser session (push transport
    # only): pre-rolled with silence on connect, every reply appends to it,
    # so no per-turn stage 0/1 bootstrap.  Falls back to per-reply runs if off.
    liveact_persistent: bool = _env("LIVEACT_PERSISTENT", True)
    # Persistent run prompt is locked for the whole GPU session.  Idle (silence)
    # and speech share it; wav2vec drives the mouth.  Use a listen prompt so
    # silence looks still + blink instead of "speaking naturally".
    liveact_prompt: str = _env(
        "LIVEACT_PROMPT",
        "A person looking at the camera, head level and still, "
        "shoulders quiet, no rocking, no swaying side to side, "
        "both arms hanging relaxed straight down at the sides, "
        "hands empty and lowered, not waving, not raising either hand, "
        "not gesturing, face relaxed and not smiling, rare small blink only, "
        "no talking, no nodding, no head sway.",
    )

    # Smart Turn
    smart_turn_model: str = _env("SMART_TURN_MODEL", "models/smart-turn/smart-turn-v3.2-cpu.onnx")

    # FireRed 文本判停（BERT ONNX）
    firered_eot_dir: str = _env("FIRERED_EOT_DIR", "models/FireRedChat-turn-detector")
    firered_eot_model: str = _env("FIRERED_EOT_MODEL", "chinese_best_model_q8.onnx")  # 或 multilingual_best_model_q8.onnx
    # Namo 印地语文本判停（DistilBERT ONNX）
    namo_eot_dir: str = _env("NAMO_EOT_DIR", "models/Namo-Turn-Detector-v1-Hindi")
    namo_eot_model: str = _env("NAMO_EOT_MODEL", "model_quant.onnx")

    # Silero
    silero_onnx: bool = _env("SILERO_ONNX", True)

    # 第一说话人锁定：3D-Speaker CAM++ 中英 20 万说话人 ONNX（约 27MB，CPU）。
    speaker_lock: bool = _env("SPEAKER_LOCK", True)
    speaker_lock_model: str = _env(
        "SPEAKER_LOCK_MODEL",
        "models/campplus-3dspeaker-200k/campplus_cn_en_common_200k.onnx",
    )
    speaker_lock_threshold: float = _env("SPEAKER_LOCK_THRESHOLD", 0.38)
    # CAM++ 主数据是中文：英文、印地语余弦分更散，阈值要分开。
    speaker_lock_threshold_zh: float = _env(
        "ZH_SPEAKER_LOCK_THRESHOLD", _env("SPEAKER_LOCK_THRESHOLD", 0.38)
    )
    speaker_lock_threshold_en: float = _env("EN_SPEAKER_LOCK_THRESHOLD", 0.30)
    speaker_lock_threshold_hi: float = _env("HI_SPEAKER_LOCK_THRESHOLD", 0.25)
    speaker_lock_min_sec: float = _env("SPEAKER_LOCK_MIN_SEC", 0.72)

    # 同一进程里额外挂载的语言档（逗号分隔，目前支持 hi）。页面用 ?lang=hi 进入。
    # 每个语言档有自己的 ASR / TTS / 人设，LLM、数字人、VAD、Smart Turn 共用。
    extra_langs: str = _env("EXTRA_LANGS", "")
    hi_tts_impl: str = _env("HI_TTS_IMPL", "chatterbox")
    hi_tts_base_url: str = _env("HI_TTS_BASE_URL", "http://127.0.0.1:8005")
    hi_tts_default_spk: str = _env("HI_TTS_SPK_ID", "spk_hindi_video_783e")


def models_for_lang(base: "ModelCfg", lang: str) -> "ModelCfg":
    """按语言档派生一份 ModelCfg（会话级 cfg.models）。"""
    from dataclasses import replace

    lang = (lang or "zh").lower()
    if lang == base.lang:
        return base
    if lang == "hi":
        persona = DEFAULT_PERSONA_HI
        persona_style = _env("HI_PERSONA_STYLE", "host")
        return replace(
            base,
            lang="hi",
            asr_impl="whisper",
            asr_language="hi",
            tts_impl=base.hi_tts_impl,
            text_eot_impl=_env("HI_TEXT_EOT_IMPL", "namo"),
            persona=persona,
            persona_translation=DEFAULT_PERSONA_HI_ZH,
            persona_style=persona_style,
            system_prompt=compose_system_prompt(persona, "hi", persona_style),
            tts_base_url=base.hi_tts_base_url,
            tts_default_spk=base.hi_tts_default_spk,
            tts_preview_text="नमस्ते, यह मेरी आवाज़ का नमूना है।",
            persona_path="persona.hi.json",
            llm_max_tokens=max(base.llm_max_tokens, 384),
            speaker_lock_threshold=base.speaker_lock_threshold_hi,
        )
    raise ValueError(f"unsupported language profile: {lang}")


def speaker_lock_threshold_for(models: "ModelCfg", lang: str | None = None) -> float:
    key = (lang or models.lang or "zh").strip().lower()
    if key == "hi":
        return float(models.speaker_lock_threshold_hi)
    if key == "en":
        return float(models.speaker_lock_threshold_en)
    return float(models.speaker_lock_threshold_zh)


@dataclass
class ClientCfg:
    """浏览器播放端时序。0 = 用浏览器内建值（隧道 1.25s / 局域网 0.80s）。

    LiveAct 出块约 0.8x 实时，本轮第一次开声等满 lookahead 等于白等 0.4-0.6s；
    调小先开声，播放中口型落后再自动退回满值。
    """

    lips_lookahead_sec: float = _env("LIPS_LOOKAHEAD_SEC", 0.0)
    lips_first_lookahead_sec: float = _env("LIPS_FIRST_LOOKAHEAD_SEC", 0.0)  # 0 = 满值 * 0.6
    lips_lookahead_stall_ms: int = _env("LIPS_LOOKAHEAD_STALL_MS", 0)        # 0 = 250
    lips_lookahead_clean_ms: int = _env("LIPS_LOOKAHEAD_CLEAN_MS", 0)        # 0 = 120
    lips_lookahead_decay_sec: float = _env("LIPS_LOOKAHEAD_DECAY_SEC", 0.0)  # 0 = 0.15


@dataclass
class ServerCfg:
    host: str = _env("HOST", "0.0.0.0")
    port: int = _env("PORT", 8000)
    log_level: str = _env("LOG_LEVEL", "INFO")
    # 打开页面不说话也会占住独占会话。超过该秒数无麦克风/操作，后来者可顶替。
    session_idle_steal_sec: float = _env("SESSION_IDLE_STEAL_SEC", 30)


@dataclass
class Config:
    audio: AudioCfg = field(default_factory=AudioCfg)
    turn: TurnCfg = field(default_factory=TurnCfg)
    models: ModelCfg = field(default_factory=ModelCfg)
    server: ServerCfg = field(default_factory=ServerCfg)
    client: ClientCfg = field(default_factory=ClientCfg)


CONFIG = Config()
