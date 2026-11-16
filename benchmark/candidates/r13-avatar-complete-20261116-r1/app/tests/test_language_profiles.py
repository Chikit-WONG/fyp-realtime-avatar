import json
from pathlib import Path

from server.asr.whisper_asr import (
    _clean,
    _decode_language,
    _hi_non_devanagari_action,
    _should_drop_other_language,
)
from server.llm.control import settle_host_face
from server.config import (
    CONTROL_RULES_HI,
    DEFAULT_PERSONA_HI,
    ModelCfg,
    compose_system_prompt,
    models_for_lang,
    normalize_persona_style,
    persona_style_options,
    persona_style_tts,
    speaker_lock_threshold_for,
)
from server.llm.control import ReplyControl, explicit_action, reply_holds_still, strip_control
from server.session import repeated_phrase_end


def test_hindi_profile_reuses_shared_endpoints_but_selects_whisper_and_kokoro():
    base = ModelCfg(
        lang="zh",
        asr_impl="mock",
        tts_impl="mock",
        llm_max_tokens=128,
        hi_tts_base_url="http://127.0.0.1:8004",
        hi_tts_default_spk="hm_omega",
    )

    hindi = models_for_lang(base, "hi")

    assert hindi.lang == "hi"
    assert hindi.asr_impl == "whisper"
    assert hindi.asr_language == "hi"
    assert hindi.asr_whisper_model == base.asr_whisper_model
    assert hindi.tts_base_url == "http://127.0.0.1:8004"
    assert hindi.tts_default_spk == "hm_omega"
    assert hindi.persona == DEFAULT_PERSONA_HI
    assert hindi.llm_max_tokens == 384
    assert hindi.text_eot_impl == "namo"
    assert hindi.speaker_lock_threshold == base.speaker_lock_threshold_hi
    assert "ACTION" in compose_system_prompt("", "hi")


def test_repeated_phrase_stops_before_the_collapsed_tail():
    collapsed = "एक बाज़ार है, वहाँ बर्फ़ के बर्फ़ के बर्फ़ के बर्फ़ के"
    chopped = "मेरे घर के पास एक बाज़ार है, वहाँ बर्फ़ के बर्फ़ के बर्फ़ के बर्फ़ के बर्फ़ के ब"
    for text in (collapsed, chopped):
        cut = repeated_phrase_end(text)
        assert cut is not None
        assert "बर्फ़" not in text[:cut]
        assert text[:cut].rstrip().endswith("वहाँ")
    assert repeated_phrase_end("दिल्ली, भारत की राजधानी है।") is None
    assert repeated_phrase_end("नहीं नहीं") is None
    assert repeated_phrase_end("हा हा हा") is None


def test_chinese_host_face_stays_still_unless_she_is_actually_pleased():
    assert settle_host_face("smile", "calm") == ("calm", "none")
    assert settle_host_face("nod", "gentle") == ("calm", "none")
    assert settle_host_face("laugh", "happy") == ("happy", "smile")
    assert settle_host_face("smile", "happy") == ("happy", "smile")
    assert settle_host_face("wave", "calm") == ("calm", "wave")
    assert settle_host_face("none", "sad") == ("sad", "none")


def test_hindi_host_style_keeps_speak_first_control_contract(monkeypatch):
    monkeypatch.delenv("HI_PERSONA_STYLE", raising=False)
    hi_ids = [item["id"] for item in persona_style_options("hi")]
    zh_ids = [item["id"] for item in persona_style_options("zh")]
    assert hi_ids[-1] == "host"
    assert zh_ids[-1] == "host"
    assert persona_style_options("hi")[-1]["label"] == "लाइव होस्ट"
    assert persona_style_options("zh")[-1]["label"] == "直播主播"
    assert normalize_persona_style(None, "hi") == "neutral"
    assert normalize_persona_style("host", "hi") == "host"
    prompt = compose_system_prompt("", "hi", "host")
    assert "मौजूदा शैली: लाइव होस्ट।" in prompt
    assert "当前风格" not in prompt
    assert "लाइव होस्ट" in prompt
    assert "ठोस मतलब" in prompt
    assert CONTROL_RULES_HI in prompt
    assert "[emo=EMOTION act=ACTION]" in prompt
    assert "4 से 6 शब्दों" in prompt
    assert "लाइव होस्ट" not in compose_system_prompt("", "hi", "neutral")
    zh = compose_system_prompt("", "zh", "host")
    assert "当前风格：直播主播。" in zh
    assert "人物资料里的名字" in zh
    assert "三线城市" not in zh
    assert "不要主动报所在地" in zh
    assert "你就是正在跟他聊天的真人" in zh
    assert "她不常笑" in zh
    assert "तुम वही असली लड़की हो" in prompt
    assert "मौजूदा शैली" not in zh
    assert "第一行必须是控制标记" in zh
    saved_zh = json.loads((Path(__file__).resolve().parents[1] / "persona.default.json").read_text())
    assert saved_zh["style"] == "host"
    assert saved_zh["id"] == "zh-host"
    assert "林夏" in saved_zh["persona"]
    assert "惠州" in saved_zh["persona"]
    assert "三线城市" not in saved_zh["persona"]
    assert persona_style_tts("host", "hi")
    hindi = models_for_lang(ModelCfg(lang="zh"), "hi")
    assert hindi.persona_style == "host"
    saved = json.loads((Path(__file__).resolve().parents[1] / "persona.hi.default.json").read_text())
    assert saved["style"] == "host"
    assert saved["id"] == "hi-host"


def test_host_platform_rules_do_not_override_host_identity():
    profiles = (
        ("zh", "小芸在成都做主播。", ("林夏", "惠州")),
        ("hi", "रीना जयपुर में रहती है।", ("आस्था", "मुंबई")),
    )
    for lang, persona, old_identity in profiles:
        prompt = compose_system_prompt(persona, lang, "host")
        assert prompt.count(persona) == 1
        assert all(value not in prompt for value in old_identity)
        style = persona_style_options(lang)[-1]["label"]
        assert prompt.index(style) < prompt.index(persona)
        assert prompt.index(persona) < prompt.index("[emo=")


def test_speaker_lock_thresholds_split_zh_en_hi(monkeypatch):
    monkeypatch.delenv("ZH_SPEAKER_LOCK_THRESHOLD", raising=False)
    monkeypatch.delenv("EN_SPEAKER_LOCK_THRESHOLD", raising=False)
    monkeypatch.delenv("HI_SPEAKER_LOCK_THRESHOLD", raising=False)
    monkeypatch.delenv("SPEAKER_LOCK_THRESHOLD", raising=False)
    models = ModelCfg(
        speaker_lock_threshold=0.38,
        speaker_lock_threshold_zh=0.38,
        speaker_lock_threshold_en=0.30,
        speaker_lock_threshold_hi=0.25,
    )
    assert speaker_lock_threshold_for(models, "zh") == 0.38
    assert speaker_lock_threshold_for(models, "en") == 0.30
    assert speaker_lock_threshold_for(models, "hi") == 0.25
    assert models_for_lang(models, "hi").speaker_lock_threshold == 0.25


def test_hindi_actions_and_control_stripping_preserve_word_spaces():
    assert explicit_action("कृपया ताली बजाओ") == "clap"
    assert explicit_action("हाँ में सिर हिलाओ") == "nod"
    assert explicit_action("मुझे अंगूठा दिखाओ") == "thumbsup"
    assert explicit_action("मेरे लिए दिल बनाओ") == "heart"
    assert explicit_action("अंगूठा मत दिखाओ") is None
    assert explicit_action("不要比心") is None
    assert explicit_action("别点赞") is None
    assert explicit_action("别比心，给我点个赞") == "thumbsup"
    assert strip_control(" आपका स्वागत है") == " आपका स्वागत है"
    assert strip_control("[emo=happy act=wave]\n आपका स्वागत है") == "आपका स्वागत है"


def test_speech_before_control_tag_is_released_and_tag_is_not_spoken():
    ctrl = ReplyControl(user_text="ताली बजाओ")
    early = ctrl.feed("नमस्ते, आज ")
    assert early.startswith("नमस्ते")
    assert "emo=" not in early
    assert ctrl.ready
    assert ctrl.act == "clap"
    rest = ctrl.feed("मौसम ठीक है।\n[emo=happy act=smile]")
    assert "emo=" not in rest
    assert "[" not in rest
    assert ctrl.emo == "happy"
    assert ctrl.act == "clap"
    leading = ReplyControl()
    assert leading.feed("[emo=happy act=wave]\nनमस्ते") == "नमस्ते"
    assert leading.emo == "happy"
    assert leading.act == "wave"
    oneshot = ReplyControl(user_text="दिल बनाओ")
    spoken = oneshot.feed("दिल बनाया!\n[emo=calm act=heart]\n")
    assert spoken.startswith("दिल बनाया!")
    assert "emo=" not in spoken
    assert oneshot.emo == "calm"
    assert oneshot.act == "heart"
    assert strip_control("दिल बनाया! ❤️") == "दिल बनाया!"
    assert strip_control("मैं नंबर नहीं ले सकती। कृपया दोबारा कहें।") == "मैं नंबर नहीं ले सकती।"
    assert "दोबारा" in strip_control("सुनाई नहीं दिया, कृपया दोबारा कहें।")
    assert reply_holds_still("सुनाई नहीं दिया, कृपया दोबारा कहें।")
    assert reply_holds_still("पूरी बात सुनाई नहीं दी। कृपया दोबारा कहें।")
    assert not reply_holds_still("दिल्ली, भारत की राजधानी है।")


def test_whisper_noise_cleanup_rejects_common_hallucinations():
    assert _clean("धन्यवाद।") == ""
    assert _clean("इब इड़ इप इफ इब इड़ इप इफ") == ""
    assert _clean("आज मौसम अच्छा है।") == "आज मौसम अच्छा है।"


def test_hindi_session_can_keep_english_when_allowed(monkeypatch):
    monkeypatch.setenv("HI_ALLOW_EN", "1")
    assert not _should_drop_other_language("hi", "en", 0.97, 0.0, short_clip=False)
    assert _decode_language("hi", "en", 0.97) == "en"
    assert _decode_language("hi", "en", 0.28) == "hi"
    assert _should_drop_other_language("hi", "zh", 0.90, 0.0, short_clip=False)
    monkeypatch.setenv("HI_ALLOW_EN", "0")
    assert _should_drop_other_language("hi", "en", 0.97, 0.0, short_clip=False)
    assert _decode_language("hi", "en", 0.97) == "hi"


def test_hi_decode_drops_non_devanagari_unless_english_allowed(monkeypatch):
    monkeypatch.setenv("HI_ALLOW_EN", "0")
    assert _decode_language("hi", "hi", 0.99) == "hi"
    assert _hi_non_devanagari_action("Where are you from?") == "drop"
    monkeypatch.setenv("HI_ALLOW_EN", "1")
    assert _hi_non_devanagari_action("Where are you from?") == "retry_en"
    assert _hi_non_devanagari_action("12345") == "drop"
