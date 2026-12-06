"""Verify that both startup and platform persona updates use the host policy."""
from dataclasses import replace
import re

import pytest

from engine import host_prompt
from server import config, persona_store


def test_startup_and_platform_profiles_share_composer(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "compose_system_prompt", config.compose_system_prompt)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    models = replace(config.CONFIG.models, lang="zh", persona_style="host")
    monkeypatch.setattr(config.CONFIG, "models", models)
    monkeypatch.setattr(persona_store, "PERSONA_PATH", tmp_path / "persona.json")
    host_prompt.install()
    assert host_prompt.install() is False
    assert models.system_prompt == host_prompt.compose_host_prompt(models.persona)
    persona_store.load_persona_into_config()
    assert models.system_prompt == host_prompt.compose_host_prompt(models.persona)
    persona_store.apply_persona("你叫小雨，喜欢电影。", persist=False, models=models)
    assert models.system_prompt == host_prompt.compose_host_prompt("你叫小雨，喜欢电影。")
    assert not (tmp_path / "persona.json").exists()


def test_other_styles_and_languages_keep_upstream_prompt_and_add_action_policy(monkeypatch):
    original = config.compose_system_prompt
    before = {(lang, style): original("profile", lang, style)
              for lang, style in [("zh", "neutral"), ("hi", "host")]}
    monkeypatch.setattr(config, "compose_system_prompt", original)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    monkeypatch.setattr(config.CONFIG, "models", replace(config.CONFIG.models))
    host_prompt.install()
    for (lang, style), prompt in before.items():
        rules = host_prompt.action_rules(lang)
        source_rules = config.control_rules(lang)
        base = prompt.replace(source_rules, host_prompt._control_format(lang, source_rules))
        expected = base if base.endswith(rules) else base + "\n\n" + rules
        assert config.compose_system_prompt("profile", lang, style) == expected


def test_custom_profile_limit_and_empty_profile(monkeypatch):
    monkeypatch.setattr(config, "compose_system_prompt", config.compose_system_prompt)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    monkeypatch.setattr(config.CONFIG, "models", replace(config.CONFIG.models))
    host_prompt.install()
    assert config.compose_system_prompt("", "zh", "host") == host_prompt.compose_host_prompt(config.default_persona("zh"))
    prompt = config.compose_system_prompt("雨" * 3000, "zh", "host")
    assert "雨" * 2000 in prompt
    assert "雨" * 2001 not in prompt


@pytest.mark.parametrize("policy", ["", "on_request"])
def test_custom_non_host_system_prompt_is_preserved(monkeypatch, policy):
    # Exercise initial installation even when app collection installed it first.
    monkeypatch.delattr(config.compose_system_prompt, "_dh_host_prompt", raising=False)
    monkeypatch.setattr(config, "compose_system_prompt", config.compose_system_prompt)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    monkeypatch.setenv("DH_REPLY_MOTION", policy)
    models = replace(config.CONFIG.models, lang="zh", persona_style="neutral", system_prompt="custom system policy")
    monkeypatch.setattr(config.CONFIG, "models", models)
    host_prompt.install()
    expected = host_prompt.action_rules("zh") if policy else host_prompt.ACTION_RULES
    assert models.system_prompt == "custom system policy\n\n" + expected
    assert ("本次对话只在用户明确请你做动作时选择动作" in models.system_prompt) == bool(policy)


def test_hindi_language_switch_and_persona_update_share_motion_rules(monkeypatch):
    monkeypatch.setattr(config, "compose_system_prompt", config.compose_system_prompt)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    monkeypatch.setattr(config.CONFIG, "models", replace(config.CONFIG.models))
    host_prompt.install()
    models = config.models_for_lang(replace(config.CONFIG.models, lang="zh"), "hi")
    rules = host_prompt.action_rules("hi")
    assert models.system_prompt.endswith(rules)
    assert 'English sentence in JSON double quotes' in rules
    assert 'Spoken replies stay in Hindi' in rules
    persona = "आपका नाम मीरा है। आप शांत और संकोची हैं।"
    persona_store.apply_persona(persona, lang="hi", models=models, persist=False)
    assert persona in models.system_prompt and models.system_prompt.endswith(rules)
    assert host_prompt.ACTION_RULES not in models.system_prompt
    assert "ACTION दो प्रकार के हैं" not in models.system_prompt
    assert "ज़्यादातर उत्तर में एक स्वाभाविक छोटा हावभाव ज़रूर दो" not in models.system_prompt


def test_hindi_only_startup_removes_old_mandatory_gestures(monkeypatch):
    monkeypatch.delattr(config.compose_system_prompt, "_dh_host_prompt", raising=False)
    monkeypatch.setattr(config, "compose_system_prompt", config.compose_system_prompt)
    monkeypatch.setattr(persona_store, "compose_system_prompt", persona_store.compose_system_prompt)
    models = replace(config.CONFIG.models, lang="hi", persona_style="host",
                     system_prompt="custom Hindi identity\n" + config.control_rules("hi"))
    monkeypatch.setattr(config.CONFIG, "models", models)
    host_prompt.install()
    assert "custom Hindi identity" in models.system_prompt
    assert models.system_prompt.endswith(host_prompt.action_rules("hi"))
    assert "ACTION दो प्रकार के हैं" not in models.system_prompt


def test_hindi_control_tag_follows_the_complete_spoken_reply():
    prompt = host_prompt._control_format("hi", config.control_rules("hi"))
    assert "पूरा जवाब पहले पूरा करें" in prompt
    assert "मज़ाक या कहानी" in prompt
    assert "अंत या पंचलाइन" in prompt
    assert "सिर्फ़ सवाल या सेटअप पूरा जवाब नहीं है" in prompt
    assert "पंचलाइन या कहानी का अंत" in prompt
    assert "ज़रूरी कारण और नतीजा दोनों दें" in prompt
    assert "मैंने होमवर्क नहीं किया" in prompt
    assert "भारी बूंदें बारिश बनकर गिरती हैं" in prompt
    assert "पहला पूरा बोला जाने वाला वाक्य लिखें, फिर" not in prompt
    assert "पिछली बातचीत के आधार पर सबसे संभावित अर्थ" in prompt
    assert "संदिग्ध शब्द दोहराएं नहीं" in prompt
    assert "केवल तभी एक छोटा सवाल पूछें" in prompt
    assert "सुनाई नहीं दिया कहें और दोबारा बोलने को कहें" not in prompt


def test_shipped_profile_has_interests_but_custom_identity_wins():
    upstream, default = host_prompt._default_profiles()
    assert default in host_prompt.compose_host_prompt(upstream)
    assert "不要提系统、模型" not in host_prompt.compose_host_prompt(upstream)
    custom = "你叫小雨，今年28岁，在杭州，喜欢古典音乐，不喜欢悬疑片。"
    prompt = host_prompt.compose_host_prompt(custom)
    assert custom in prompt
    assert default not in prompt


def test_host_policy_infers_noisy_asr_and_limits_questioning():
    prompt = host_prompt.compose_host_prompt("你叫小雨，喜欢电影。")
    for text in (
        "语音识别转写",
        "还原最可能的说话意图",
        "不要把明显可疑的词当事实",
        "不要先问「文章？你是说文章吗」",
        "改用「你刚说的那个」",
        "连续两轮已经问过",
        "用户这轮不是明确提问时，默认整轮不要提问",
        "不要二选一追问",
        "不要逐点替他总结",
        "只有非常开心",
        "会换成开心的声音",
        "平时高兴、附和、推荐、聊得起劲都写 calm",
    ):
        assert text in prompt
    control = host_prompt._control_format("zh", config.control_rules("zh"))
    assert "按最近上下文推测最可能的意思" in control
    assert "只有非常开心才用" in control
    assert "识别不清时请对方重说" not in control


@pytest.mark.parametrize("user,text", [
    ("不用一直问我啦", "[emo=calm act=none]\n好，那我不问了，你看着办。"),
    ("改天有空再来", "[emo=happy act=smile]\n行啊，那你先忙，下次见。"),
    ("拜拜", "[emo=gentle act=none]\n拜拜。"),
    ("我明早六点得出门", "[emo=sad act=none]\n六点？这也太早了，那今晚得早点歇着。"),
])
def test_model_reply_controls_stay_out_of_spoken_text(monkeypatch, user, text):
    """Captured model replies exercise split control tags without lab artifacts."""
    from engine.tts_emotion import style_prefix
    from server.llm.control import ReplyControl, strip_control

    monkeypatch.setenv("DH_TTS_EMOTION", "1")
    monkeypatch.setenv("DH_TTS_EMOTION_STYLE_LANG", "native")
    tag = re.match(r"^\[emo=(\w+) act=(\w+)\]\n", text)
    assert tag
    for size in (1, 3, 11, len(text)):
        ctrl = ReplyControl(user_text=user)
        spoken = []
        for offset in range(0, len(text), size):
            fragment = ctrl.feed(text[offset:offset + size])
            if fragment.strip():
                assert ctrl.ready and ctrl.emo == tag[1]
            spoken.append(fragment)
        spoken.append(ctrl.flush())
        body = "".join(spoken).strip()
        assert body == strip_control(text).strip()
        assert "[emo=" not in body and "act=" not in body
        # Emotion still drives non-TTS controls, but VoxCPM must receive no
        # parenthesized delivery prefix because it destabilizes the timbre.
        assert style_prefix(ctrl.emo, body) == ""
