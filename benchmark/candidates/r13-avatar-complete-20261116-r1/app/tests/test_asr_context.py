from server.asr.context import build_asr_bias, strip_prompt_leak


def test_chinese_bias_uses_last_avatar_reply_entities_not_full_prompt():
    hist = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "我下周去北京找张三。"},
        {"role": "assistant", "content": "好，到了北京记得联系张三。"},
        {"role": "user", "content": "对了，阿里巴巴的会还开吗？"},
        {"role": "assistant", "content": "开，在杭州阿里巴巴园区。"},
    ]
    bias = build_asr_bias(hist, "zh")
    assert bias.prompt == ""
    words = bias.hotword.split()
    assert "杭州" in words
    assert "阿里巴巴园区" in words
    assert "北京" not in words
    assert "张三" not in words


def test_chinese_bias_keeps_names_drops_chat_fragments():
    hist = [
        {"role": "user", "content": "我下周去杭州阿里巴巴园区找张三。"},
        {"role": "assistant", "content": "杭州？那地方挺大的，记得带地图。"},
    ]
    words = build_asr_bias(hist, "zh").hotword.split()
    assert "阿里巴巴园区" in words
    assert "张三" in words
    assert "杭州" in words
    assert "那地方挺大" not in words
    assert "带地图" not in words
    assert "周去杭州" not in words
    assert "什么" not in words
    assert "可以" not in words
    assert "杭州阿" not in words
    assert "在杭州阿里巴巴园区" not in words
    assert not any(w != other and w in other for w in words for other in words)


def test_chinese_first_user_turn_has_no_bias():
    hist = [{"role": "system", "content": "persona"}]
    assert build_asr_bias(hist, "zh").hotword == ""


def test_hindi_has_no_asr_bias():
    hist = [
        {"role": "user", "content": "मेरा नाम राहुल है और मैं मुंबई में रहता हूँ।"},
        {"role": "assistant", "content": "नमस्ते राहुल। मुंबई अच्छी है।"},
    ]
    assert build_asr_bias(hist, "hi") == build_asr_bias(None, "hi") == build_asr_bias([], "hi")


def test_empty_history_has_no_bias():
    assert build_asr_bias([], "zh") == build_asr_bias(None, "zh")
    empty = build_asr_bias([{"role": "system", "content": "x"}], "zh")
    assert empty.hotword == ""
    assert empty.prompt == ""


def test_strip_prompt_leak_drops_prefix_only():
    assert strip_prompt_leak("नमस्ते राहुल, आप कैसे हैं?", "नमस्ते राहुल") == "आप कैसे हैं?"
    assert strip_prompt_leak("आज मौसम अच्छा है।", "नमस्ते") == "आज मौसम अच्छा है।"
