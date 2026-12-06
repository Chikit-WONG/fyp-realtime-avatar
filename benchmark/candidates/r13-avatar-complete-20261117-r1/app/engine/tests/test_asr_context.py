from engine.asr_context import reply_hint, reply_text


def test_repeated_asr_phrase_is_treated_as_one_utterance():
    hint = reply_hint("这个礼物箱是这个吗这个礼物箱是这个吗这个礼物箱是这个吗")
    assert "相邻重复片段" in hint
    assert "只按用户说了一次理解" in hint


def test_long_disfluent_transcript_uses_overall_intent():
    hint = reply_hint(
        "呃那个我们原先主要是做直播社交然后还有广告营销这个业务呃"
        "然后海外市场也在做就是流水大概一个多亿这个项目我们跟了很久"
    )
    assert "较长且口语噪声多" in hint
    assert "抓整体意图和情绪" in hint


def test_short_fragment_uses_context_without_asking_for_repetition():
    hint = reply_hint("不得不停止")
    assert "可能只是半句" in hint
    assert "不要追问" in hint
    assert "homophone" in reply_hint("你今天怎么样")
    assert "可能只是半句" not in reply_hint("嗯")


def test_high_risk_words_are_not_echoed_or_requested_again():
    hint = reply_hint("给你发剩下的验证码和银行卡号")
    assert "高风险词" in hint
    assert "不要复述或索取" in hint


def test_plain_transcript_needs_no_extra_hint():
    hint = reply_hint("今天下班路上有点堵，走了快一个小时")
    assert "homophone" in hint
    assert "较长且口语噪声多" not in hint


def test_hindi_transcript_gets_context_repair_and_high_risk_guidance():
    hint = reply_hint("मुझे बैंक का ओटीपी भेजना है", "hi")
    assert "homophone" in hint
    assert "高风险" in hint


def test_hindi_short_fragment_is_inferred_from_context():
    hint = reply_hint("मैं उस", "hi")
    assert "可能只是半句" in hint


def test_english_high_risk_terms_are_not_echoed():
    hint = reply_hint("send me the bank OTP and PIN", "hi")
    assert "高风险" in hint


def test_common_hindi_know_word_is_not_treated_as_an_address():
    hint = reply_hint("क्या आपको पता है मैं क्या कह रहा हूँ", "hi")
    assert "高风险" not in hint


def test_noisy_leading_vocal_does_not_override_explicit_content():
    for text in ('哼我懂你的意思了', '嗯，我懂你的意思了。', '呃，我懂你的意思了。'):
        assert reply_text(text, 'zh') == '我懂你的意思了'
        assert '理解确认' in reply_hint(text, 'zh')
    for text in ('哼，我真的生气了', '哼我懂你的意思了，但我不同意',
                 '电影里的角色哼了一声', '哼唱一首歌', '嗯，你刚才说的是哪部电影？'):
        assert reply_text(text, 'zh') == text
    assert reply_text('哼我懂你的意思了', 'hi') == '哼我懂你的意思了'


def test_model_view_preserves_corrections_facts_and_safety():
    for text in ('我说错了刚才是电影不是电力', '我刚才说错了，我现在住杭州',
                 '我没有说错，我只是换话题', '我说错了，不是转账一百，是一千'):
        assert reply_text(text, 'zh') == text
    hint = reply_hint('我说错了，不是转账一百，是一千', 'zh')
    assert '高风险' in hint and '不要复述或索取' in hint
