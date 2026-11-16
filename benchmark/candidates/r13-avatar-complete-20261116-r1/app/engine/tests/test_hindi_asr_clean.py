"""Long Hindi speech must not disappear at Whisper's generic noise filter."""
from engine.scripted_message import recover_short_hindi
from server.asr.whisper_asr import _clean


def test_live_hindi_sentence_survives_short_word_filter():
    text = "आज मेरा दिन बहुत बुरा था, मुझे थोड़ा दिलासा दो।"
    # 0.10.0 ships FireRedASR plus a relaxed Whisper clean, so this sentence now
    # survives upstream as well; the engine's recovery shim only has to keep the
    # variants upstream still rejects.
    assert _clean(text) == text
    assert recover_short_hindi(text) == text


def test_repeated_noise_stays_rejected():
    text = "इब इड़ इब इड़ इब इड़ इब इड़ इब इड़"
    assert _clean(text) == ""
    assert recover_short_hindi(text) == ""


def test_short_noise_and_english_are_not_recovered_as_hindi():
    assert recover_short_hindi("वे दोई दों") == ""
    assert recover_short_hindi("What is the name of your father?") == ""
