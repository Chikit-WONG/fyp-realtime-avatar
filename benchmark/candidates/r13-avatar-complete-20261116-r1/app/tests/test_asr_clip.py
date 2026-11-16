import numpy as np

from server.asr.clip import first_speech_frame_index, pick_asr_text, trim_leading_silence


def test_trim_leading_silence_keeps_the_quiet_tail():
    lead = np.zeros(16000, dtype=np.int16)
    speech = np.full(8000, 2000, dtype=np.int16)
    tail = np.full(2000, 80, dtype=np.int16)  # 啊：轻，但不能切掉
    wav = np.concatenate([lead, speech, tail])
    out = trim_leading_silence(wav)
    assert out[0] != 0 or len(out) < len(wav)
    assert len(out) == 80 * 16 + 8000 + 2000
    assert out[-1] == 80


def test_silent_preroll_is_not_fed_to_asr():
    quiet = [np.zeros(1280, dtype=np.int16) for _ in range(6)]
    speech = [np.full(1280, 3000, dtype=np.int16)]
    frames = quiet + speech
    assert first_speech_frame_index(frames) == len(quiet) - 1
    assert first_speech_frame_index(quiet) == len(quiet)


def test_pick_asr_text_keeps_stream_particle_and_final_correction():
    assert pick_asr_text("很奇怪啊", "很奇怪") == "很奇怪啊"
    assert pick_asr_text("打电话呀", "打电话") == "打电话呀"
    assert pick_asr_text("没有有", "没有") == "没有"
    assert pick_asr_text("你干嘛", "你在干嘛") == "你在干嘛"
    assert pick_asr_text("没想", "没想好") == "没想好"
    assert pick_asr_text("没有啊", "") == "没有啊"
    assert pick_asr_text("", "没有") == "没有"
    assert pick_asr_text("没有啊", "没有啊。") == "没有啊。"
    assert pick_asr_text("意思说", "思是说") == "意思说"
    assert pick_asr_text("我的意思是说", "我的意思是说") == "我的意思是说"
