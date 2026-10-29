import numpy as np
import pytest

from engine.tests.tts_trim_timing_probe import replay, timing


def sample():
    quiet = bytes(16000)  # 500 ms / 16 kHz
    tail = np.concatenate([np.zeros(6080), np.full(1600, 2000)]).astype('<i2').tobytes()
    return quiet, tail


@pytest.mark.parametrize('arrival,expected_advantage', [(80., 170.), (2000., -300.)])
def test_estimate_accounts_for_waiting_and_starvation(arrival, expected_advantage):
    quiet, tail = sample()
    raw = timing([(50., quiet), (arrival, tail)], 16000)
    trimmed = timing([(arrival, (quiet + tail)[6400:])], 16000)
    assert raw['voice_offset_ms'] == 880
    assert trimmed['voice_offset_ms'] == 680
    key = 'audio_only_400ms_gate_voice_estimate_ms'
    assert raw[key] - trimmed[key] == expected_advantage


def test_no_speech_is_not_assigned_a_first_voice_time():
    result = timing([(5., bytes(3200))], 16000)
    assert result['voice_offset_ms'] is None
    assert result['audio_only_400ms_gate_voice_estimate_ms'] is None


@pytest.mark.asyncio
async def test_replay_preserves_suffix_and_original_chunk_schedule():
    quiet, tail = sample()
    chunks = [(5., quiet), (10., tail)]
    default = await replay(chunks, 16000, 500)
    extended = await replay(chunks, 16000, 1000)
    assert default['removed_ms'] == 0
    assert extended['removed_ms'] == 200
    assert default['first_output_ms'] >= 5
    assert extended['first_output_ms'] >= 10
    assert default['voice_offset_ms'] - extended['voice_offset_ms'] == 200
