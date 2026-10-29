import numpy as np

from server.turn.smart_turn import fit_turn_audio


def test_short_clip_is_left_padded():
    audio = np.ones(1600, dtype=np.float32)
    out = fit_turn_audio(audio, 8000)
    assert out.shape == (8000,)
    assert np.all(out[:6400] == 0)
    assert np.all(out[-1600:] == 1)


def test_long_clip_keeps_the_tail():
    audio = np.arange(20, dtype=np.float32)
    out = fit_turn_audio(audio, 8)
    assert np.array_equal(out, audio[-8:])
