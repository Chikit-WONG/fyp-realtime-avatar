import numpy as np

from server.turn.speaker_lock import FirstSpeakerLock


class FakeEmbedder:
    def embed(self, pcm_f32, sample_rate=16000):
        if float(np.mean(pcm_f32)) >= 0:
            return np.asarray([1.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 1.0], dtype=np.float32)


def feed_until_action(lock, value, action):
    frame = np.full(lock.frame_samples, value, dtype=np.int16)
    for _ in range(32):
        keep, pending = lock.decide(frame, vad_prob=1.0, speech_th=0.5)
        if pending == action:
            return keep
    raise AssertionError(f"speaker lock never requested {action}")


def test_first_speaker_is_enrolled_and_a_new_speaker_is_rejected():
    lock = FirstSpeakerLock(FakeEmbedder(), min_lock_sec=0.72, frame_ms=80)

    assert feed_until_action(lock, 1000, "enroll") is True
    assert lock.enroll() == (True, "locked")

    lock.decide(np.zeros(lock.frame_samples, dtype=np.int16), vad_prob=0.0, speech_th=0.5)
    assert feed_until_action(lock, 1000, "check") is True
    assert lock.check() == (True, None)

    lock.decide(np.zeros(lock.frame_samples, dtype=np.int16), vad_prob=0.0, speech_th=0.5)
    assert feed_until_action(lock, -1000, "check") is True
    assert lock.check() == (False, "ignore")


def test_reset_forgets_the_enrolled_speaker():
    lock = FirstSpeakerLock(FakeEmbedder(), min_lock_sec=0.72, frame_ms=80)
    feed_until_action(lock, 1000, "enroll")
    lock.enroll()

    lock.reset()

    assert lock.ref is None
    assert lock.locked is False
    assert feed_until_action(lock, -1000, "enroll") is True
    assert lock.enroll() == (True, "locked")
