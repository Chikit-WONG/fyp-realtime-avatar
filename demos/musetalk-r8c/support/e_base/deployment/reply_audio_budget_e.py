"""Admission for complete speech clauses, using the bridge's PCM sample count.

The TTS service emits mono PCM16 WAV. The renderer resamples each WAV separately
with scipy.signal.resample_poly: its output length is ceil(n * 48000 / rate).
Never trust the optional duration supplied by the TTS JSON envelope.
"""
import io
import wave
from dataclasses import dataclass

RATE = 48000
LIMIT_SECONDS = 60
LIMIT_SAMPLES = RATE * LIMIT_SECONDS
LIMIT_MESSAGE = '这次先讲到这里，你可以说“继续”。'


class SpeechAudioError(ValueError):
    code = 'invalid_tts_audio'


@dataclass(frozen=True)
class AudioChunk:
    wav: bytes
    samples: int


def read_chunk(raw):
    """Validate our TTS contract and count exactly as the bridge resampler does."""
    try:
        if not isinstance(raw, bytes) or len(raw) > 4_000_000:
            raise ValueError('WAV byte limit')
        with wave.open(io.BytesIO(raw), 'rb') as audio:
            frames, rate = audio.getnframes(), audio.getframerate()
            if (audio.getnchannels() != 1 or audio.getsampwidth() != 2
                    or audio.getcomptype() != 'NONE' or rate <= 0
                    or frames > rate * 30):
                raise ValueError('Unexpected TTS WAV format or chunk duration')
            if len(audio.readframes(frames)) != frames * 2:
                raise ValueError('Truncated WAV samples')
        return AudioChunk(raw, (frames * RATE + rate - 1) // rate)
    except (ValueError, EOFError, wave.Error) as exc:
        raise SpeechAudioError('语音生成结果无效，请重试。') from exc


class ReplyAudioBudget:
    def __init__(self):
        self.reserved_samples = 0
        self.sent_samples = 0
        self.empty_chunks = 0
        self.limit_reached = False
        self.rejected_clause_samples = 0
        self.boundaries = []
        self.spoken = []
        self.partial_clause_samples = 0

    @property
    def remaining_samples(self):
        return LIMIT_SAMPLES - self.reserved_samples

    def reject(self, samples):
        self.limit_reached = True
        self.rejected_clause_samples = samples

    def reserve(self, text, chunks):
        total = sum(chunk.samples for chunk in chunks)
        if not total:
            raise SpeechAudioError('语音生成结果为空，请重试。')
        if total > self.remaining_samples:
            self.reject(total)
            return False
        self.reserved_samples += total
        self.boundaries.append((self.reserved_samples, text))
        return True

    def reserve_chunk(self, chunk):
        """Early-send control: admit a whole chunk without crossing the cap."""
        if not chunk.samples:
            raise SpeechAudioError('Cannot reserve an empty chunk')
        if chunk.samples > self.remaining_samples:
            self.reject(chunk.samples)
            return False
        self.reserved_samples += chunk.samples
        return True

    def finish_streamed_clause(self, text, start_samples):
        """Only fully generated clauses may be displayed or enter history."""
        if self.reserved_samples <= start_samples:
            raise SpeechAudioError('语音生成结果为空，请重试。')
        self.boundaries.append((self.reserved_samples, text))

    def partial_streamed_clause(self, start_samples):
        # Audio already sent cannot be retracted. Report this quality tradeoff
        # explicitly, and never claim the entire text was delivered.
        self.partial_clause_samples = self.reserved_samples - start_samples

    def confirm_sent(self, chunk):
        # Only successful renderer requests count as admitted audio.
        total = self.sent_samples + chunk.samples
        if total > self.reserved_samples or total > LIMIT_SAMPLES:
            raise RuntimeError('Speech admission accounting mismatch')
        self.sent_samples = total

    def delivered(self, output_samples):
        texts = []
        while self.boundaries and self.boundaries[0][0] <= min(output_samples, self.sent_samples):
            _, text = self.boundaries.pop(0)
            self.spoken.append(text)
            texts.append(text)
        return texts

    def evidence(self):
        return {'reply_limit_reached': self.limit_reached,
                'admitted_audio_s': self.sent_samples / RATE,
                'admitted_audio_samples': self.sent_samples,
                'reply_limit_s': LIMIT_SECONDS,
                'rejected_clause_audio_s_at_least': self.rejected_clause_samples / RATE,
                'partial_clause_audio_s': self.partial_clause_samples / RATE,
                'empty_tts_chunks_skipped': self.empty_chunks}
