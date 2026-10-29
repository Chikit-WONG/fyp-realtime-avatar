"""Bounded output admission for speculative LiveAct rendering.

The renderer may compute an incomplete clause. None of its uncommitted samples
may be sent to the browser. Intermediate releases end on a whole video frame;
the final frame keeps every committed PCM sample and pads only its remainder.
One native packet (at most 32 frames) is retained at a time. TTS and append run
independently, so waiting for a commit never waits for another renderer packet.
"""
import asyncio
import base64
import json

from reply_audio_budget import RATE, LIMIT_SAMPLES, SpeechAudioError


class MediaGate:
    FPS = 20
    SAMPLES_PER_FRAME = RATE // FPS
    MAX_PACKET_FRAMES = 32
    MAX_PACKET_BYTES = 16 * 1024 * 1024

    def __init__(self):
        self.pending = None
        self.raw_next_frame = 0
        self.visible_next_frame = 0
        self.committed_samples = 0
        self.final_samples = None
        self.discarded_frames = 0
        self.padding_samples = 0
        self.peak_pending_frames = 0

    def feed(self, packet):
        if self.pending is not None:
            raise SpeechAudioError('Media gate exceeded its one-packet bound')
        frames = packet.get('frames')
        start = packet.get('frame_start')
        if (packet.get('type') != 'media' or packet.get('fps') != self.FPS
                or packet.get('sample_rate') != RATE
                or isinstance(start, bool) or not isinstance(start, int)
                or start != self.raw_next_frame
                or not isinstance(frames, list) or not 1 <= len(frames) <= self.MAX_PACKET_FRAMES
                or any(not isinstance(frame, str) or not frame for frame in frames)):
            raise SpeechAudioError('Invalid renderer media sequence')
        if (start + len(frames)) * self.SAMPLES_PER_FRAME > LIMIT_SAMPLES:
            raise SpeechAudioError('Renderer media exceeds the speech limit')
        audio = packet.get('audio')
        if not isinstance(audio, str) or len(audio) + sum(map(len, frames)) > self.MAX_PACKET_BYTES:
            raise SpeechAudioError('Renderer media packet too large')
        try:
            pcm = base64.b64decode(audio, validate=True)
        except (ValueError, TypeError) as exc:
            raise SpeechAudioError('Invalid renderer PCM encoding') from exc
        if len(pcm) != len(frames) * self.SAMPLES_PER_FRAME * 2:
            raise SpeechAudioError('Renderer frame and PCM boundaries differ')
        self.pending = (start, frames, pcm)
        self.raw_next_frame += len(frames)
        self.peak_pending_frames = max(self.peak_pending_frames, len(frames))

    def release(self, committed_samples, final=False):
        if (isinstance(committed_samples, bool) or not isinstance(committed_samples, int)
                or not self.committed_samples <= committed_samples <= LIMIT_SAMPLES
                or self.final_samples is not None and committed_samples != self.final_samples):
            raise SpeechAudioError('Invalid committed media boundary')
        self.committed_samples = committed_samples
        if final:
            self.final_samples = committed_samples
        if self.pending is None:
            return None
        start, frames, pcm = self.pending
        q = self.SAMPLES_PER_FRAME
        allowed = (committed_samples + q - 1) // q if final else committed_samples // q
        count = max(0, min(len(frames), allowed - start))
        packet = None
        if count:
            if start != self.visible_next_frame:
                raise SpeechAudioError('Visible media is not contiguous')
            end_samples = (start + count) * q
            visible_pcm = pcm[:count * q * 2]
            if final and end_samples > committed_samples:
                padding = end_samples - committed_samples
                visible_pcm = visible_pcm[:-padding * 2] + bytes(padding * 2)
                self.padding_samples += padding
            packet = {'type': 'media', 'fps': self.FPS, 'sample_rate': RATE,
                      'frame_start': start, 'frames': frames[:count],
                      'audio': base64.b64encode(visible_pcm).decode()}
            self.visible_next_frame += count
        remainder = len(frames) - count
        if final:
            self.discarded_frames += remainder
            self.pending = None
        elif remainder:
            self.pending = (start + count, frames[count:], pcm[count * q * 2:])
        else:
            self.pending = None
        return packet

    def finish(self, budget):
        expected = (budget.committed_samples + self.SAMPLES_PER_FRAME - 1) // self.SAMPLES_PER_FRAME
        if (not budget.input_finished or budget.final_samples_ack != budget.committed_samples
                or budget.committed_samples <= 0 or self.pending is not None
                or self.visible_next_frame != expected):
            raise SpeechAudioError('Renderer EOS does not cover committed media')

    def evidence(self):
        return {'gate_discarded_raw_frames': self.discarded_frames,
                'gate_final_padding_samples': self.padding_samples,
                'gate_peak_pending_frames': self.peak_pending_frames,
                'visible_media_frames': self.visible_next_frame,
                'visible_media_pcm_samples': self.visible_next_frame * self.SAMPLES_PER_FRAME}


async def validated_lines(lines, budget, gate, check, observe_raw):
    """Release a last buffered packet on commit even with no more raw packets."""
    async for line in lines:
        await check()
        if not line:
            continue
        packet = json.loads(line)
        observe_raw(packet)
        if packet.get('type') != 'media':
            yield line
            continue
        gate.feed(packet)
        while gate.pending is not None:
            # Clear BEFORE inspecting the boundary; a later commit sets it again.
            budget.changed.clear()
            await check()
            admitted = gate.release(budget.committed_samples, budget.input_finished)
            if admitted is not None:
                yield json.dumps(admitted, separators=(',', ':'))
            if gate.pending is not None:
                try:
                    await asyncio.wait_for(budget.changed.wait(), timeout=.1)
                except asyncio.TimeoutError:
                    pass
