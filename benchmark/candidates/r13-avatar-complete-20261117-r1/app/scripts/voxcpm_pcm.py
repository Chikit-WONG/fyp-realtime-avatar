"""Clean the edges of one VoxCPM sentence before it is concatenated with the next.

Each request is a new generation. The decoder leaves a low-energy hiss after the
last syllable, and the first samples can click. Those two edges are what the
listener hears between sentences.

also: squeeze streaming prompt features to (T, P, D) so sticky merge does not
need patches in third_party/VoxCPM.
"""
from __future__ import annotations

import numpy as np

def as_prompt_feat(feat):
    """Streaming yields (B, T, P, D) or a list of (B, 1, P, D); cache wants (T, P, D)."""
    if feat is None:
        return None
    if isinstance(feat, (list, tuple)):
        parts = [p for p in (as_prompt_feat(x) for x in feat) if p is not None]
        if not parts:
            return None
        import torch
        return torch.cat(parts, dim=0)
    if not hasattr(feat, "detach"):
        return feat
    t = feat.detach().float().cpu().contiguous()
    while t.dim() > 3 and t.size(0) == 1:
        t = t.squeeze(0)
    if t.dim() != 3:
        return None
    return t


def newest_prompt_feat(feat):
    """Streaming window is the last few patches; only the newest one is new audio."""
    if isinstance(feat, (list, tuple)) and feat:
        return as_prompt_feat(feat[-1])
    return as_prompt_feat(feat)


def cat_prompt_feat(parts):
    packed = [p for p in (as_prompt_feat(x) for x in parts) if p is not None]
    if not packed:
        return None
    import torch
    return torch.cat(packed, dim=0)


_FRAME_SEC = 0.02
_VOICE_RMS = 0.018
_TAIL_KEEP_SEC = 0.05
_FADE_SEC = 0.012


def pcm_rms(pcm: bytes) -> float:
    if len(pcm) < 4:
        return 0.0
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((x / 32768.0) ** 2)))


def fade_pcm(pcm: bytes, sr: int, *, fade_in: float = 0.0, fade_out: float = 0.0) -> bytes:
    if len(pcm) < 4:
        return pcm
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    n = int(x.size)
    fade_in_n = min(n // 4, int(round(sr * fade_in)))
    fade_out_n = min(n // 4, int(round(sr * fade_out)))
    if fade_in_n > 1:
        x[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
    if fade_out_n > 1:
        x[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)
    return np.clip(np.rint(x), -32768, 32767).astype("<i2").tobytes()


class SentenceEdge:
    """Pass speech through immediately. Drop the quiet hiss after the sentence ends."""

    def __init__(self, sr: int):
        self.sr = sr
        self._frame = max(2, int(sr * _FRAME_SEC)) * 2
        self._keep = max(2, int(sr * _TAIL_KEEP_SEC)) * 2
        self._quiet = bytearray()
        self._voiced = False
        self.dropped_bytes = 0

    def push(self, pcm: bytes) -> list[bytes]:
        if len(pcm) < 2:
            return []
        if len(pcm) % 2:
            pcm = pcm[:-1]
        out: list[bytes] = []
        self._quiet.extend(pcm)
        frame = self._frame
        while len(self._quiet) >= frame:
            voiced_at = None
            i = 0
            while i + frame <= len(self._quiet):
                if pcm_rms(bytes(self._quiet[i:i + frame])) >= _VOICE_RMS:
                    voiced_at = i
                    break
                i += frame
            if voiced_at is None:
                break
            if not self._voiced and voiced_at > self._keep:
                drop = voiced_at - self._keep
                drop -= drop % 2
                self.dropped_bytes += drop
                del self._quiet[:drop]
                voiced_at -= drop
            end = voiced_at + frame
            piece = bytes(self._quiet[:end])
            del self._quiet[:end]
            if not self._voiced:
                piece = fade_pcm(piece, self.sr, fade_in=_FADE_SEC)
                self._voiced = True
            out.append(piece)
        return out

    def finish(self) -> list[bytes]:
        frame = self._frame
        last = -1
        i = 0
        while i + frame <= len(self._quiet):
            if pcm_rms(bytes(self._quiet[i:i + frame])) >= _VOICE_RMS:
                last = i
            i += frame
        if last < 0:
            self.dropped_bytes += len(self._quiet)
            self._quiet.clear()
            return []
        end = min(len(self._quiet), last + frame + self._keep)
        end -= end % 2
        self.dropped_bytes += len(self._quiet) - end
        piece = fade_pcm(bytes(self._quiet[:end]), self.sr, fade_out=_FADE_SEC)
        self._quiet.clear()
        return [piece] if piece else []
