"""Per-source-frame MuseTalk adapter; imports Torch only for real inference.

No downloads, GPU allocation, model load, network or server occurs at import.
Use audited locally cached official MuseTalk objects when running the adapter.
The previous fixed-image affine mask is deliberately not reused for moving video.
"""
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Callable
import numpy as np
from PIL import Image

from .continuity import Ticket, Media


@dataclass(frozen=True)
class PreparedFrame:
    source_index: int
    source_bgr: np.ndarray
    source_sha256: str
    latent: Any
    bbox: tuple[int, int, int, int]
    mouth_mask: np.ndarray  # uint8 full-frame alpha; reviewed mouth/lower-face ROI only


def validate_prepared(frame: PreparedFrame):
    image, mask = frame.source_bgr, frame.mouth_mask
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("source must be uint8 BGR")
    if sha256(image.tobytes()).hexdigest() != frame.source_sha256:
        raise ValueError("source frame bytes changed")
    if mask.dtype != np.uint8 or mask.shape != image.shape[:2] or not np.any(mask):
        raise ValueError("reviewed nonempty uint8 mask required")
    x1, y1, x2, y2 = frame.bbox
    height, width = mask.shape
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("invalid face bbox")
    outside = mask.copy()
    outside[y1:y2, x1:x2] = 0
    if np.any(outside):
        raise ValueError("mask must not alter body/background outside face bbox")


def composite_same_frame(frame: PreparedFrame, decoded_face_bgr: np.ndarray) -> np.ndarray:
    """Spatial mouth-mask feathering only; never blend two temporal poses."""
    validate_prepared(frame)
    face = np.asarray(decoded_face_bgr)
    if face.dtype != np.uint8 or face.ndim != 3 or face.shape[2] != 3:
        raise ValueError("decoded face must be uint8 BGR")
    x1, y1, x2, y2 = frame.bbox
    resized = np.asarray(Image.fromarray(face).resize((x2-x1, y2-y1), Image.Resampling.BILINEAR))
    out = frame.source_bgr.copy()
    alpha = frame.mouth_mask[y1:y2, x1:x2, None].astype("float32") / 255
    src = out[y1:y2, x1:x2]
    merged = np.rint(resized.astype("float32") * alpha + src * (1-alpha)).clip(0,255).astype("uint8")
    # Preserve the source byte-for-byte outside the reviewed nonzero mask.
    roi = out[y1:y2, x1:x2]
    np.copyto(roi, merged, where=alpha > 0)
    return out


class MuseBatchAdapter:
    """Batch executor can be the real Torch executor or a labelled CPU test double."""
    def __init__(self, prepared_frames, executor: Callable, *, batch_size=8, fps=25, sample_rate=16000):
        if not 8 <= batch_size <= 32:
            raise ValueError("prototype requires batch size 8..32; no hidden single-frame loop")
        if sample_rate % fps:
            raise ValueError("audio samples per output frame must be integral")
        self.frames = {f.source_index: f for f in prepared_frames}
        if len(self.frames) != len(prepared_frames) or not self.frames:
            raise ValueError("duplicate/empty source frames")
        for f in self.frames.values():
            validate_prepared(f)
            f.source_bgr.setflags(write=False)
            f.mouth_mask.setflags(write=False)
        self.executor = executor
        self.batch_size = batch_size
        self.pcm_bytes_per_frame = 2 * sample_rate // fps

    def render(self, tickets, whisper_features, pcm_frames):
        count = len(tickets)
        if not 1 <= count <= self.batch_size or len(whisper_features) != count or len(pcm_frames) != count:
            raise ValueError("one matching feature/audio per valid ticket required")
        if any(t.epoch != tickets[0].epoch for t in tickets):
            raise ValueError("do not batch different speech epochs")
        if any(tickets[i].tick != tickets[0].tick+i for i in range(count)):
            raise ValueError("display tickets must be consecutive")
        for pcm in pcm_frames:
            if not isinstance(pcm, bytes) or len(pcm) != self.pcm_bytes_per_frame:
                raise ValueError("PCM16 mono must cover exactly one frame, pad final tail explicitly")
        selected = [self.frames[t.source_index] for t in tickets]
        # Final partial batches are padded in inference only and trimmed before playback.
        padded = selected + [selected[-1]] * (self.batch_size-count)
        features = list(whisper_features) + [whisper_features[-1]] * (self.batch_size-count)
        faces = self.executor([f.latent for f in padded], features)
        if len(faces) != self.batch_size:
            raise RuntimeError("inference batch length mismatch")
        return [Media(ticket, composite_same_frame(frame, faces[i]), pcm_frames[i])
                for i, (ticket, frame) in enumerate(zip(tickets, selected))]


class TorchMuseExecutor:
    """Actual official MuseTalk UNet -> VAE path, not a simulated renderer.

    Caller supplies already-loaded vae, unet, pe from reviewed cached weights.
    GPU throughput / lip quality remain unverified for this new adapter.
    """
    def __init__(self, vae, unet, pe, device):
        self.vae, self.unet, self.pe, self.device = vae, unet, pe, device

    def __call__(self, latents, whisper_features):
        import torch
        if self.unet.model.training or self.vae.vae.training:
            raise RuntimeError("inference models must be in eval mode")
        with torch.inference_mode():
            latent_batch = torch.cat(latents, dim=0).to(self.device, dtype=self.unet.model.dtype)
            features = torch.stack(whisper_features, dim=0).to(self.device, dtype=self.unet.model.dtype)
            audio_embedding = self.pe(features)
            prediction = self.unet.model(
                latent_batch, torch.tensor([0], device=self.device),
                encoder_hidden_states=audio_embedding).sample
            return self.vae.decode_latents(prediction.to(dtype=self.vae.vae.dtype))


def prepare_reviewed_frames(source_frames_bgr, reviewed_bboxes, reviewed_masks, vae):
    """Prepare latents once from original video only, after ROI and seam review.

    Uses supplied official VAE. No guessed face detector, fixed-image eye transform,
    previous generated frame, or silent fallback to a missed detection is allowed.
    """
    if not len(source_frames_bgr) == len(reviewed_bboxes) == len(reviewed_masks):
        raise ValueError("every original frame requires its own reviewed ROI")
    prepared = []
    for i, (source, bbox, mask) in enumerate(zip(source_frames_bgr, reviewed_bboxes, reviewed_masks)):
        source, mask = np.array(source, copy=True), np.array(mask, copy=True)
        candidate = PreparedFrame(i, source, sha256(source.tobytes()).hexdigest(), None, tuple(bbox), mask)
        validate_prepared(candidate)
        x1, y1, x2, y2 = bbox
        crop = np.asarray(Image.fromarray(source[y1:y2, x1:x2]).resize((256,256), Image.Resampling.LANCZOS))
        latent = vae.get_latents_for_unet(crop)
        prepared.append(PreparedFrame(i, source, candidate.source_sha256, latent, tuple(bbox), mask))
    return prepared

