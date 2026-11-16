"""Real-time, chunk-wise Avatar-Forever driver.

The upstream ``ARA2VidDistilledPipeline`` needs the whole audio file up-front and
denoises every AR chunk before decoding anything.  This module re-uses its
internals to run a *stateful* loop instead:

    window = [sink chunk][previous chunk][new chunk]

Only the new chunk is noised/denoised; the sink chunk (identity anchor) and the
previous chunk are pasted as clean latents (exactly what the AR loop does with
``--ar-sink-first-chunk --ar-history-chunks 1 --ar-relative-positions``).  The
new chunk is then VAE-decoded together with the last latent frame of the previous
chunk as temporal prefix, so the video stays continuous across chunks.

Audio latents run at 25 latent-frames/s, i.e. one per video frame at 25 fps.
The causal video VAE maps ``n`` latent frames to ``8*(n-1)+1`` pixel frames, so
the sink chunk (K latent frames) covers ``8K-7`` frames and every appended chunk
adds ``8*K`` frames (K=4 -> 32 frames = 1.28 s of audio per step).

This module must be executed inside the avatarforever ``.venv``.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.model.audio_vae import encode_audio as vae_encode_audio
from ltx_core.model.video_vae import decode_video as vae_decode_video
from ltx_core.types import Audio, AudioLatentShape, VideoPixelShape
from ltx_pipelines import ARA2VidDistilledPipeline
from ltx_pipelines.a2vid_distilled import LatentConditioningInput
from ltx_pipelines.utils import euler_denoising_loop
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.helpers import (
    cleanup_memory,
    combined_image_conditionings,
    denoise_video_only,
    simple_denoising_func,
)

log = logging.getLogger("avatar.streaming")

AUDIO_SR = 16000
FPS = 25
LATENT_FPS = 25  # 16000 / 160 / 4
TEMPORAL_DOWN = 8  # video VAE temporal compression (8n+1 frames)

DEFAULT_PROMPT = (
    "A person is talking to the camera in a video call, natural facial expressions, "
    "subtle head movements, steady framing, soft indoor lighting."
)


def _pixel_frames(latent_frames: int) -> int:
    """Causal video VAE: first latent frame <-> 1 pixel frame, every further latent frame <-> 8."""
    return TEMPORAL_DOWN * (latent_frames - 1) + 1


class StreamingAvatar:
    """Stateful audio-to-video generator producing ``8*K`` frames per :meth:`step`."""

    def __init__(
        self,
        *,
        checkpoint_path: str,
        gemma_root: str,
        prompt: str = DEFAULT_PROMPT,
        image_path: Optional[str] = None,
        height: int = 512,
        width: int = 320,
        chunk_latent_frames: int = 4,
        seed: int = 0,
        quantization=None,
        device: str = "cuda:0",
        cache_dir: Optional[str] = None,
        decode_prefix_latent_frames: int = 1,
    ) -> None:
        if height % 32 or width % 32:
            raise ValueError("height/width must be multiples of 32 (one-stage pipeline)")
        self.device = torch.device(device)
        self.height, self.width = height, width
        self.K = int(chunk_latent_frames)
        self.chunk_frames = TEMPORAL_DOWN * self.K  # video frames emitted per step
        self.chunk_samples = self.chunk_frames * AUDIO_SR // FPS  # 16 kHz samples per step
        self.decode_prefix = max(1, int(decode_prefix_latent_frames))
        self.cache_dir = Path(cache_dir or Path(checkpoint_path).parent / "avatar_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        self.pipeline = ARA2VidDistilledPipeline(
            distilled_checkpoint_path=checkpoint_path,
            spatial_upsampler_path=None,
            gemma_root=gemma_root,
            loras=(),
            device=self.device,
            quantization=quantization,
        )
        self.dtype = self.pipeline.dtype
        self.components = self.pipeline.pipeline_components
        ledger = self.pipeline.model_ledger

        # 1) prompt context (Gemma) -- computed once and cached on disk
        self.v_ctx, self.a_ctx = self._prompt_context(prompt)

        # 2) resident modules
        self.audio_encoder = ledger.audio_encoder()
        self.video_encoder = ledger.video_encoder()
        self.video_decoder = ledger.video_decoder()
        extra = self.pipeline._channel_condition_extra_config(
            first_frame_channel_condition_latent=None,
            stage2_first_frame_channel_condition_latent=None,
            init="zero",
            mode="add",
            fallback_channel_dim=self.components.video_latent_channels,
        )
        self.transformer = ledger.transformer(extra_config=extra)
        log.info("models loaded in %.1fs", time.time() - t0)

        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.noiser = GaussianNoiser(generator=self.generator)
        self.stepper = EulerDiffusionStep()
        self.sigmas = torch.tensor(DISTILLED_SIGMA_VALUES, device=self.device, dtype=torch.float32)

        # 3) state
        self.sink_latent: Optional[torch.Tensor] = None  # [1,C,K,h,w]
        self.prev_latent: Optional[torch.Tensor] = None
        self.channel_first: Optional[torch.Tensor] = None  # [1,C,1,h,w]
        self.sink_audio: Optional[torch.Tensor] = None  # [1,8,8K+1,16] silence
        self.prev_audio: Optional[torch.Tensor] = None  # [1,8,8K,16]
        self.prev_pcm = np.zeros(self.chunk_samples, dtype=np.float32)
        self.step_idx = 0

        self.bootstrap_frames = self._bootstrap(image_path)

    # ------------------------------------------------------------------ setup
    def _prompt_context(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        key = hashlib.sha1(prompt.encode()).hexdigest()[:16]
        f = self.cache_dir / f"prompt_ctx_{key}.pt"
        if f.exists():
            d = torch.load(f, map_location=self.device)
            log.info("prompt context loaded from cache %s", f.name)
            return d["video"], d["audio"]
        ledger = self.pipeline.model_ledger
        t0 = time.time()
        text_encoder = ledger.text_encoder()
        proc = ledger.gemma_embeddings_processor()
        with torch.inference_mode():
            hidden, mask = text_encoder.encode(prompt)
            out = proc.process_hidden_states(hidden, mask)
        v, a = out.video_encoding.detach().clone(), out.audio_encoding.detach().clone()
        del text_encoder, proc, hidden, mask, out
        cleanup_memory()
        torch.save({"video": v.cpu(), "audio": a.cpu(), "prompt": prompt}, f)
        log.info("prompt encoded with Gemma in %.1fs (cached to %s)", time.time() - t0, f.name)
        return v.to(self.device), a.to(self.device)

    def _shape(self, latent_frames: int) -> VideoPixelShape:
        return VideoPixelShape(batch=1, frames=_pixel_frames(latent_frames), width=self.width, height=self.height, fps=FPS)

    def _denoise_fn(self):
        return simple_denoising_func(video_context=self.v_ctx, audio_context=self.a_ctx, transformer=self.transformer)

    def _loop(self, sigmas, video_state, audio_state, stepper):
        return euler_denoising_loop(
            sigmas=sigmas, video_state=video_state, audio_state=audio_state, stepper=stepper, denoise_fn=self._denoise_fn()
        )

    @torch.inference_mode()
    def encode_pcm(self, pcm16k: np.ndarray) -> torch.Tensor:
        """Encode mono float32 16 kHz PCM -> audio latent [1, 8, F, 16] (F ~= 25 * seconds)."""
        wav = torch.from_numpy(np.ascontiguousarray(pcm16k, dtype=np.float32))
        wav = wav.unsqueeze(0).repeat(2, 1).unsqueeze(0)  # [1, 2(stereo), N]
        latent = vae_encode_audio(Audio(waveform=wav, sampling_rate=AUDIO_SR), self.audio_encoder)
        return latent.to(self.dtype)

    def _fit_audio(self, latent: torch.Tensor, frames: int, *, take_last: bool = False) -> torch.Tensor:
        cur = latent.shape[2]
        if cur >= frames:
            return latent[:, :, -frames:] if take_last else latent[:, :, :frames]
        pad = latent[:, :, -1:].expand(-1, -1, frames - cur, -1)
        return torch.cat([latent, pad], dim=2)

    @torch.inference_mode()
    def _bootstrap(self, image_path: Optional[str]) -> np.ndarray:
        """Generate the sink chunk (identity anchor) from the reference image + silence."""
        t0 = time.time()
        shape = self._shape(self.K)
        images = [ImageConditioningInput(path=image_path, frame_idx=0, strength=1.0)] if image_path else []
        conds = combined_image_conditionings(
            images=images, height=self.height, width=self.width, video_encoder=self.video_encoder,
            dtype=self.dtype, device=self.device,
        )
        n_audio = AudioLatentShape.from_duration(batch=1, duration=shape.frames / FPS).frames  # 8K+1
        silence = np.zeros(int((n_audio + 8) * AUDIO_SR / LATENT_FPS), dtype=np.float32)
        self.sink_audio = self._fit_audio(self.encode_pcm(silence), n_audio)

        state = denoise_video_only(
            output_shape=shape, conditionings=conds, noiser=self.noiser, sigmas=self.sigmas, stepper=self.stepper,
            denoising_loop_fn=self._loop, components=self.components, dtype=self.dtype, device=self.device,
            initial_audio_latent=self.sink_audio, video_channel_condition=None,
        )
        self.sink_latent = state.latent[:1].detach().contiguous()
        self.channel_first = self.sink_latent[:, :, :1].contiguous()
        self.prev_latent = None
        self.prev_audio = None
        frames = self._decode(self.sink_latent, prefix=None)
        log.info("bootstrap done in %.1fs -> %d frames", time.time() - t0, frames.shape[0])
        return frames

    # ------------------------------------------------------------------ run
    @torch.inference_mode()
    def step(self, pcm16k: np.ndarray) -> np.ndarray:
        """Consume exactly ``chunk_samples`` of 16 kHz mono PCM, return ``8*K`` RGB frames [F,H,W,3] uint8."""
        if pcm16k.shape[0] != self.chunk_samples:
            raise ValueError(f"expected {self.chunk_samples} samples, got {pcm16k.shape[0]}")
        t0 = time.time()
        # audio latent for the new chunk, encoded with the previous chunk as left context
        ctx = np.concatenate([self.prev_pcm, pcm16k.astype(np.float32)])
        new_audio = self._fit_audio(self.encode_pcm(ctx), self.chunk_frames, take_last=True)

        chunks = [self.sink_latent] + ([self.prev_latent] if self.prev_latent is not None else [])
        audios = [self.sink_audio] + ([self.prev_audio] if self.prev_audio is not None else [])
        n_lat = self.K * (len(chunks) + 1)
        shape = self._shape(n_lat)
        window_audio = torch.cat(audios + [new_audio], dim=2)
        assert window_audio.shape[2] == shape.frames, (window_audio.shape, shape.frames)

        conds = self.pipeline._build_latent_conditionings(
            latent_conditionings=[
                LatentConditioningInput(latent=lat, latent_idx=i * self.K, strength=1.0) for i, lat in enumerate(chunks)
            ],
            dtype=self.dtype,
        )
        channel_cond = self.channel_first.repeat(1, 1, n_lat, 1, 1)
        t1 = time.time()
        state = denoise_video_only(
            output_shape=shape, conditionings=conds, noiser=self.noiser, sigmas=self.sigmas, stepper=self.stepper,
            denoising_loop_fn=self._loop, components=self.components, dtype=self.dtype, device=self.device,
            initial_audio_latent=window_audio, video_channel_condition=channel_cond,
        )
        new_latent = state.latent[:1, :, -self.K:].detach().contiguous()
        t2 = time.time()
        prefix_src = self.prev_latent if self.prev_latent is not None else self.sink_latent
        frames = self._decode(new_latent, prefix=prefix_src[:, :, -self.decode_prefix:])
        t3 = time.time()

        self.prev_latent, self.prev_audio, self.prev_pcm = new_latent, new_audio, pcm16k.astype(np.float32)
        self.step_idx += 1
        log.info(
            "step %d: audio %.0fms | denoise %.0fms | decode %.0fms | total %.0fms (%d frames, budget %.0fms)",
            self.step_idx, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3,
            frames.shape[0], self.chunk_frames / FPS * 1e3,
        )
        return frames

    @torch.inference_mode()
    def _decode(self, latent: torch.Tensor, *, prefix: Optional[torch.Tensor]) -> np.ndarray:
        dec_in = latent if prefix is None else torch.cat([prefix, latent], dim=2)
        frames = next(vae_decode_video(dec_in, self.video_decoder, None, self.generator))  # [F,H,W,3] uint8
        if prefix is not None:
            frames = frames[_pixel_frames(prefix.shape[2]):]  # drop prefix's own frames
        torch.cuda.synchronize(self.device)
        return frames.cpu().numpy()

    def reset_history(self) -> None:
        """Drop the previous chunk (e.g. after a long idle) but keep the identity anchor."""
        self.prev_latent, self.prev_audio = None, None
        self.prev_pcm = np.zeros(self.chunk_samples, dtype=np.float32)
