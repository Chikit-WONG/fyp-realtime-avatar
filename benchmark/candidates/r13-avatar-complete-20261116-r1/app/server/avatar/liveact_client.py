"""Small async client for the local SoulX-LiveAct experiment service."""
from __future__ import annotations

import asyncio
import io
import json
import struct
import wave
from typing import AsyncIterator, Optional

import httpx

# Mirrors liveact_experiments.events: magic, index, pts_ms, width, height, jpeg_len.
FRAME_MAGIC = b"AVF1"
FRAME_HEADER = struct.Struct("!4sIIHHI")
FRAME_HEADER_SIZE = FRAME_HEADER.size
FRAME_END_INDEX = 0xFFFFFFFF


class LiveActClient:
    def __init__(
        self,
        base_url: str,
        avatar_id: str,
        mask_revision: int = 0,
        variant: str = "F",
        resolution: str = "256x416",
        stage1_audio_frames: int = 29,
        prompt: str = (
            "A person looking at the camera, almost completely still, "
            "face relaxed, rare small blink only, no talking, "
            "no nodding, no head sway, no gesturing."
        ),
        chunk_schedule: str = "1,2,4",
    ):
        self.base_url = base_url.rstrip("/")
        self.chunk_schedule = str(chunk_schedule or "1,2,4")
        self.avatar_id = avatar_id
        self.mask_revision = int(mask_revision)
        self.variant = variant
        self.resolution = resolution
        self.stage1_audio_frames = int(stage1_audio_frames)
        self.prompt = prompt
        from pathlib import Path
        from ..identity_settings import validate_identity
        self.identity_path = Path(__file__).resolve().parents[2] / "identity_settings.json"
        self.identity_settings = validate_identity(json.loads(self.identity_path.read_text()) if self.identity_path.exists() else {})
        if not 23 <= self.stage1_audio_frames <= 53:
            raise ValueError("stage1_audio_frames must be between 23 and 53")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0))
        self._audio_request_lock = asyncio.Lock()
        self._prepared = False
        self._prepare_lock = asyncio.Lock()

    async def prepare(
        self,
        *,
        prompt: str | None = None,
        seed: int = 42,
    ) -> dict:
        """Keep avatar conditions and Variant-F's audio-independent step on GPU."""
        prompt = prompt or self.prompt
        async with self._prepare_lock:
            if self._prepared:
                return {"status": "ready", "cached": True}
            payload = {
                "avatar_id": self.avatar_id,
                "mask_revision": self.mask_revision,
                "variant": self.variant,
                "chunk_schedule": self.chunk_schedule,
                "resolution": self.resolution,
                "prompt": prompt,
                "seed": seed,
            }
            response = await self.client.post(
                f"{self.base_url}/api/preparations", json=payload
            )
            response.raise_for_status()
            preparation_id = response.json()["preparation_id"]
            for _ in range(6000):
                status_response = await self.client.get(
                    f"{self.base_url}/api/preparations/{preparation_id}"
                )
                status_response.raise_for_status()
                status = status_response.json()
                if status.get("status") == "ready":
                    self._prepared = True
                    return status
                if status.get("status") == "failed":
                    raise RuntimeError(status.get("error") or "LiveAct preparation failed")
                await asyncio.sleep(0.1)
            raise TimeoutError("LiveAct preparation timed out")

    @staticmethod
    def pcm_wav(chunks: list[bytes], sample_rate: int) -> bytes:
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(int(sample_rate))
            handle.writeframes(b"".join(chunks))
        return output.getvalue()

    async def create_run(
        self,
        chunks: list[bytes],
        sample_rate: int,
        *,
        prompt: str | None = None,
        seed: int = 42,
    ) -> dict:
        prompt = prompt or self.prompt
        await self.prepare(prompt=prompt, seed=seed)
        wav = self.pcm_wav(chunks, sample_rate)
        form = {
            "avatar_id": self.avatar_id,
            "mask_revision": str(self.mask_revision),
            "variant": self.variant,
                "chunk_schedule": self.chunk_schedule,
            "resolution": self.resolution,
            "seed": str(seed),
            "prompt": prompt,
            # Roadmap plays the LiveAct HLS directly.  Keep audio in that same
            # media stream so the browser has one clock for lips and speech.
            "browser_audio_mode": "uploaded_audio_master",
            "first_frame_audio_mode": "legacy-muted",
        }
        files = {"audio": ("roadmap-reply.wav", wav, "audio/wav")}
        form.update({"identity_method": self.identity_settings["method"],
            "identity_gain": str(self.identity_settings["gain"]), "identity_mix": str(self.identity_settings["mix"])})
        last_error = ""
        for attempt in range(12):
            response = await self.client.post(f"{self.base_url}/api/runs", data=form, files=files)
            if response.status_code == 202:
                return response.json()
            last_error = response.text
            if response.status_code not in {429, 503}:
                response.raise_for_status()
            await asyncio.sleep(min(0.15 + attempt * 0.1, 0.75))
        raise RuntimeError(f"LiveAct worker remained busy: {last_error[:300]}")

    async def create_stream_run(
        self,
        *,
        prompt: str | None = None,
        seed: int = 42,
        attempts: int = 8,
    ) -> dict:
        """Start stage 0 immediately; stage 1+ consume PCM as it arrives."""
        prompt = prompt or self.prompt
        await self.prepare(prompt=prompt, seed=seed)
        form = {
            "avatar_id": self.avatar_id,
            "mask_revision": str(self.mask_revision),
            "variant": self.variant,
                "chunk_schedule": self.chunk_schedule,
            "resolution": self.resolution,
            "seed": str(seed),
            "prompt": prompt,
            "browser_audio_mode": "visual_only",
            "first_frame_audio_mode": "legacy-muted",
            "streaming_audio": "true",
            "stream_stage1_audio_frames": str(self.stage1_audio_frames),
        }
        form.update({"identity_method": self.identity_settings["method"],
            "identity_gain": str(self.identity_settings["gain"]), "identity_mix": str(self.identity_settings["mix"])})
        last_error = ""
        for attempt in range(max(1, int(attempts))):
            response = await self.client.post(f"{self.base_url}/api/runs", data=form)
            if response.status_code == 202:
                return response.json()
            last_error = response.text
            if response.status_code not in {429, 503, 507}:
                response.raise_for_status()
            await asyncio.sleep(min(0.15 + attempt * 0.1, 0.75))
        raise RuntimeError(f"LiveAct worker remained busy: {last_error[:300]}")

    async def set_prompt(
        self, run_id: str, prompt: str, *, stages: Optional[int] = None,
        after: Optional[str] = None, skip: int = 0,
    ) -> dict:
        """Ask the streaming run to use a new T5 prompt on upcoming stages.

        stages/after: 只给接下来 `stages` 个块用 prompt，生成端随后自动切回 `after`。
        skip: 先空过这么多即将开始的块（开口 2 latent），再开始计 stages。
        """
        body: dict = {"prompt": prompt}
        if stages is not None and after:
            body["stages"] = int(stages)
            body["after"] = after
            if int(skip or 0) > 0:
                body["skip"] = int(skip)
        response = await self.client.post(
            f"{self.base_url}/api/runs/{run_id}/prompt",
            json=body,
        )
        response.raise_for_status()
        return response.json()

    async def request_chunk_burst(self, run_id: str, turn_seq: int,
                                  chunks: tuple[int, int] = (2, 2)) -> dict:
        response = await self.client.post(
            f"{self.base_url}/api/runs/{run_id}/chunk-burst",
            json={"chunks": list(chunks), "turn_seq": int(turn_seq)},
        )
        response.raise_for_status()
        return response.json()

    async def append_audio(self, run_id: str, pcm: bytes, sample_rate: int) -> dict:
        return await self._audio_post(
            f"{self.base_url}/api/runs/{run_id}/audio",
            content=pcm,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Audio-Sample-Rate": str(int(sample_rate)),
            },
        )

    async def _audio_post(self, url: str, **kwargs) -> dict:
        async with self._audio_request_lock:
            request = asyncio.create_task(asyncio.to_thread(
                httpx.post, url, timeout=httpx.Timeout(None, connect=5.0), **kwargs,
            ))
            try:
                response = await asyncio.shield(request)
            except asyncio.CancelledError:
                try:
                    await request
                finally:
                    raise
            response.raise_for_status()
            return response.json()

    async def truncate_audio(self, run_id: str, keep_seconds: float, *, use_consumed_boundary=False, fallback_keep_seconds=None) -> dict:
        return await self._audio_post(
            f"{self.base_url}/api/runs/{run_id}/audio/truncate",
            json={"keep_seconds": float(keep_seconds), "use_consumed_boundary": use_consumed_boundary, "fallback_keep_seconds": fallback_keep_seconds if fallback_keep_seconds is not None else keep_seconds},
        )

    async def finish_audio(self, run_id: str) -> dict:
        return await self._audio_post(
            f"{self.base_url}/api/runs/{run_id}/audio/finish"
        )

    async def events(self, run_id: str) -> AsyncIterator[tuple[str, dict]]:
        url = f"{self.base_url}/api/runs/{run_id}/events"
        event_name = "message"
        data_lines: list[str] = []
        async with self.client.stream("GET", url) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif not line and data_lines:
                    payload = json.loads("\n".join(data_lines))
                    yield event_name, payload
                    event_name, data_lines = "message", []

    async def frames(self, run_id: str, *, after: int = 0) -> AsyncIterator[bytes]:
        """Yield complete ``AVF1`` frame records (header + JPEG) as LiveAct emits them.

        The final record has index ``FRAME_END_INDEX`` and an empty payload;
        the iterator stops after yielding it.
        """
        url = f"{self.base_url}/api/runs/{run_id}/frames"
        buffer = bytearray()
        async with self.client.stream("GET", url, params={"after": after}) as response:
            response.raise_for_status()
            async for data in response.aiter_bytes():
                buffer.extend(data)
                while len(buffer) >= FRAME_HEADER_SIZE:
                    magic, index, _pts, _w, _h, jpeg_len = FRAME_HEADER.unpack_from(buffer, 0)
                    if magic != FRAME_MAGIC:
                        raise RuntimeError("LiveAct frame stream desynchronised")
                    total = FRAME_HEADER_SIZE + jpeg_len
                    if len(buffer) < total:
                        break
                    record = bytes(buffer[:total])
                    del buffer[:total]
                    yield record
                    if index == FRAME_END_INDEX:
                        return

    async def cancel(self, run_id: str) -> None:
        try:
            await self.client.post(f"{self.base_url}/api/runs/{run_id}/cancel")
        except Exception:
            pass

    async def aclose(self) -> None:
        await self.client.aclose()
