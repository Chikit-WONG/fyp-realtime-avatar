"""第一说话人锁定：CAM++ ONNX（约 27MB，CPU）。

会话里最先开口的人被登记；之后音色对不上的语音当静音丢掉，
多人叠声时只跟第一个声音。默认用 3D-Speaker 中英 20 万说话人权重。
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class CampplusEmbedder:
    def __init__(self, onnx_path: str, threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            onnx_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._in = self.session.get_inputs()[0].name
        self._lock = threading.Lock()

    def embed(self, pcm_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        wav = np.ascontiguousarray(pcm_f32, dtype=np.float32).reshape(-1)
        if wav.size < sample_rate // 10:
            wav = np.pad(wav, (0, sample_rate // 10 - wav.size))
        speech = torch.from_numpy(wav).unsqueeze(0)
        feat = kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=sample_rate)
        feat = feat - feat.mean(dim=0, keepdim=True)
        with self._lock:
            out = self.session.run(None, {self._in: feat.unsqueeze(0).cpu().numpy()})[0]
        emb = np.asarray(out, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(emb)) + 1e-8
        return emb / n


def load_speaker_embedder(model_path: str) -> Optional[CampplusEmbedder]:
    root = Path(__file__).resolve().parents[2]
    p = Path(model_path)
    if not p.is_absolute():
        p = root / p
    if not p.is_file():
        alt = root / "models" / "campplus-3dspeaker-200k" / "campplus_cn_en_common_200k.onnx"
        if alt.is_file():
            p = alt
    if not p.is_file():
        log.warning("speaker lock disabled: CAM++ not found at %s", model_path)
        return None
    try:
        embedder = CampplusEmbedder(str(p))
    except Exception as exc:  # noqa: BLE001
        log.warning("speaker lock disabled: failed to load %s (%s)", p, exc)
        return None
    log.info("speaker lock CAM++ ready: %s (%.1f MB)", p, p.stat().st_size / (1024 * 1024))
    return embedder


class FirstSpeakerLock:
    def __init__(
        self,
        embedder: Optional[CampplusEmbedder],
        threshold: float = 0.38,
        min_lock_sec: float = 0.72,
        sample_rate: int = 16000,
        frame_ms: int = 80,
        check_every: int = 4,
        miss_limit: int = 2,
    ):
        self.embedder = embedder
        self.threshold = float(threshold)
        self.sample_rate = sample_rate
        self.frame_samples = sample_rate * frame_ms // 1000
        self.min_lock_samples = max(int(min_lock_sec * sample_rate), self.frame_samples * 4)
        self.window_frames = max(4, self.min_lock_samples // max(1, self.frame_samples))
        # 已锁定后 0.4s 短窗就够拒识他人；再短会误伤本人。
        self.min_check_frames = max(3, int(0.40 * sample_rate) // max(1, self.frame_samples))
        self.check_every = max(1, check_every)
        self.miss_limit = max(1, miss_limit)
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.embedder is not None

    def reset(self) -> None:
        self.ref: Optional[np.ndarray] = None
        self.locked = False
        self._buf: list[np.ndarray] = []
        self._miss = 0
        self._check_i = 0
        self._last_keep = True
        self._from_silence = True
        self._strict_once = False
        self.last_sim = 0.0

    def decide(self, frame: np.ndarray, vad_prob: float, speech_th: float) -> tuple[bool, Optional[str]]:
        """同步快路径。返回 (keep, action)；action 为 enroll/check 时需在线程里跑 embed。"""
        if not self.enabled:
            return True, None
        if vad_prob < speech_th:
            self._on_silence()
            return True, None
        pcm = np.ascontiguousarray(frame, dtype=np.int16)
        self._buf.append(pcm)
        if self.ref is None:
            if self._samples() < self.min_lock_samples:
                return True, None
            return True, "enroll"
        self._trim()
        self._check_i += 1
        ready = len(self._buf) >= self.min_check_frames
        due = self._from_silence or (self._check_i % self.check_every == 0)
        if ready and due:
            if self._from_silence:
                self._strict_once = True
            self._from_silence = False
            return self._last_keep, "check"
        return self._last_keep, None

    def enroll(self) -> tuple[bool, Optional[str]]:
        if not self.enabled or self._samples() < self.min_lock_samples:
            return True, None
        self.ref = self.embedder.embed(self._f32())
        self.locked = True
        self._last_keep = True
        self._miss = 0
        self._from_silence = False
        self.last_sim = 1.0
        log.info("speaker lock enrolled dim=%d window=%.2fs", self.ref.size, self._samples() / self.sample_rate)
        return True, "locked"

    def check(self) -> tuple[bool, Optional[str]]:
        if not self.enabled or self.ref is None or not self._buf:
            return True, None
        emb = self.embedder.embed(self._f32())
        sim = float(np.dot(self.ref, emb))
        self.last_sim = sim
        limit = 1 if self._strict_once else self.miss_limit
        self._strict_once = False
        if sim >= self.threshold:
            self._miss = 0
            self._last_keep = True
            return True, None
        self._miss += 1
        if self._miss >= limit:
            self._last_keep = False
            return False, "ignore"
        return True, None

    def _on_silence(self) -> None:
        self._from_silence = True
        self._miss = 0
        self._buf.clear()
        if self.ref is not None:
            self._last_keep = True

    def _trim(self) -> None:
        extra = len(self._buf) - self.window_frames
        if extra > 0:
            del self._buf[:extra]

    def _samples(self) -> int:
        return int(sum(x.size for x in self._buf))

    def _f32(self) -> np.ndarray:
        return np.concatenate(self._buf).astype(np.float32) / 32768.0
