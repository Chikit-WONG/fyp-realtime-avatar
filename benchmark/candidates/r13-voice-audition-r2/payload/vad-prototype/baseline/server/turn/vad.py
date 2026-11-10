"""帧级 VAD。输入一帧 16k int16 PCM（80ms=1280 样本），输出语音概率 [0,1]。

- EnergyVAD: 无依赖兜底，按 RMS 自适应噪声底估计。
- SileroVAD: 官方 silero-vad（512 样本/块），内部做重采样对齐到 80ms 帧。
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class FrameVAD(Protocol):
    def __call__(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class EnergyVAD:
    def __init__(self, sample_rate: int = 16000):
        self.noise = 1e-3
        self.alpha = 0.02

    def reset(self):
        self.noise = 1e-3

    def __call__(self, frame: np.ndarray) -> float:
        x = frame.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        # 噪声底只在低能量时慢慢跟踪
        if rms < self.noise * 3:
            self.noise = (1 - self.alpha) * self.noise + self.alpha * rms
        snr = rms / (self.noise + 1e-6)
        # 6 dB 以上开始算语音，20 dB 饱和
        prob = (np.log10(max(snr, 1e-3)) * 20 - 6) / 14
        return float(np.clip(prob, 0.0, 1.0))


class SileroVAD:
    CHUNK = 512  # silero v5 @16k

    def __init__(self, onnx: bool = True):
        from silero_vad import load_silero_vad  # type: ignore

        self.model = load_silero_vad(onnx=onnx)
        self.onnx = onnx
        self._buf = np.zeros(0, dtype=np.float32)
        if not onnx:
            import torch

            torch.set_num_threads(1)
        log.info("Silero VAD loaded (onnx=%s)", onnx)

    def reset(self):
        self._buf = np.zeros(0, dtype=np.float32)
        try:
            self.model.reset_states()
        except Exception:
            pass

    def __call__(self, frame: np.ndarray) -> float:
        x = frame.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, x])
        probs = []
        while len(self._buf) >= self.CHUNK:
            chunk, self._buf = self._buf[: self.CHUNK], self._buf[self.CHUNK :]
            probs.append(self._infer(chunk))
        return max(probs) if probs else 0.0

    def _infer(self, chunk: np.ndarray) -> float:
        import torch

        t = torch.from_numpy(chunk)
        with torch.no_grad():
            return float(self.model(t, 16000).item())


def build_vad(impl: str, onnx: bool = True) -> FrameVAD:
    if impl == "silero":
        try:
            return SileroVAD(onnx=onnx)
        except Exception as e:  # noqa: BLE001
            log.warning("Silero VAD unavailable (%s), falling back to EnergyVAD", e)
    return EnergyVAD()
