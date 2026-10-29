"""Smart Turn v3（pipecat-ai）音频 EOT。

输入用户本回合最后 ≤8s 的 16k 音频，输出"已说完"的概率。
模型为 ONNX，前端特征使用 Whisper log-mel（chunk_length=8）。
若模型不可用，返回 None，状态机仅依赖文本 EOT + 超时。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


def fit_turn_audio(audio: np.ndarray, max_samples: int) -> np.ndarray:
    """Keep the last max_samples, left-pad shorter clips. Official Smart Turn layout."""
    if len(audio) > max_samples:
        return audio[-max_samples:]
    if len(audio) < max_samples:
        return np.pad(audio, (max_samples - len(audio), 0))
    return audio


class SmartTurn:
    MAX_SECONDS = 8

    def __init__(self, onnx_path: str):
        import onnxruntime as ort  # type: ignore
        from transformers import WhisperFeatureExtractor  # type: ignore

        p = Path(onnx_path)
        if not p.exists():
            raise FileNotFoundError(onnx_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.fe = WhisperFeatureExtractor(chunk_length=self.MAX_SECONDS)
        log.info("Smart Turn loaded: %s", onnx_path)

    def predict(self, audio_int16: np.ndarray) -> float:
        audio = fit_turn_audio(audio_int16.astype(np.float32) / 32768.0, self.MAX_SECONDS * 16000)
        n = self.MAX_SECONDS * 16000
        feats = self.fe(
            audio,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=n,
            truncation=True,
            do_normalize=True,
        ).input_features.astype(np.float32)
        out = self.session.run(None, {self.input_name: feats})[0]
        prob = float(np.asarray(out).reshape(-1)[0])
        # 部分导出版本输出 logit，做一次保护性 sigmoid
        if prob < 0.0 or prob > 1.0:
            prob = 1.0 / (1.0 + np.exp(-prob))
        return prob


def build_smart_turn(impl: str, path: str) -> Optional[SmartTurn]:
    if impl != "onnx":
        return None
    try:
        return SmartTurn(path)
    except Exception as e:  # noqa: BLE001
        log.warning("Smart Turn unavailable (%s); audio EOT disabled", e)
        return None
