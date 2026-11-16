"""Use local IndicConformer RNNT for Hindi while retaining the Roadmap ASR stream."""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from functools import lru_cache

import numpy as np

from .indicconformer_snapshot import MODEL_PATH, verify


BACKEND = "indicconformer_rnnt"
_decode_lock = threading.Lock()
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_rnnt(device: str):
    import onnxruntime as ort
    import torch

    if device != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("IndicConformer RNNT requires cuda:0")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("IndicConformer RNNT requires ONNX Runtime CUDAExecutionProvider")
    verify(MODEL_PATH)

    spec = importlib.util.spec_from_file_location("indicconformer_onnx", MODEL_PATH / "model_onnx.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load IndicConformer code from {MODEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.IndicASRConfig(ts_folder=str(MODEL_PATH), BLANK_ID=256, SOS=256)
    model = module.IndicASRModel(config).eval()
    for name in ("encoder", "rnnt_decoder", "joint_enc", "joint_pred", "joint_pre_net",
                 "joint_post_net_hi"):
        if model.models[name].get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"IndicConformer {name} is not using CUDAExecutionProvider")

    warm = np.random.default_rng(0).normal(0, 0.02, 32000).astype(np.float32)
    with _decode_lock, torch.inference_mode():
        model(torch.from_numpy(warm).unsqueeze(0).to(device), "hi", "rnnt")
        torch.cuda.synchronize()
    log.info("Hindi IndicConformer RNNT ready: %s", MODEL_PATH)
    return model


def _transcribe_rnnt(wav: np.ndarray, device: str) -> str:
    import torch

    audio = np.asarray(wav, dtype=np.float32).reshape(-1)
    if audio.size < 6400:
        return ""
    if float(np.max(np.abs(audio))) > 1.5:
        audio = audio / 32768.0
    if audio.size > 448000:
        audio = audio[-448000:]
    if float(np.max(np.abs(audio))) < 1e-3:
        return ""
    model = _load_rnnt(device)
    pcm = np.clip(audio * 32768, -32768, 32767).astype("<i2")
    tensor = torch.from_numpy(pcm.astype(np.float32) / 32768).unsqueeze(0).to(device)
    with _decode_lock, torch.inference_mode():
        return str(model(tensor, "hi", "rnnt")).strip()


def install(whisper_module) -> bool:
    selected = os.getenv("DH_HI_ASR_BACKEND", "whisper").strip().lower()
    if selected == "whisper":
        return False
    if selected != BACKEND:
        raise ValueError(f"Unknown Hindi ASR backend: {selected}")
    if os.getenv("ASR_IMPL") == "whisper":
        raise ValueError("IndicConformer Hindi backend requires a separate primary ASR")
    whisper_model = os.getenv("ASR_WHISPER_MODEL")
    if not whisper_model:
        raise ValueError("ASR_WHISPER_MODEL is required to identify the Hindi ASR")

    original_load = whisper_module.load_model
    original_transcribe = whisper_module._transcribe_sync

    def load_model(model: str, device: str, dtype: str = "float16"):
        if model != whisper_model:
            return original_load(model, device, dtype)
        return _load_rnnt(device)

    def transcribe(wav: np.ndarray, language: str, *, keep_short: bool = False,
                   prompt: str = "") -> str:
        if language != "hi":
            return original_transcribe(wav, language, keep_short=keep_short, prompt=prompt)
        return _transcribe_rnnt(wav, os.getenv("ASR_DEVICE", "cuda:0"))

    whisper_module.load_model = load_model
    whisper_module._transcribe_sync = transcribe
    log.info("Hindi ASR backend selected: %s", BACKEND)
    return True
