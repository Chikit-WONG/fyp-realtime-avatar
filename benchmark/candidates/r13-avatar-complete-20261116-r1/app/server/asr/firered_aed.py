"""FireRedASR-AED-L 整句中文识别，适配会话的 ASR 接口。"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .clip import trim_leading_silence

log = logging.getLogger(__name__)

_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_MODEL = None
_FEATURES = None
_TOKENIZER = None
_FAST_DECODER = None
_DEVICE = ""
_MODEL_DIR = ""
_MIN_SAMPLES = 1600  # 官方输入下限为 0.1 秒。
_MAX_SAMPLES = 55 * 16000  # 官方上限 60 秒，留出边界余量。


def load_model(model_dir: str, source_root: str, device: str, fast_decode: bool = True):
    """进程内只加载一次；权重和源码均来自显式配置的本地目录。"""
    global _MODEL, _FEATURES, _TOKENIZER, _FAST_DECODER, _DEVICE, _MODEL_DIR
    model_path = Path(model_dir).expanduser().resolve()
    source_path = Path(source_root).expanduser().resolve()
    with _LOAD_LOCK:
        if _MODEL is not None:
            if str(model_path) != _MODEL_DIR or device != _DEVICE:
                raise RuntimeError("FireRedASR already loaded with another model or device")
            if fast_decode and _FAST_DECODER is None:
                from .firered_decode import FastBeamDecoder

                _FAST_DECODER = FastBeamDecoder(_MODEL.decoder)
            return _MODEL
        required = ("model.pth.tar", "cmvn.ark", "dict.txt", "train_bpe1000.model")
        missing = [name for name in required if not (model_path / name).is_file()]
        if missing:
            raise FileNotFoundError(f"FireRedASR model files missing in {model_path}: {', '.join(missing)}")
        if not (source_path / "fireredasr" / "models" / "fireredasr_aed.py").is_file():
            raise FileNotFoundError(f"FireRedASR source missing: {source_path}")
        if str(source_path) not in sys.path:
            sys.path.insert(0, str(source_path))

        import torch
        from fireredasr.data.asr_feat import ASRFeatExtractor
        from fireredasr.models.fireredasr_aed import FireRedAsrAed
        from fireredasr.tokenizer.aed_tokenizer import ChineseCharEnglishSpmTokenizer

        log.info("loading FireRedASR-AED-L %s on %s", model_path, device)
        # 官方 checkpoint 含 argparse.Namespace；只对显式配置的本地可信权重反序列化。
        package = torch.load(model_path / "model.pth.tar", map_location="cpu", weights_only=False)
        model = FireRedAsrAed.from_args(package["args"])
        model.load_state_dict(package["model_state_dict"], strict=True)
        del package
        model = model.to(device).eval()
        features = ASRFeatExtractor(str(model_path / "cmvn.ark"))
        tokenizer = ChineseCharEnglishSpmTokenizer(
            str(model_path / "dict.txt"), str(model_path / "train_bpe1000.model"),
        )
        fast_decoder = None
        if fast_decode:
            from .firered_decode import FastBeamDecoder

            fast_decoder = FastBeamDecoder(model.decoder)
        _MODEL, _FEATURES, _TOKENIZER, _FAST_DECODER = model, features, tokenizer, fast_decoder
        _DEVICE, _MODEL_DIR = device, str(model_path)
        log.info("FireRedASR-AED-L ready (decode=%s)", "kv-cache" if fast_decoder else "reference")
        return model


def _pcm16(speech: np.ndarray) -> np.ndarray:
    wav = np.asarray(speech).reshape(-1)
    if wav.dtype == np.int16:
        return wav
    wav = wav.astype(np.float32)
    if wav.size and float(np.max(np.abs(wav))) <= 1.5:
        wav = wav * 32768.0
    return np.clip(wav, -32768, 32767).astype(np.int16)


def transcribe_offline(speech: np.ndarray) -> str:
    """将 16 kHz 单声道 PCM 转写为文本；长音频按安全窗口顺序处理。"""
    if _MODEL is None:
        return ""
    pcm = _pcm16(trim_leading_silence(speech))
    if pcm.size < _MIN_SAMPLES or int(np.max(np.abs(pcm.astype(np.int32)))) < 40:
        return ""
    import torch

    texts = []
    with _INFER_LOCK, torch.inference_mode():
        for start in range(0, pcm.size, _MAX_SAMPLES):
            segment = pcm[start:start + _MAX_SAMPLES]
            if segment.size < _MIN_SAMPLES:
                break
            feat = _FEATURES.fbank((16000, segment))
            if _FEATURES.cmvn is not None:
                feat = _FEATURES.cmvn(feat)
            features = torch.from_numpy(feat).float().unsqueeze(0).to(_DEVICE)
            lengths = torch.tensor([feat.shape[0]], dtype=torch.long, device=_DEVICE)
            ids = _decode_ids(features, lengths)
            texts.append(_TOKENIZER.detokenize(ids).strip())
    return " ".join(text for text in texts if text)


def _decode_ids(features, lengths) -> list[int]:
    """整段音频解码成 token id。KV cache 路径与官方 beam search 输出一致。"""
    if _FAST_DECODER is not None:
        enc_out, _, enc_mask = _MODEL.encoder(features, lengths)
        hyps = _FAST_DECODER.search(
            enc_out, enc_mask, beam_size=3, nbest=1, decode_max_len=0,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
        )
    else:
        hyps = _MODEL.transcribe(
            features, lengths, beam_size=3, nbest=1, decode_max_len=0,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
        )
    return [int(token) for token in hyps[0][0]["yseq"].cpu()]


class FireRedASR:
    """每会话缓冲音频；停顿预览和提交共用同一个离线模型。"""

    PREVIEW_MIN_GAP_SEC = 0.45

    def __init__(self, model_dir: str, source_root: str, device: str, fast_decode: bool = True):
        load_model(model_dir, source_root, device, fast_decode)
        self._frames: list[np.ndarray] = []
        self._samples = 0
        self._text = ""
        self._cache_samples = -1
        self._cache_text = ""
        self._last_decode_at = 0.0
        self._lock = asyncio.Lock()
        self._epoch = object()

    @property
    def text(self) -> str:
        return self._text

    def set_bias(self, *, hotword: str = "", prompt: str = "") -> None:
        # AED-L 的官方解码接口没有热词或 prompt 参数。
        del hotword, prompt

    async def start(self) -> None:
        self._epoch = object()
        self._frames = []
        self._samples = 0
        self._text = ""
        self._cache_samples = -1
        self._cache_text = ""
        self._last_decode_at = 0.0

    async def feed(self, frame: np.ndarray) -> str:
        pcm = _pcm16(frame).copy()
        self._frames.append(pcm)
        self._samples += pcm.size
        return ""  # AED-L 不提供流式增量解码。

    async def _decode(self, *, force: bool) -> str:
        epoch = self._epoch
        async with self._lock:
            if epoch is not self._epoch:
                return ""
            if self._samples == self._cache_samples:
                return self._cache_text
            if not force and time.monotonic() - self._last_decode_at < self.PREVIEW_MIN_GAP_SEC:
                return self._cache_text
            audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.int16)
            text = await asyncio.to_thread(transcribe_offline, audio)
            if epoch is not self._epoch:
                return ""
            self._cache_samples = self._samples
            self._cache_text = text
            self._last_decode_at = time.monotonic()
            return text

    async def peek_final(self) -> str:
        return await self._decode(force=False)

    async def finish(self) -> str:
        self._text = await self._decode(force=True)
        return self._text

    async def transcribe_pcm(self, pcm: np.ndarray) -> str:
        """使用提交时截取的独立音频，避免新回合重置内部缓冲。"""
        return await asyncio.to_thread(transcribe_offline, np.array(pcm, copy=True))
