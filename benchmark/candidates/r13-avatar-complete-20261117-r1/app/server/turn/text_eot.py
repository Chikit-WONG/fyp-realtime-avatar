"""文本 EOT：根据流式 ASR partial 判断语义是否完整。

- HeuristicTextEOT: 规则兜底（标点、悬挂连词/填充词、长度）。
- FireRedTextEOT: 中文 BERT ONNX。
- NamoTextEOT: 印地语 DistilBERT ONNX（videosdk-live/Namo-Turn-Detector-v1-Hindi）。
- LLMTextEOT: 复用 vLLM 上的 Qwen3 做一次极短分类（no-think, 1~2 token）。
"""
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Optional, Protocol

log = logging.getLogger(__name__)


class TextEOT(Protocol):
    async def predict(self, text: str) -> Optional[float]: ...


# 只有这些真像半句。短接话（没有啊、好吧、今天呢）不当成没说完。
_ZH_HANG = frozenset((
    "然后", "但是", "但", "就是", "所以", "因为", "如果", "还有", "或者", "以及",
    "那么", "比如", "把", "帮我", "我想", "请", "我觉得", "我要", "你要",
))
_EN_HANG = frozenset((
    "and", "but", "so", "because", "or", "the", "a", "to", "with", "if", "um", "uh",
    "have", "has", "had", "i", "we", "my",
))
_HI_HANG = frozenset((
    "तो", "और", "कि", "क्योंकि", "अगर", "लेकिन", "या", "मैं",
))
# । 是天城文句号。Whisper 有时改写成英文句点。
# 省略号不在这里：Whisper 常给没说完的句子加 ...，不能当成说完。
_TERMINAL = re.compile(r"[。！？!?।.]$")
_ELLIPSIS = re.compile(r"(\.\.\.|…|\.\.)$")


def _trailing_ellipsis(text: str) -> bool:
    return bool(_ELLIPSIS.search((text or "").strip()))


# 第二人称祈使写成独立元音 ओ（बनाओ、हिलाओ），不是元音符号 ो。
# को、दो 用的是符号 ो，不会命中。बजाओव 这种多认一个辅音的，看去掉末字后是否仍是 ओ。
_HI_IMPERATIVE = re.compile("ओ$")


def looks_incomplete(text: str) -> bool:
    """只拦明显没说完的稿。日常短接话按时开口，不靠词表猜用户还要不要说。"""
    t = (text or "").strip()
    if not t:
        return False
    if _trailing_ellipsis(t):
        return True
    if _TERMINAL.search(t) or _hindi_imperative(t):
        return False
    if t.endswith(("，", ",", "،")):
        return True
    return _hanging_clause(t)


def _hanging_clause(text: str) -> bool:
    t = (text or "").strip().rstrip("，,、。！？!?।. ")
    if not t:
        return False
    words = [w.strip(".,!?।;:\"'“”") for w in t.split() if w.strip(".,!?।;:\"'“”")]
    last = (words[-1] if words else t)
    last_l = last.lower()
    if last_l in _EN_HANG or last in _HI_HANG or last_l in _HI_HANG:
        return True
    return t in _ZH_HANG


def _ends_incomplete(text: str, words: list[str]) -> bool:
    del words
    return _hanging_clause(text)


def _hindi_imperative(text: str) -> bool:
    spoken = text.strip().rstrip("।.!?… ")
    if not spoken:
        return False
    last = spoken.split()[-1].strip(".,!?।;:\"'“”")
    if len(last) >= 4 and _HI_IMPERATIVE.search(last):
        return True
    # बजाओव：句末祈使后面多认了一个辅音。
    return len(last) >= 5 and bool(_HI_IMPERATIVE.search(last[:-1]))


def _heuristic_score(text: str) -> float:
    t = text.strip()
    if not t:
        return 0.1
    if _trailing_ellipsis(t):
        return 0.15
    if _TERMINAL.search(t) or _hindi_imperative(t):
        return 0.9
    words = t.split()
    if _ends_incomplete(t, words):
        return 0.15
    if words:
        last = words[-1].strip(".,!?।;:\"'“”")
        if last in _HI_HANG or last.lower() in _HI_HANG:
            return 0.15
    if t.endswith(("，", ",")):
        return 0.3
    return 0.6 if len(t) >= 2 else 0.4


class HeuristicTextEOT:
    async def predict(self, text: str) -> Optional[float]:
        if not (text or "").strip():
            return None
        return _heuristic_score(text)


class FireRedTextEOT:
    """FireRedChat-turn-detector：多语言 BERT 判停，ONNX int8，CPU 单次约几 ms。"""

    def __init__(self, model_dir: str, model_file: str = "chinese_best_model_q8.onnx"):
        import onnxruntime as ort  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        d = Path(model_dir)
        onnx_path = d / model_file
        if not onnx_path.exists():
            raise FileNotFoundError(str(onnx_path))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.tokenizer = AutoTokenizer.from_pretrained(str(d / "tokenizer"), local_files_only=True, truncation_side="left")
        log.info("FireRed turn-detector loaded: %s", onnx_path)

    def _predict_sync(self, text: str) -> float:
        import numpy as np

        enc = self.tokenizer(
            text, truncation=True, padding="max_length", add_special_tokens=False,
            return_tensors="np", max_length=128,
        )
        out = self.session.run(
            None,
            {
                self.input_names[0]: enc["input_ids"].astype("int64"),
                self.input_names[1]: enc["attention_mask"].astype("int64"),
            },
        )[0]
        logits = out - out.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return float(probs.flatten()[-1])

    async def predict(self, text: str) -> Optional[float]:
        t = text.strip()
        if not t:
            return 0.1
        return await asyncio.to_thread(self._predict_sync, t)


_HI_ACK = re.compile(
    r"^(हाँ|हां|जी हाँ|जी हां|जी|ठीक है|अच्छा|धन्यवाद|शुक्रिया|नमस्ते|नमस्कार)"
    r"[।.!?… ]*$"
)


class NamoTextEOT:
    """Namo-Turn-Detector-v1-Hindi：DistilBERT ONNX，输出 P(说完)。"""

    _ONNX_CANDIDATES = ("model_quant.onnx", "model.onnx")

    def __init__(self, model_dir: str, model_file: str = ""):
        import onnxruntime as ort  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        d = Path(model_dir)
        onnx_path = self._resolve_onnx(d, model_file)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.tokenizer = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
        log.info("Namo Hindi turn-detector loaded: %s", onnx_path)

    @classmethod
    def _resolve_onnx(cls, model_dir: Path, model_file: str) -> Path:
        if model_file:
            onnx_path = model_dir / model_file
            if not onnx_path.exists():
                raise FileNotFoundError(str(onnx_path))
            return onnx_path
        for name in cls._ONNX_CANDIDATES:
            candidate = model_dir / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"no Namo ONNX under {model_dir}")

    def _predict_sync(self, text: str) -> float:
        import numpy as np

        enc = self.tokenizer(
            text, return_tensors="np", padding=True, truncation=True, max_length=128,
        )
        feeds = {}
        for name in self.input_names:
            if name in enc:
                feeds[name] = enc[name].astype("int64")
            elif name == "token_type_ids":
                feeds[name] = np.zeros_like(enc["input_ids"], dtype=np.int64)
            else:
                raise KeyError(f"Namo ONNX input {name} not produced by tokenizer")
        out = np.asarray(self.session.run(None, feeds)[0], dtype=np.float32)
        flat = out.reshape(-1)
        if flat.size == 1:
            p = float(flat[0])
            if p < 0.0 or p > 1.0:
                p = 1.0 / (1.0 + np.exp(-p))
            return p
        logits = out.reshape(1, -1)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        # 两类时最后一类是「说完」。单值输出走上面的 sigmoid。
        return float(probs.reshape(-1)[-1])

    async def predict(self, text: str) -> Optional[float]:
        t = text.strip()
        if not t:
            return None
        p = await asyncio.to_thread(self._predict_sync, t)
        # Whisper 给半句话加的 ... 表示没说完。规则和 Namo 都不能把它抬成说完。
        if _trailing_ellipsis(t):
            return 0.15
        # Namo 能把没有句号的长陈述抬过 0.68。祈使句即使写了 । 也经常只有 0.1，
        # 取规则分的上限，避免「दिखाओ。」这类句子重新掉进硬超时。
        p = max(p, _heuristic_score(t))
        if _HI_ACK.match(t) and p < 0.88:
            return 0.88
        return p


class LLMTextEOT:
    PROMPT = (
        "判断下面这段用户语音转写是否已经说完（语义完整，可以回答）。"
        "只回答一个字：完 或 未。\n转写：{text}"
    )

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", fallback: Optional[TextEOT] = None):
        from openai import AsyncOpenAI  # type: ignore

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=2.0)
        self.model = model
        self.fallback = fallback or HeuristicTextEOT()

    async def predict(self, text: str) -> Optional[float]:
        t = text.strip()
        if not t:
            return 0.1
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": self.PROMPT.format(text=t)}],
                max_tokens=2,
                temperature=0.0,
                logprobs=True,
                top_logprobs=5,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            choice = resp.choices[0]
            # 优先用 logprobs 得到软概率
            try:
                top = choice.logprobs.content[0].top_logprobs
                import math

                p_done = sum(math.exp(x.logprob) for x in top if x.token.strip().startswith("完"))
                p_not = sum(math.exp(x.logprob) for x in top if x.token.strip().startswith("未"))
                if p_done + p_not > 0:
                    return p_done / (p_done + p_not)
            except Exception:  # noqa: BLE001
                pass
            content = (choice.message.content or "").strip()
            return 0.9 if content.startswith("完") else 0.15
        except Exception as e:  # noqa: BLE001
            log.debug("LLM text EOT failed: %s", e)
            return await self.fallback.predict(text)


def build_text_eot(
    impl: str, base_url: str, model: str, api_key: str,
    firered_dir: str = "", firered_model: str = "",
    namo_dir: str = "", namo_model: str = "",
) -> TextEOT:
    if impl == "namo":
        try:
            return NamoTextEOT(namo_dir, namo_model)
        except Exception as e:  # noqa: BLE001
            log.warning("Namo text EOT unavailable (%s); using heuristic", e)
    if impl == "firered":
        try:
            return FireRedTextEOT(firered_dir, firered_model)
        except Exception as e:  # noqa: BLE001
            log.warning("FireRed text EOT unavailable (%s); using heuristic", e)
    if impl == "llm":
        try:
            return LLMTextEOT(base_url, model, api_key)
        except Exception as e:  # noqa: BLE001
            log.warning("LLM text EOT unavailable (%s); using heuristic", e)
    return HeuristicTextEOT()
