"""CPU-only checks of encoder ownership, language gating and A/B fallback."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class Wave:
    def __init__(self, values):
        self.values = list(values)
        self.size = len(self.values)

    def reshape(self, *_):
        return self

    def __getitem__(self, index):
        return Wave(self.values[index]) if isinstance(index, slice) else self.values[index]


class Tensor:
    def __init__(self, values, device="cpu"):
        self.values, self.device = list(values), device

    def __getitem__(self, index):
        if isinstance(index, Tensor):
            return Tensor([self.values[i] for i in index.values], self.device)
        return self.values[index]

    def float(self):
        return self


class TorchDouble(ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.in_inference_mode = False

    @contextmanager
    def inference_mode(self):
        self.in_inference_mode = True
        try:
            yield
        finally:
            self.in_inference_mode = False

    @staticmethod
    def tensor(values, device=None):
        return Tensor(values, device)

    @staticmethod
    def softmax(tensor, dim):
        values = [math.exp(x) for x in tensor.values]
        return Tensor([x / sum(values) for x in values])

    @staticmethod
    def argmax(tensor):
        return max(range(len(tensor.values)), key=tensor.values.__getitem__)


# Load the real ASR module with only its numerical boundary replaced. The
# normal test interpreter does not need NumPy, Torch, models, or a GPU.
numpy = ModuleType("numpy")
numpy.float32 = "float32"
numpy.asarray = lambda values, dtype=None: values if isinstance(values, Wave) else Wave(values)
numpy.abs = lambda wave: Wave(abs(x) for x in wave.values)
numpy.max = lambda wave: max(wave.values)
source = Path(__file__).resolve().parents[2] / "server/asr/whisper_asr.py"
spec = importlib.util.spec_from_file_location("whisper_encoder_under_test", source)
asr = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"numpy": numpy}):
    spec.loader.exec_module(asr)


class Features:
    device = "cpu"

    def __init__(self, wave):
        self.wave = wave

    def to(self, *_args, **_kwargs):
        return self


class Processor:
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99)

    def __call__(self, wave, **_kwargs):
        return SimpleNamespace(input_features=Features(wave))

    def batch_decode(self, ids, **_kwargs):
        return ids


class Model:
    def __init__(self, torch, probabilities=(0.8, 0.1, 0.1), text="नमस्ते आप कैसे हैं।", gate_error=False):
        self.torch = torch
        self.probabilities, self.text, self.gate_error = probabilities, text, gate_error
        self.model = SimpleNamespace(encoder=self.encode)
        self.generation_config = SimpleNamespace(lang_to_id={"<|hi|>": 0, "<|en|>": 1, "<|ur|>": 2})
        self.encoded, self.gated, self.generated, self.generate_kwargs = [], [], [], []

    def parameters(self):
        yield SimpleNamespace(dtype="float16")

    def assert_guarded(self):
        assert asr._GEN_LOCK.locked()
        assert self.torch.in_inference_mode

    def encode(self, features):
        self.assert_guarded()
        result = SimpleNamespace(last_hidden_state=object(), features=features)
        self.encoded.append(result)
        return result

    def __call__(self, *, encoder_outputs, decoder_input_ids):
        self.assert_guarded()
        self.gated.append(encoder_outputs[0])
        if self.gate_error:
            raise RuntimeError("language detector unavailable")
        scores = Tensor([math.log(x) for x in self.probabilities])

        class Logits:
            def __getitem__(self, index):
                assert index == (0, -1)
                return scores

        return SimpleNamespace(logits=Logits())

    def generate(self, features, **kwargs):
        self.assert_guarded()
        self.generate_kwargs.append(kwargs.copy())
        outputs = kwargs.get("encoder_outputs")
        if outputs is None:
            outputs = self.encode(features)
        assert not getattr(outputs, "consumed_by_generate", False)
        outputs.consumed_by_generate = True
        self.generated.append(outputs)
        return [self.text]


class WhisperEncoderReuseTests(unittest.TestCase):
    def run_transcription(self, flag, *, probabilities=(0.8, 0.1, 0.1), text="नमस्ते आप कैसे हैं।", wave=None, language="hi", gate_error=False):
        torch = TorchDouble()
        model = Model(torch, probabilities, text, gate_error)
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ), patch.multiple(
            asr, _MODEL=model, _PROCESSOR=Processor(), _LANG_TOKEN_IDS={}
        ):
            if flag is None:
                os.environ.pop("WHISPER_REUSE_ENCODER", None)
            else:
                os.environ["WHISPER_REUSE_ENCODER"] = flag
            result = asr._transcribe_sync(wave if wave is not None else Wave([0.1] * 8000), language)
        return result, model

    def test_default_reuses_encoder_and_preserves_text_and_generation_options(self):
        old_text, old = self.run_transcription("0")
        new_text, new = self.run_transcription(None)
        self.assertEqual(new_text, old_text)
        self.assertEqual(len(old.encoded), 2)
        self.assertEqual(len(new.encoded), 1)
        self.assertIs(new.gated[0], new.generated[0].last_hidden_state)
        new_options = new.generate_kwargs[0].copy()
        self.assertIs(new_options.pop("encoder_outputs"), new.encoded[0])
        self.assertEqual(new_options, old.generate_kwargs[0])

    def test_rejected_language_stops_after_one_encoder_in_both_modes(self):
        for flag in ("0", "1"):
            with self.subTest(flag=flag):
                text, model = self.run_transcription(flag, probabilities=(0.05, 0.9, 0.05))
                self.assertEqual(text, "")
                self.assertEqual(len(model.encoded), 1)
                self.assertFalse(model.generated)

    def test_language_family_and_uncertain_single_word_filters_are_unchanged(self):
        for flag in ("0", "1"):
            with self.subTest(flag=flag):
                family_text, _ = self.run_transcription(flag, probabilities=(0.05, 0.05, 0.9))
                self.assertEqual(family_text, "नमस्ते आप कैसे हैं।")
                single_text, _ = self.run_transcription(flag, probabilities=(0.2, 0.6, 0.2), text="नमस्ते")
                self.assertEqual(single_text, "")
                clean_text, _ = self.run_transcription(flag, text="Thanks for watching")
                self.assertEqual(clean_text, "")

    def test_short_or_silent_audio_does_not_encode(self):
        for flag in ("0", "1"):
            for wave in (Wave([0.1] * 100), Wave([0.0] * 8000)):
                with self.subTest(flag=flag, samples=wave.size):
                    text, model = self.run_transcription(flag, wave=wave)
                    self.assertEqual(text, "")
                    self.assertFalse(model.encoded)

    def test_no_language_gate_still_encodes_once(self):
        for flag in ("0", "1"):
            text, model = self.run_transcription(flag, language="en", text="Hello there.")
            self.assertEqual(text, "Hello there.")
            self.assertEqual(len(model.encoded), 1)
            self.assertFalse(model.gated)

    def test_gate_error_keeps_existing_transcription_fallback(self):
        for flag, count in (("0", 2), ("1", 1)):
            text, model = self.run_transcription(flag, gate_error=True)
            self.assertEqual(text, "नमस्ते आप कैसे हैं।")
            self.assertEqual(len(model.encoded), count)

    def test_flag_is_read_each_call_and_outputs_are_not_shared_across_audio(self):
        torch, processor = TorchDouble(), Processor()
        model = Model(torch)
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ), patch.multiple(
            asr, _MODEL=model, _PROCESSOR=processor, _LANG_TOKEN_IDS={}
        ):
            counts = []
            for flag, amplitude in (("1", 0.1), ("0", 0.2), ("1", 0.3)):
                before = len(model.encoded)
                os.environ["WHISPER_REUSE_ENCODER"] = flag
                self.assertEqual(asr._transcribe_sync(Wave([amplitude] * 8000), "hi"), model.text)
                counts.append(len(model.encoded) - before)
        self.assertEqual(counts, [1, 2, 1])
        self.assertEqual(len({id(item) for item in model.generated}), 3)


if __name__ == "__main__":
    unittest.main()
