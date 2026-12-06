"""Explicit synthesis failures, including already forwarded partial PCM."""
from __future__ import annotations


class SynthesisFailure(RuntimeError):
    def __init__(self, reason: str, *, emitted_bytes: int, rate: int,
                 budget: float | None = None):
        self.reason = reason
        self.emitted_bytes = emitted_bytes
        self.rate = rate
        self.budget = budget
        message = "synthesis produced no usable PCM" if reason == "no_usable_pcm" else f"TTS {reason}"
        super().__init__(f"{message}: emitted {emitted_bytes} PCM bytes")

    def details(self) -> dict:
        return dict(reason=self.reason, pcm_emitted=self.emitted_bytes > 0,
                    emitted_bytes=self.emitted_bytes,
                    emitted_ms=self.emitted_bytes * 500 / self.rate,
                    budget_sec=self.budget)
