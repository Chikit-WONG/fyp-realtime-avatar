"""Dependency-free run timing aggregation and JSON serialization."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Dict, Iterable, Mapping, Tuple


TIMING_PHASES = (
    "wan_step",
    "vae_decode",
    "device_to_host",
    "jpeg_encode",
    "server_emit",
    "network",
    "browser_decode",
    "browser_paint",
    "browser_ttff",
    "first_complete_use",
    "cold_compile",
)


def _finite_values(values: Iterable[Real]) -> Tuple[float, ...]:
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("metric samples must be real numbers")
        sample = float(value)
        if not math.isfinite(sample):
            raise ValueError("metric samples must be finite")
        result.append(sample)
    if not result:
        raise ValueError("at least one metric sample is required")
    return tuple(result)


def percentile(values: Iterable[Real], percent: float) -> float:
    """Return an R-7/NumPy-default linearly interpolated percentile."""

    samples = sorted(_finite_values(values))
    if isinstance(percent, bool) or not isinstance(percent, Real):
        raise TypeError("percent must be a real number")
    percent_value = float(percent)
    if not math.isfinite(percent_value) or not 0.0 <= percent_value <= 100.0:
        raise ValueError("percent must be between 0 and 100")
    if len(samples) == 1:
        return samples[0]
    position = (len(samples) - 1) * percent_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return samples[lower]
    fraction = position - lower
    return samples[lower] + (samples[upper] - samples[lower]) * fraction


def p50(values: Iterable[Real]) -> float:
    return percentile(values, 50.0)


def p95(values: Iterable[Real]) -> float:
    return percentile(values, 95.0)


@dataclass(frozen=True)
class MetricSummary:
    count: int
    minimum: float
    maximum: float
    mean: float
    p50: float
    p95: float

    @classmethod
    def from_samples(cls, values: Iterable[Real]) -> "MetricSummary":
        samples = _finite_values(values)
        return cls(
            count=len(samples),
            minimum=min(samples),
            maximum=max(samples),
            mean=statistics.fmean(samples),
            p50=p50(samples),
            p95=p95(samples),
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "p50": self.p50,
            "p95": self.p95,
        }


@dataclass
class RunMetrics:
    """Timing samples and counters for one experiment run or benchmark series.

    Every value in ``timings_ms`` is milliseconds.  Keeping samples instead of
    only aggregates makes the 2-warmup/20-measured protocol auditable.
    """

    run_id: str
    variant_code: str
    resolution: Tuple[int, int]
    fps: float = 20.0
    cold: bool | None = False
    timings_ms: Dict[str, list[float]] = field(default_factory=dict)
    counters: Dict[str, float | int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must not be empty")
        if not self.variant_code:
            raise ValueError("variant_code must not be empty")
        if len(self.resolution) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.resolution
        ):
            raise ValueError("resolution must be a positive (height, width) pair")
        if isinstance(self.fps, bool) or not isinstance(self.fps, Real) or self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.cold is not None and not isinstance(self.cold, bool):
            raise TypeError("cold must be boolean or None when compile state is unknown")

        raw_timings = self.timings_ms
        self.timings_ms = {}
        for name, samples in raw_timings.items():
            self.extend_timing(name, samples)
        for name, value in self.counters.items():
            self._validate_counter(name, value)

    def add_timing(self, name: str, milliseconds: Real) -> None:
        self._validate_metric_name(name)
        sample = _finite_values((milliseconds,))[0]
        if sample < 0:
            raise ValueError("timing samples cannot be negative")
        self.timings_ms.setdefault(name, []).append(sample)

    def extend_timing(self, name: str, milliseconds: Iterable[Real]) -> None:
        self._validate_metric_name(name)
        samples = _finite_values(milliseconds)
        if any(sample < 0 for sample in samples):
            raise ValueError("timing samples cannot be negative")
        self.timings_ms.setdefault(name, []).extend(samples)

    def record_wan_step(self, step_index: int, milliseconds: Real) -> None:
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            raise ValueError("step_index must be a non-negative integer")
        sample = _finite_values((milliseconds,))[0]
        self.add_timing("wan_step", sample)
        self.add_timing(f"wan_step_{step_index}", sample)

    def set_counter(self, name: str, value: Real) -> None:
        self._validate_counter(name, value)
        self.counters[name] = int(value) if isinstance(value, int) else float(value)

    def summary(self, name: str) -> MetricSummary:
        try:
            return MetricSummary.from_samples(self.timings_ms[name])
        except KeyError as exc:
            raise KeyError(f"no timing samples recorded for {name!r}") from exc

    def p50(self, name: str) -> float:
        return self.summary(name).p50

    def p95(self, name: str) -> float:
        return self.summary(name).p95

    @property
    def browser_ttff_p50_ms(self) -> float:
        return self.p50("browser_ttff")

    @property
    def browser_ttff_p95_ms(self) -> float:
        return self.p95("browser_ttff")

    def meets_ttff_target(self, target_ms: float = 600.0) -> bool:
        if isinstance(target_ms, bool) or not isinstance(target_ms, Real) or target_ms < 0:
            raise ValueError("target_ms must be non-negative")
        return self.browser_ttff_p95_ms <= float(target_ms)

    def to_dict(self, *, include_samples: bool = True) -> dict[str, Any]:
        timings: dict[str, Any] = {}
        for name in sorted(self.timings_ms):
            entry: dict[str, Any] = {"summary": self.summary(name).to_dict()}
            if include_samples:
                entry["samples"] = list(self.timings_ms[name])
            timings[name] = entry
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "variant_code": self.variant_code,
            "resolution": list(self.resolution),
            "fps": float(self.fps),
            "cold": self.cold,
            "timing_unit": "ms",
            "timings": timings,
            "counters": dict(sorted(self.counters.items())),
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int | None = 2, include_samples: bool = True) -> str:
        return json.dumps(
            self.to_dict(include_samples=include_samples),
            allow_nan=False,
            ensure_ascii=False,
            indent=indent,
            sort_keys=True,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunMetrics":
        timings = {
            name: list(entry.get("samples", ()))
            for name, entry in payload.get("timings", {}).items()
        }
        if any(not samples for samples in timings.values()):
            raise ValueError("serialized metrics must include raw timing samples")
        return cls(
            run_id=str(payload["run_id"]),
            variant_code=str(payload["variant_code"]),
            resolution=tuple(payload["resolution"]),
            fps=float(payload.get("fps", 20.0)),
            cold=(
                payload.get("cold")
                if isinstance(payload.get("cold"), bool)
                else None
            ),
            timings_ms=timings,
            counters=dict(payload.get("counters", {})),
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, payload: str) -> "RunMetrics":
        return cls.from_dict(json.loads(payload))

    @staticmethod
    def _validate_metric_name(name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric name must not be empty")

    @classmethod
    def _validate_counter(cls, name: str, value: Real) -> None:
        cls._validate_metric_name(name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError("counter values must be finite real numbers")
