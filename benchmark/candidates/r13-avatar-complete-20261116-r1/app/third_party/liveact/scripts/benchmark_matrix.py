#!/usr/bin/env python3
"""Run the fixed LiveAct benchmark protocol through the experiment HTTP API.

The output has no cross-resolution aggregate by design.  Every missing or failed
measurement is written as ``status: N/A`` rather than inferred from another cell.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from liveact_experiments.metrics import MetricSummary, TIMING_PHASES  # noqa: E402
from liveact_experiments.variants import VARIANTS  # noqa: E402


WARMUP_RUNS = 2
MEASURED_RUNS = 20
STEADY_CHUNKS = 30
TTFF_TARGET_MS = 600.0
FORMAL_FIRST_FRAME_AUDIO_MODE = "legacy-muted"
FORMAL_BROWSER_AUDIO_MODE = "silent_benchmark"
CANONICAL_VARIANTS = tuple("RABCDEFGHI")
CANONICAL_SINGLE_VARIANTS = tuple("ABCDEFGHI")
FOLLOWUP_VARIANTS = tuple("JKLMN")
# A is rerun with the follow-up cohort so quality and steady comparisons keep a
# same-revision, same-input single-card reference.
FOLLOWUP_CONTROL_VARIANTS = ("A", "B", "D", "E", "F", "G")
FOLLOWUP_COHORT_VARIANTS = FOLLOWUP_CONTROL_VARIANTS + FOLLOWUP_VARIANTS
# O changes the temporal spatial scope policy, so it is deliberately measured
# in a new same-revision cohort instead of being appended to the already-frozen
# J-N follow-up evidence.  A/F/K/N are rerun, not borrowed across reports.
TRANSITION_VARIANTS = ("O",)
TRANSITION_CONTROL_VARIANTS = ("A", "F", "K", "N")
TRANSITION_COHORT_VARIANTS = TRANSITION_CONTROL_VARIANTS + TRANSITION_VARIANTS
# P is a new mask/ROI policy and must be compared with a freshly rerun O under
# one clean revision.  Its evidence is deliberately isolated from the frozen
# A/F/K/N/O transition report.
TRANSITION_V2_VARIANTS = ("P",)
TRANSITION_V2_CONTROL_VARIANTS = ("A", "F", "K", "N", "O")
TRANSITION_V2_COHORT_VARIANTS = (
    TRANSITION_V2_CONTROL_VARIANTS + TRANSITION_V2_VARIANTS
)
# Q changes the spatial layout from a rectangle to a fixed non-rectangular
# token bucket.  It therefore gets a third, fresh clean-revision cohort.  The
# rerun P/O cells are controls local to this report and must not replace the
# already-published transition/transition-v2 evidence.
TRANSITION_V3_VARIANTS = ("Q",)
TRANSITION_V3_CONTROL_VARIANTS = ("A", "F", "K", "N", "O", "P")
TRANSITION_V3_COHORT_VARIANTS = (
    TRANSITION_V3_CONTROL_VARIANTS + TRANSITION_V3_VARIANTS
)
BENCHMARK_COHORTS = {
    "canonical": CANONICAL_VARIANTS,
    "followup": FOLLOWUP_COHORT_VARIANTS,
    "transition": TRANSITION_COHORT_VARIANTS,
    "transition-v2": TRANSITION_V2_COHORT_VARIANTS,
    "transition-v3": TRANSITION_V3_COHORT_VARIANTS,
}
WINNER_CANDIDATES = tuple("DEFGHIJKLMNOPQ")
_SHA256_HEX_LENGTH = 64
DEFAULT_BASE_URL = "http://127.0.0.1:5001"


def not_available(reason: str) -> dict[str, Any]:
    return {"status": "N/A", "reason": reason}


def resolution_key(resolution: Sequence[int]) -> str:
    if len(resolution) != 2 or any(int(value) <= 0 for value in resolution):
        raise ValueError("resolution must be positive WIDTHxHEIGHT")
    return f"{int(resolution[0])}x{int(resolution[1])}"


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("resolution must look like 416x720") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("resolution dimensions must be positive")
    return width, height


def file_sha256(path: str | Path) -> str:
    """Hash a persisted input without loading a long audio clip into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def benchmark_configuration(common_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical cross-matrix input fingerprint."""

    return {
        "avatar_id": str(common_payload.get("avatar_id", "")),
        "mask_revision": int(common_payload.get("mask_revision", 0)),
        "prompt": str(common_payload.get("prompt", "")),
        "seed": int(common_payload.get("seed", 42)),
        "audio_sha256": file_sha256(str(common_payload.get("audio_path", ""))),
    }


def _validated_audio_sha256(value: Any, *, source: str) -> str:
    digest = str(value or "").lower()
    if len(digest) != _SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{source} has no valid audio_sha256 fingerprint")
    return digest


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _artifact_run_directory(root: Path, run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError(f"unsafe run id: {run_id!r}")
    resolved_root = root.resolve()
    directory = (resolved_root / run_id).resolve()
    if directory.parent != resolved_root or not directory.is_dir():
        raise ValueError(f"run artifacts are missing: {run_id}")
    return directory


def _config_variant_code(config: Mapping[str, Any]) -> str:
    variant = config.get("variant")
    if isinstance(variant, Mapping):
        variant = variant.get("code")
    code = str(variant or "").upper()
    if code not in VARIANTS:
        raise ValueError("run config has an invalid variant")
    return code


def _persisted_browser_ttff(directory: Path, metrics: Mapping[str, Any]) -> float:
    raw = json.loads((directory / "browser-metrics.json").read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], Mapping):
        raise ValueError(f"{directory.name} must contain exactly one browser metrics sample")
    sample = raw[0]
    click = float(sample["click_epoch_ms"])
    paint = float(sample["first_paint_epoch_ms"])
    persisted = float(sample["browser_ttff_ms"])
    if (
        not all(math.isfinite(value) for value in (click, paint, persisted))
        or paint < click
        or not math.isclose(paint - click, persisted, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError(f"{directory.name} has invalid browser timing timestamps")
    entry = (metrics.get("timings") or {}).get("browser_ttff")
    values = entry.get("samples") if isinstance(entry, Mapping) else None
    if (
        not isinstance(values, list)
        or len(values) != 1
        or not math.isclose(float(values[0]), persisted, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError(f"{directory.name} metrics/browser TTFF disagree")
    return persisted


@dataclass
class HttpRunClient:
    base_url: str
    timeout_seconds: float = 3600.0

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        url = path if path.startswith(("http://", "https://")) else f"{self.base_url.rstrip('/')}{path}"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _request_multipart(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST the multipart contract used by ``/api/runs``.

        ``request-json`` supplies a local ``audio_path``; it is uploaded anew for
        every controlled repetition.  Benchmark-only fields are harmless extra
        form fields and remain visible to future API revisions.
        """

        audio_value = payload.get("audio_path") or payload.get("audio")
        if not isinstance(audio_value, str) or not audio_value:
            raise ValueError("run payload must contain a local audio_path")
        audio_path = Path(audio_value)
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        boundary = f"----LiveActBenchmark{uuid.uuid4().hex}"
        body = bytearray()

        def line(value: bytes = b"") -> None:
            body.extend(value)
            body.extend(b"\r\n")

        for name, value in payload.items():
            if name in {"audio", "audio_path"} or value is None:
                continue
            if name == "resolution" and isinstance(value, (list, tuple)) and len(value) == 2:
                rendered = resolution_key(value)
            elif isinstance(value, (dict, list, tuple)):
                rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            else:
                rendered = str(value)
            line(f"--{boundary}".encode("ascii"))
            line(f'Content-Disposition: form-data; name="{name}"'.encode("utf-8"))
            line()
            line(rendered.encode("utf-8"))

        media_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
        line(f"--{boundary}".encode("ascii"))
        line(
            (
                f'Content-Disposition: form-data; name="audio"; '
                f'filename="{audio_path.name}"'
            ).encode("utf-8")
        )
        line(f"Content-Type: {media_type}".encode("ascii"))
        line()
        body.extend(audio_path.read_bytes())
        line()
        line(f"--{boundary}--".encode("ascii"))

        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}{path}",
            data=bytes(body),
            headers={
                "Accept": "application/json",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _wait_for_terminal_event(self, run_id: str) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/api/runs/{run_id}/events",
            headers={"Accept": "text/event-stream"},
        )
        event_name = "message"
        data_lines: list[str] = []
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            while True:
                raw = response.readline()
                if not raw:
                    break
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data_lines:
                        payload = json.loads("\n".join(data_lines))
                        terminal_name = payload.get("event", event_name)
                        if terminal_name == "failed":
                            raise RuntimeError(payload.get("error") or payload.get("message") or "run failed")
                        if terminal_name == "completed":
                            return payload
                    event_name = "message"
                    data_lines = []
                elif line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
        raise RuntimeError(f"run {run_id} event stream ended without a terminal event")

    def run_once(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        created = self._request_multipart("/api/runs", payload)
        run_id = created.get("run_id") or created.get("id")
        if not run_id:
            raise RuntimeError("POST /api/runs response did not contain run_id")
        self._wait_for_terminal_event(str(run_id))
        metrics = self._request_json("GET", f"/api/runs/{run_id}/metrics.json")
        metrics.setdefault("run_id", str(run_id))
        return metrics

    def prepare_variant(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Queue avatar-only work before timed runs for precompute-capable variants.

        The GPU worker queue preserves submission order, so the first warmup run
        cannot overtake this preparation.  Preparation time remains outside the
        measured click-to-first-frame series and is returned for auditability.
        """

        resolution = payload.get("resolution")
        if isinstance(resolution, (list, tuple)):
            resolution = resolution_key(resolution)
        preparation = {
            key: value
            for key, value in payload.items()
            if key in {"avatar_id", "mask_revision", "variant", "prompt", "seed"}
        }
        preparation["resolution"] = resolution
        submitted = self._request_json("POST", "/api/preparations", preparation)
        preparation_id = submitted.get("preparation_id") or submitted.get("id")
        status_url = submitted.get("status_url")
        if not preparation_id:
            raise RuntimeError("POST /api/preparations response did not contain preparation_id")
        if not status_url:
            status_url = f"/api/preparations/{preparation_id}"

        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                status_payload = self._request_json("GET", str(status_url))
            except urllib.error.HTTPError as exc:
                # The enqueue acknowledgement can win a very small race with
                # the worker creating its in-memory status record.
                if exc.code == 404 and time.monotonic() < deadline:
                    time.sleep(0.25)
                    continue
                raise
            record = status_payload.get("preparation")
            if not isinstance(record, Mapping):
                record = status_payload
            status = str(record.get("status", "")).lower()
            if status in {"ready", "completed", "complete", "done"}:
                return {
                    **dict(record),
                    "preparation_id": str(preparation_id),
                    "status_url": str(status_url),
                }
            if status in {"failed", "error"}:
                raise RuntimeError(
                    record.get("error") or record.get("message") or "preparation failed"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"preparation {preparation_id} did not become ready")
            time.sleep(0.25)

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/health")


def _timing_samples(payload: Mapping[str, Any]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    timings = payload.get("timings", {})
    if isinstance(timings, Mapping):
        for name, entry in timings.items():
            if isinstance(entry, Mapping):
                samples = entry.get("samples", ())
            elif isinstance(entry, (list, tuple)):
                samples = entry
            else:
                samples = (entry,)
            numeric = [
                float(value)
                for value in samples
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ]
            if numeric:
                result[str(name)] = numeric
    direct = payload.get("timings_ms", {})
    if isinstance(direct, Mapping):
        for name, samples in direct.items():
            if not isinstance(samples, (list, tuple)):
                samples = (samples,)
            numeric = [
                float(value)
                for value in samples
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ]
            if numeric:
                result.setdefault(str(name), []).extend(numeric)
    return result


def _one_value_per_run(payload: Mapping[str, Any]) -> dict[str, float]:
    # A measured repetition contributes one observation to each run-level metric.
    # When a backend records sub-events, its median is the stable run observation.
    values: dict[str, float] = {}
    for name, samples in _timing_samples(payload).items():
        ordered = sorted(samples)
        middle = len(ordered) // 2
        values[name] = (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )
    return values


def _aggregate_cold_state(
    runs: Sequence[Mapping[str, Any]],
) -> tuple[bool | None, list[bool | None]]:
    """Aggregate the run-level compile-state flag without treating it as ms.

    ``RunMetrics.cold`` is a tri-state provenance field, not a timing sample:
    ``True`` means at least one new graph was observed during the run,
    ``False`` means no new graph was observed, and ``None`` means the engine
    could not establish the state.  A benchmark cell is cold when any measured
    run is cold, hot only when every measured run is explicitly hot, and
    otherwise unknown.  Keep the per-run states so that the aggregate remains
    auditable.
    """

    states: list[bool | None] = []
    for run in runs:
        value = run.get("cold")
        if value is not None and not isinstance(value, bool):
            raise ValueError("run cold state must be boolean or null")
        states.append(value)
    if any(value is True for value in states):
        return True, states
    if states and all(value is False for value in states):
        return False, states
    return None, states


def _aggregate_measured_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(runs) != MEASURED_RUNS:
        return not_available(f"expected {MEASURED_RUNS} measured runs, received {len(runs)}")
    per_run = [_one_value_per_run(run) for run in runs]
    metric_names = sorted(
        set(TIMING_PHASES).union(*(values.keys() for values in per_run))
    )
    metrics: dict[str, Any] = {}
    for name in metric_names:
        if any(name not in values for values in per_run):
            metrics[name] = not_available("metric missing from one or more measured runs")
            continue
        samples = [values[name] for values in per_run]
        summary = MetricSummary.from_samples(samples)
        metrics[name] = {
            "status": "ok",
            "unit": "ms",
            "samples": samples,
            "summary": summary.to_dict(),
        }
    ttff = metrics.get("browser_ttff")
    latency_status = "N/A"
    if isinstance(ttff, Mapping) and ttff.get("status") == "ok":
        latency_status = "pass" if ttff["summary"]["p95"] <= TTFF_TARGET_MS else "fail"
    cold, measured_cold_states = _aggregate_cold_state(runs)
    result = {
        "status": "ok",
        "warmup_runs_discarded": WARMUP_RUNS,
        "measured_run_count": len(runs),
        "run_ids": [run.get("run_id") for run in runs],
        "cold": cold,
        "measured_cold_states": measured_cold_states,
        "metrics": metrics,
        "latency_target_ms": TTFF_TARGET_MS,
        "latency_status": latency_status,
    }
    provenance_records = []
    for run in runs:
        metadata = run.get("metadata")
        if not isinstance(metadata, Mapping):
            provenance_records = []
            break
        provenance_records.append(
            (
                str(metadata.get("git_revision") or "").lower(),
                metadata.get("git_dirty"),
                str(metadata.get("model_revision") or ""),
            )
        )
    if provenance_records:
        revisions = {record[0] for record in provenance_records}
        dirty_states = {record[1] for record in provenance_records}
        model_revisions = {record[2] for record in provenance_records}
        if (
            len(revisions) == 1
            and len(next(iter(revisions))) == 40
            and all(character in "0123456789abcdef" for character in next(iter(revisions)))
            and dirty_states == {False}
            and len(model_revisions) == 1
            and bool(next(iter(model_revisions)))
        ):
            result["provenance"] = {
                "status": "ok",
                "git_revision": next(iter(revisions)),
                "git_dirty": False,
                "model_revision": next(iter(model_revisions)),
            }
        else:
            result["provenance"] = not_available(
                "measured runs do not share one clean Git/model revision"
            )
    return result


def _validate_required_cohort_provenance(
    cells: Mapping[str, Mapping[str, Any]], cohort: str
) -> dict[str, Any]:
    required = BENCHMARK_COHORTS[cohort]
    selected: dict[str, Mapping[str, Any]] = {}
    for code in required:
        cell = cells.get(code)
        if not isinstance(cell, Mapping) or cell.get("status") != "ok":
            raise ValueError(f"required {cohort} cohort cell {code} is not measured")
        selected[code] = cell
    return _validate_uniform_cell_provenance(selected, scope=f"required {cohort} cohort")


def _validate_uniform_cell_provenance(
    cells: Mapping[str, Mapping[str, Any]], *, scope: str
) -> dict[str, Any]:
    if not cells:
        raise ValueError(f"{scope} contains no measured cells")
    fingerprints = set()
    for code, cell in cells.items():
        provenance = cell.get("provenance") if isinstance(cell, Mapping) else None
        if not isinstance(provenance, Mapping) or provenance.get("status") != "ok":
            raise ValueError(f"{scope} cell {code} has no clean provenance")
        revision = str(provenance.get("git_revision") or "").lower()
        dirty = provenance.get("git_dirty")
        model_revision = str(provenance.get("model_revision") or "")
        if (
            len(revision) != 40
            or any(character not in "0123456789abcdef" for character in revision)
            or dirty is not False
            or not model_revision
        ):
            raise ValueError(f"{scope} cell {code} has dirty or invalid provenance")
        fingerprints.add((revision, dirty, model_revision))
    if len(fingerprints) != 1:
        raise ValueError(f"{scope} spans different Git/model revisions")
    revision, dirty, model_revision = next(iter(fingerprints))
    return {
        "git_revision": revision,
        "git_dirty": dirty,
        "model_revision": model_revision,
    }


def _run_cell(
    client: HttpRunClient,
    *,
    common_payload: Mapping[str, Any],
    variant: str,
    resolution: tuple[int, int],
) -> dict[str, Any]:
    warmup_ids = []
    try:
        preparation: Mapping[str, Any] | None = None
        prepare = getattr(client, "prepare_variant", None)
        if callable(prepare):
            preparation = prepare(
                {
                    **common_payload,
                    "variant": variant,
                    "resolution": list(resolution),
                }
            )
        else:
            preparation = not_available(
                "client does not expose prepare_variant; static avatar conditions must already be ready"
            )
        warmup_observations = []
        for index in range(WARMUP_RUNS):
            payload = {
                **common_payload,
                "variant": variant,
                "resolution": list(resolution),
                "benchmark": {"phase": "warmup", "index": index},
            }
            warmup_result = client.run_once(payload)
            warmup_ids.append(warmup_result.get("run_id"))
            warmup_observations.append(_one_value_per_run(warmup_result))
        measured = []
        for index in range(MEASURED_RUNS):
            payload = {
                **common_payload,
                "variant": variant,
                "resolution": list(resolution),
                "benchmark": {"phase": "measured", "index": index},
            }
            measured.append(client.run_once(payload))
        result = _aggregate_measured_runs(measured)
        result["warmup_run_ids"] = warmup_ids
        result["warmup_observations_discarded"] = warmup_observations
        if preparation is not None:
            result["preparation"] = dict(preparation)
        return result
    except Exception as exc:
        return not_available(f"{type(exc).__name__}: {exc}")


def _latency_p95(cell: Mapping[str, Any]) -> Optional[float]:
    """Return only the acceptance metric: browser click to Canvas paint.

    Server-first-frame timings remain useful diagnostics, but substituting one
    here would permit a false green result when no browser ever painted a frame.
    """

    metrics = cell.get("metrics", {})
    metric = metrics.get("browser_ttff") if isinstance(metrics, Mapping) else None
    if isinstance(metric, Mapping) and metric.get("status") == "ok":
        value = metric.get("summary", {}).get("p95")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def select_winner(cells: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    ranked = []
    for code in WINNER_CANDIDATES:
        value = _latency_p95(cells.get(code, {}))
        if value is not None:
            ranked.append((value, code))
    return min(ranked)[1] if ranked else None


def _variant_cohort(variants: Sequence[str]) -> str:
    observed = set(variants)
    if observed == set(FOLLOWUP_COHORT_VARIANTS):
        return "followup"
    if observed == set(TRANSITION_COHORT_VARIANTS):
        return "transition"
    if observed == set(TRANSITION_V2_COHORT_VARIANTS):
        return "transition-v2"
    if observed == set(TRANSITION_V3_COHORT_VARIANTS):
        return "transition-v3"
    if observed in (
        set(CANONICAL_VARIANTS),
        set(CANONICAL_SINGLE_VARIANTS),
        {"R"},
    ):
        return "canonical"
    return "partial"


def _steady_result(
    client: HttpRunClient,
    *,
    common_payload: Mapping[str, Any],
    variant: str,
    resolution: tuple[int, int],
    discard_warmup_runs: int = WARMUP_RUNS,
) -> dict[str, Any]:
    payload = {
        **common_payload,
        "variant": variant,
        "resolution": list(resolution),
        "benchmark": {"phase": "steady", "steady_chunks": STEADY_CHUNKS},
    }
    try:
        preparation: Mapping[str, Any] | None = None
        prepare = getattr(client, "prepare_variant", None)
        if callable(prepare):
            preparation = prepare(payload)
        warmup_run_ids: list[str] = []
        warmup_observations: list[dict[str, float]] = []
        for index in range(discard_warmup_runs):
            warmup_payload = {
                **payload,
                "benchmark": {
                    "phase": "steady_warmup",
                    "index": index,
                    "steady_chunks": STEADY_CHUNKS,
                },
            }
            warmup = client.run_once(warmup_payload)
            warmup_run_ids.append(str(warmup.get("run_id") or ""))
            warmup_observations.append(_one_value_per_run(warmup))
        collected: list[float] = []
        run_ids: list[str] = []
        metric_name = None
        # Canonical clips are intentionally only 6–8 seconds. Accumulate
        # consecutive fixed-input runs until the protocol has 30 actual steady
        # chunks instead of fabricating a longer audio timeline.
        for repetition in range(STEADY_CHUNKS):
            run_payload = {
                **payload,
                "benchmark": {
                    "phase": "steady",
                    "steady_chunks": STEADY_CHUNKS,
                    "repetition": repetition,
                },
            }
            run = client.run_once(run_payload)
            run_ids.append(str(run.get("run_id") or ""))
            all_samples = _timing_samples(run)
            for candidate in ("steady_chunk", "steady_chunk_ms", "chunk"):
                if all_samples.get(candidate):
                    metric_name = candidate
                    collected.extend(all_samples[candidate])
                    break
            if len(collected) >= STEADY_CHUNKS:
                break
        if len(collected) < STEADY_CHUNKS:
            return not_available(
                f"backend returned only {len(collected)} of {STEADY_CHUNKS} steady chunk samples"
            )
        samples = tuple(collected[:STEADY_CHUNKS])
        summary = MetricSummary.from_samples(samples)
        result = {
            "status": "ok",
            "variant": variant,
            "run_ids": run_ids,
            "metric": metric_name,
            "chunk_count": len(samples),
            "samples_ms": list(samples),
            "summary_ms": summary.to_dict(),
            "warmup_runs_discarded": discard_warmup_runs,
            "warmup_run_ids": warmup_run_ids,
            "warmup_observations_discarded": warmup_observations,
        }
        if preparation is not None:
            result["preparation"] = dict(preparation)
        return result
    except Exception as exc:
        return not_available(f"{type(exc).__name__}: {exc}")


def run_benchmark_matrix(
    client: HttpRunClient,
    *,
    common_payload: Mapping[str, Any],
    variants: Sequence[str],
    resolutions: Sequence[tuple[int, int]],
    forced_winner: Optional[str] = None,
    required_cohort: Optional[str] = None,
) -> dict[str, Any]:
    invalid_variants = [code for code in variants if code not in VARIANTS]
    if invalid_variants:
        raise ValueError(f"unknown variants: {invalid_variants}")
    if forced_winner is not None and forced_winner not in VARIANTS:
        raise ValueError(f"unknown forced winner: {forced_winner}")
    if required_cohort is not None:
        if required_cohort not in BENCHMARK_COHORTS:
            raise ValueError(f"unknown required cohort: {required_cohort}")
        missing = [
            code for code in BENCHMARK_COHORTS[required_cohort] if code not in variants
        ]
        if missing:
            raise ValueError(
                f"missing required {required_cohort} cohort variants: {', '.join(missing)}"
            )
    if len({resolution_key(item) for item in resolutions}) != len(resolutions):
        raise ValueError("duplicate resolutions are not allowed")

    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "warmup_runs": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
            "steady_chunks": STEADY_CHUNKS,
            "ttff_target_ms": TTFF_TARGET_MS,
            "resolution_aggregation": "forbidden",
        },
        "configuration": benchmark_configuration(common_payload),
        "cohort": required_cohort or _variant_cohort(variants),
        "resolutions": {},
    }
    for resolution in resolutions:
        key = resolution_key(resolution)
        cells: dict[str, Any] = {}
        for variant in variants:
            cells[variant] = _run_cell(
                client,
                common_payload=common_payload,
                variant=variant,
                resolution=resolution,
            )
        cohort_provenance = (
            _validate_required_cohort_provenance(cells, required_cohort)
            if required_cohort is not None
            else None
        )
        winner = forced_winner or select_winner(cells)
        steady: dict[str, Any] = {}
        steady_variants = []
        if isinstance(cells.get("A"), Mapping) and cells["A"].get("status") == "ok":
            steady_variants.append("A")
        if winner is not None and winner not in steady_variants:
            steady_variants.append(winner)
        for variant in steady_variants:
            if variant is None:
                continue
            steady[variant] = _steady_result(
                client,
                common_payload=common_payload,
                variant=variant,
                resolution=resolution,
                discard_warmup_runs=0,
            )
        result["resolutions"][key] = {
            "resolution": list(resolution),
            "variants": cells,
            "winner": winner if winner is not None else "N/A",
            "steady": steady or not_available("no measured winner available"),
        }
        if cohort_provenance is not None:
            result["resolutions"][key]["cohort_provenance"] = cohort_provenance
    return result


def run_steady_only_matrix(
    client: HttpRunClient,
    *,
    common_payload: Mapping[str, Any],
    resolution: tuple[int, int],
    winner: str,
) -> dict[str, Any]:
    """Run the 30-chunk steady protocol for A and any measured winner.

    No variant measurement cells are emitted, so merging this result with an
    offline browser matrix cannot accidentally replace its verified 2+20 data.
    """

    winner = str(winner).upper()
    if winner not in WINNER_CANDIDATES:
        raise ValueError(f"steady-only winner must be one of {list(WINNER_CANDIDATES)}")
    key = resolution_key(resolution)
    steady_variants = ("A", winner) if winner != "A" else ("A",)
    steady = {
        variant: _steady_result(
            client,
            common_payload=common_payload,
            variant=variant,
            resolution=resolution,
        )
        for variant in steady_variants
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "warmup_runs": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
            "steady_chunks": STEADY_CHUNKS,
            "ttff_target_ms": TTFF_TARGET_MS,
            "resolution_aggregation": "forbidden",
        },
        "configuration": benchmark_configuration(common_payload),
        "cohort": "steady_only",
        "resolutions": {
            key: {
                "resolution": list(resolution),
                "variants": {},
                "winner": winner,
                "steady": steady,
            }
        },
        "mode": "steady_only",
    }


def merge_benchmark_matrices(matrices: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge disjoint resolution/world-size runs without aggregating them.

    This is the intended way to combine the four worker configurations: R on a
    two-GPU worker and A-I on a one-GPU worker, independently for each track.
    Duplicate variant or steady cells are rejected instead of silently replaced.
    """

    if not matrices:
        raise ValueError("at least one benchmark matrix is required")
    protocol = dict(matrices[0].get("protocol") or {})
    required_protocol = {
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "steady_chunks": STEADY_CHUNKS,
        "ttff_target_ms": TTFF_TARGET_MS,
        "resolution_aggregation": "forbidden",
    }
    if any(protocol.get(key) != value for key, value in required_protocol.items()):
        raise ValueError("benchmark matrix does not use the canonical protocol")
    first_configuration = matrices[0].get("configuration")
    if not isinstance(first_configuration, Mapping):
        raise ValueError("benchmark matrix has no configuration fingerprint")
    _validated_audio_sha256(
        first_configuration.get("audio_sha256"), source="benchmark configuration"
    )

    merged: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": protocol,
        "configuration": copy.deepcopy(first_configuration),
        "resolutions": {},
        "sources_merged": len(matrices),
    }
    source_cohorts = {
        str(matrix.get("cohort"))
        for matrix in matrices
        if matrix.get("cohort") not in {None, ""}
    }
    if source_cohorts:
        merged["cohort"] = (
            next(iter(source_cohorts)) if len(source_cohorts) == 1 else "mixed"
        )
    # A steady-only companion is a first-class report input.  Preserve its mode
    # when joining the two resolution workers so build_report can distinguish it
    # from a TTFF matrix.  Mixed TTFF + steady merges intentionally keep the
    # existing combined-matrix semantics and therefore do not inherit this mode.
    if all(matrix.get("mode") == "steady_only" for matrix in matrices):
        merged["mode"] = "steady_only"
    explicit_winners: dict[str, set[str]] = {}
    for matrix in matrices:
        if dict(matrix.get("protocol") or {}) != protocol:
            raise ValueError("cannot merge matrices with different protocols")
        if matrix.get("configuration") != merged["configuration"]:
            raise ValueError("cannot merge matrices with different configuration fingerprints")
        groups = matrix.get("resolutions")
        if not isinstance(groups, Mapping):
            raise ValueError("benchmark matrix has no resolutions object")
        for raw_key, raw_group in groups.items():
            key = str(raw_key)
            if not isinstance(raw_group, Mapping):
                raise ValueError(f"resolution {key} is not an object")
            source_resolution = list(raw_group.get("resolution") or ())
            target = merged["resolutions"].setdefault(
                key,
                {
                    "resolution": source_resolution,
                    "variants": {},
                    "winner": "N/A",
                    "steady": {},
                },
            )
            if target["resolution"] != source_resolution:
                raise ValueError(f"resolution metadata disagrees for {key}")
            for code, cell in (raw_group.get("variants") or {}).items():
                code = str(code)
                if code in target["variants"]:
                    raise ValueError(f"duplicate benchmark cell {key}/{code}")
                target["variants"][code] = copy.deepcopy(cell)
            steady = raw_group.get("steady")
            if isinstance(steady, Mapping) and steady.get("status") != "N/A":
                for code, cell in steady.items():
                    code = str(code)
                    if code in target["steady"]:
                        raise ValueError(f"duplicate steady cell {key}/{code}")
                    target["steady"][code] = copy.deepcopy(cell)
            source_winner = raw_group.get("winner")
            if source_winner not in {None, "N/A"}:
                explicit_winners.setdefault(key, set()).add(str(source_winner))

    for key, group in merged["resolutions"].items():
        selected = select_winner(group["variants"])
        if selected is None:
            forced = explicit_winners.get(key, set())
            if len(forced) == 1:
                selected = next(iter(forced))
        group["winner"] = selected if selected is not None else "N/A"
        if not group["steady"]:
            group["steady"] = not_available("no measured steady result available")
    return merged


def _audio_sha256_for_run_ids(artifact_root: str | Path, run_ids: Sequence[Any]) -> str:
    if not run_ids:
        raise ValueError("browser summary contains no run ids for audio verification")
    root = Path(artifact_root).resolve()
    hashes = {
        file_sha256(_artifact_run_directory(root, str(run_id)) / "input_audio.wav")
        for run_id in run_ids
    }
    if len(hashes) != 1:
        raise ValueError("browser batch run artifacts contain different audio inputs")
    return next(iter(hashes))


def overlay_browser_summaries(
    benchmark: Mapping[str, Any],
    summaries: Sequence[Mapping[str, Any]],
    *,
    artifact_root: str | Path | None = None,
) -> dict[str, Any]:
    """Overlay verified Canvas timings while preserving server/quality run IDs."""

    result = copy.deepcopy(benchmark)
    configuration = result.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError("base benchmark has no configuration fingerprint")
    expected_audio_sha256 = _validated_audio_sha256(
        configuration.get("audio_sha256"), source="base benchmark configuration"
    )
    expected_fingerprint = (
        str(configuration.get("avatar_id") or ""),
        int(configuration.get("mask_revision")),
        str(configuration.get("prompt") or ""),
        int(configuration.get("seed")),
        expected_audio_sha256,
    )
    overlaid: set[tuple[str, str]] = set()

    def declared_identity(
        group: Mapping[str, Any],
        cell: Mapping[str, Any],
        name: str,
    ) -> Any:
        group_value = group.get(name)
        cell_value = cell.get(name)
        if group_value is not None and cell_value is not None and group_value != cell_value:
            raise ValueError(f"browser group/cell {name} identity mismatch")
        value = cell_value if cell_value is not None else group_value
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"browser summary is missing {name} identity")
        return value

    for summary in summaries:
        groups = summary.get("resolutions")
        if not isinstance(groups, Mapping):
            raise ValueError("browser summary has no resolutions object")
        for raw_resolution, raw_group in groups.items():
            resolution = str(raw_resolution)
            if resolution not in result.get("resolutions", {}):
                raise ValueError(f"browser summary resolution is absent from base: {resolution}")
            variants = raw_group.get("variants") if isinstance(raw_group, Mapping) else None
            if not isinstance(variants, Mapping):
                raise ValueError("browser summary has no variants object")
            for raw_code, raw_cell in variants.items():
                code = str(raw_code)
                key = (resolution, code)
                if key in overlaid:
                    raise ValueError(f"duplicate browser summary cell {resolution}/{code}")
                overlaid.add(key)
                base_cell = result["resolutions"][resolution].get("variants", {}).get(code)
                if not isinstance(base_cell, Mapping) or base_cell.get("status") != "ok":
                    raise ValueError(f"base benchmark cell is not measured: {resolution}/{code}")
                if not isinstance(raw_cell, Mapping) or raw_cell.get("status") != "ok":
                    raise ValueError(f"browser summary cell is not measured: {resolution}/{code}")
                mask = raw_cell.get("mask")
                if not isinstance(mask, Mapping):
                    raise ValueError("browser summary has no mask fingerprint")
                summary_audio_sha256 = str(raw_cell.get("audio_sha256") or "").lower()
                if artifact_root is not None:
                    artifact_audio_sha256 = _audio_sha256_for_run_ids(
                        artifact_root,
                        [
                            *(raw_cell.get("warmup_run_ids") or ()),
                            *(raw_cell.get("run_ids") or ()),
                        ],
                    )
                    if summary_audio_sha256 and summary_audio_sha256 != artifact_audio_sha256:
                        raise ValueError(
                            f"browser summary/audio artifact fingerprint mismatch for "
                            f"{resolution}/{code}"
                        )
                    summary_audio_sha256 = artifact_audio_sha256
                actual_audio_sha256 = _validated_audio_sha256(
                    summary_audio_sha256,
                    source=f"browser summary {resolution}/{code}",
                )
                actual_fingerprint = (
                    str(mask.get("avatar_id") or ""),
                    int(mask.get("revision")),
                    str(raw_cell.get("prompt") or ""),
                    int(raw_cell.get("seed")),
                    actual_audio_sha256,
                )
                if actual_fingerprint != expected_fingerprint:
                    raise ValueError(
                        f"browser/base configuration fingerprint mismatch for {resolution}/{code}"
                    )
                first_frame_audio_mode = str(
                    declared_identity(
                        raw_group, raw_cell, "first_frame_audio_mode"
                    )
                )
                browser_audio_mode = str(
                    declared_identity(raw_group, raw_cell, "browser_audio_mode")
                )
                if first_frame_audio_mode != FORMAL_FIRST_FRAME_AUDIO_MODE:
                    raise ValueError(
                        "formal browser overlay requires "
                        f"first_frame_audio_mode={FORMAL_FIRST_FRAME_AUDIO_MODE}"
                    )
                if browser_audio_mode != FORMAL_BROWSER_AUDIO_MODE:
                    raise ValueError(
                        "formal browser overlay requires "
                        f"browser_audio_mode={FORMAL_BROWSER_AUDIO_MODE}"
                    )
                sample_id = str(
                    declared_identity(raw_group, raw_cell, "sample_id")
                )
                benchmark_key = str(
                    declared_identity(raw_group, raw_cell, "benchmark_key")
                )
                kv_active_range = declared_identity(
                    raw_group, raw_cell, "kv_active_range"
                )
                if not isinstance(kv_active_range, bool):
                    raise ValueError("browser kv_active_range identity must be boolean")
                expected_sample_id = (
                    f"{actual_fingerprint[0]}:{actual_audio_sha256[:16]}"
                )
                if sample_id != expected_sample_id:
                    raise ValueError(
                        "browser sample_id does not match avatar/audio fingerprint"
                    )
                expected_benchmark_key = (
                    f"{code}:{first_frame_audio_mode}:{browser_audio_mode}:"
                    f"kv_active_range={str(kv_active_range).lower()}"
                )
                if benchmark_key != expected_benchmark_key:
                    raise ValueError(
                        "browser benchmark_key does not match formal mode identity"
                    )
                browser_metric = (raw_cell.get("metrics") or {}).get("browser_ttff")
                if not isinstance(browser_metric, Mapping) or browser_metric.get("status") != "ok":
                    raise ValueError("browser summary has no verified browser_ttff metric")
                samples = browser_metric.get("samples")
                summary_payload = browser_metric.get("summary")
                if (
                    not isinstance(samples, list)
                    or len(samples) != MEASURED_RUNS
                    or not isinstance(summary_payload, Mapping)
                    or summary_payload.get("count") != MEASURED_RUNS
                ):
                    raise ValueError("browser summary must contain exactly 20 measured samples")
                preserved_run_ids = list(base_cell.get("run_ids") or ())
                base_cell["metrics"]["browser_ttff"] = copy.deepcopy(browser_metric)
                base_cell["latency_status"] = raw_cell.get("latency_status", "N/A")
                for name, value in (
                    ("sample_id", sample_id),
                    ("sample_label", raw_cell.get("sample_label") or raw_group.get("sample_label")),
                    ("audio_sha256", actual_audio_sha256),
                    ("first_frame_audio_mode", first_frame_audio_mode),
                    ("browser_audio_mode", browser_audio_mode),
                    ("kv_active_range", kv_active_range),
                    ("benchmark_key", benchmark_key),
                    ("seed", int(raw_cell.get("seed"))),
                    ("prompt", str(raw_cell.get("prompt") or "")),
                    ("mask", copy.deepcopy(mask)),
                ):
                    if value is not None:
                        base_cell[name] = value
                base_cell["browser_benchmark"] = {
                    "warmup_run_ids": list(raw_cell.get("warmup_run_ids") or ()),
                    "measured_run_ids": list(raw_cell.get("run_ids") or ()),
                    "client_id": raw_cell.get("browser_benchmark_client_id"),
                }
                base_cell["run_ids"] = preserved_run_ids
        # Winner must be derived after every overlay, never copied from a client.
    for group in result.get("resolutions", {}).values():
        winner = select_winner(group.get("variants", {}))
        group["winner"] = winner if winner is not None else "N/A"
    result["browser_summaries_overlaid"] = len(overlaid)
    return result


def _load_browser_batch_run(
    artifact_root: Path,
    run_id: str,
    *,
    expected_phase: str,
    expected_index: int,
) -> dict[str, Any]:
    directory = _artifact_run_directory(artifact_root, run_id)
    status = _read_json_object(directory / "status.json")
    if status.get("status") != "completed" or str(status.get("run_id")) != run_id:
        raise ValueError(f"run is not a completed artifact: {run_id}")
    config = _read_json_object(directory / "config.json")
    metrics = _read_json_object(directory / "metrics.json")
    if str(config.get("run_id")) != run_id or str(metrics.get("run_id")) != run_id:
        raise ValueError(f"run id mismatch in persisted artifacts: {run_id}")

    browser_batch = config.get("browser_benchmark")
    if not isinstance(browser_batch, Mapping):
        raise ValueError(f"run is not marked as a browser benchmark: {run_id}")
    if (
        browser_batch.get("phase") != expected_phase
        or browser_batch.get("index") != expected_index
    ):
        raise ValueError(f"browser phase/index mismatch in run: {run_id}")
    client_id = str(browser_batch.get("client_id") or "")
    if not client_id:
        raise ValueError(f"browser client id is missing in run: {run_id}")

    resolution = config.get("resolution")
    if not isinstance(resolution, list) or len(resolution) != 2:
        raise ValueError(f"run has invalid resolution: {run_id}")
    normalized_resolution = tuple(int(value) for value in resolution)
    variant = _config_variant_code(config)
    if str(metrics.get("variant_code") or "").upper() != variant:
        raise ValueError(f"metrics variant disagrees with config: {run_id}")
    if tuple(int(value) for value in metrics.get("resolution", ())) != normalized_resolution:
        raise ValueError(f"metrics resolution disagrees with config: {run_id}")

    mask = config.get("mask_revision")
    if not isinstance(mask, Mapping):
        raise ValueError(f"run has no mask revision snapshot: {run_id}")
    mask_identity = (
        str(mask.get("avatar_id") or ""),
        int(mask.get("revision")),
        str(mask.get("image_sha256") or ""),
        str(mask.get("model_revision") or ""),
    )
    if not all((mask_identity[0], mask_identity[2], mask_identity[3])):
        raise ValueError(f"run has an incomplete mask fingerprint: {run_id}")

    browser_ttff = _persisted_browser_ttff(directory, metrics)
    first_frame_audio_mode = str(config.get("first_frame_audio_mode") or "")
    browser_audio_mode = str(config.get("browser_audio_mode") or "")
    kv_active_range = config.get("kv_active_range")
    if first_frame_audio_mode != FORMAL_FIRST_FRAME_AUDIO_MODE:
        raise ValueError(f"run has invalid first_frame_audio_mode: {run_id}")
    if browser_audio_mode != FORMAL_BROWSER_AUDIO_MODE:
        raise ValueError(f"run has invalid browser_audio_mode: {run_id}")
    if not isinstance(kv_active_range, bool):
        raise ValueError(f"run has invalid kv_active_range identity: {run_id}")
    benchmark_key = (
        f"{variant}:{first_frame_audio_mode}:{browser_audio_mode}:"
        f"kv_active_range={str(kv_active_range).lower()}"
    )
    return {
        "run_id": run_id,
        "phase": expected_phase,
        "index": expected_index,
        "variant": variant,
        "resolution": normalized_resolution,
        "seed": int(config["seed"]),
        "prompt": str(config.get("prompt") or ""),
        "mask": mask_identity,
        "client_id": client_id,
        "audio_sha256": file_sha256(directory / "input_audio.wav"),
        "browser_ttff_ms": browser_ttff,
        "first_frame_audio_mode": first_frame_audio_mode,
        "browser_audio_mode": browser_audio_mode,
        "kv_active_range": kv_active_range,
        "benchmark_key": benchmark_key,
        "metrics": metrics,
    }


def aggregate_browser_batch_artifacts(
    summaries: Sequence[Mapping[str, Any]], artifact_root: str | Path
) -> dict[str, Any]:
    """Build server and Canvas metrics from already-executed UI 2+20 batches.

    The browser summary supplies the ordered run IDs, but all values and the
    configuration fingerprint are re-read from immutable run artifacts.  This
    makes the UI batch reusable for reporting instead of running another 2+20
    server-only matrix for the same cell.
    """

    if not summaries:
        raise ValueError("at least one browser benchmark summary is required")
    root = Path(artifact_root).resolve()
    canonical_protocol = {
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "steady_chunks": STEADY_CHUNKS,
        "ttff_target_ms": TTFF_TARGET_MS,
        "resolution_aggregation": "forbidden",
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": canonical_protocol,
        "configuration": None,
        "resolutions": {},
        "source": "persisted_browser_batch_run_artifacts",
        "browser_summaries_aggregated": len(summaries),
    }
    seen_cells: set[tuple[str, str]] = set()
    seen_run_ids: set[str] = set()

    for summary in summaries:
        protocol = summary.get("protocol")
        if not isinstance(protocol, Mapping) or any(
            protocol.get(name) != value for name, value in canonical_protocol.items()
        ):
            raise ValueError("browser summary does not use the canonical protocol")
        groups = summary.get("resolutions")
        if not isinstance(groups, Mapping):
            raise ValueError("browser summary has no resolutions object")
        for raw_resolution_key, raw_group in groups.items():
            resolution_key_text = str(raw_resolution_key)
            variants = raw_group.get("variants") if isinstance(raw_group, Mapping) else None
            if not isinstance(variants, Mapping):
                raise ValueError("browser summary has no variants object")
            for raw_variant, raw_cell in variants.items():
                variant = str(raw_variant).upper()
                cell_key = (resolution_key_text, variant)
                if cell_key in seen_cells:
                    raise ValueError(
                        f"duplicate browser benchmark cell {resolution_key_text}/{variant}"
                    )
                seen_cells.add(cell_key)
                if variant not in VARIANTS:
                    raise ValueError(f"browser summary has unknown variant: {variant}")
                if not isinstance(raw_cell, Mapping) or raw_cell.get("status") != "ok":
                    raise ValueError(
                        f"browser summary cell is not measured: {resolution_key_text}/{variant}"
                    )
                warmup_ids = [str(value) for value in raw_cell.get("warmup_run_ids") or ()]
                measured_ids = [str(value) for value in raw_cell.get("run_ids") or ()]
                if len(warmup_ids) != WARMUP_RUNS or len(measured_ids) != MEASURED_RUNS:
                    raise ValueError("browser summary must reference exactly 2+20 run artifacts")
                ordered = [
                    *((run_id, "warmup", index) for index, run_id in enumerate(warmup_ids)),
                    *((run_id, "measured", index) for index, run_id in enumerate(measured_ids)),
                ]
                if any(run_id in seen_run_ids for run_id, _, _ in ordered):
                    raise ValueError("browser summaries reuse a run id across cells")
                seen_run_ids.update(run_id for run_id, _, _ in ordered)
                runs = [
                    _load_browser_batch_run(
                        root,
                        run_id,
                        expected_phase=phase,
                        expected_index=index,
                    )
                    for run_id, phase, index in ordered
                ]
                identity = {
                    (
                        run["variant"],
                        run["resolution"],
                        run["seed"],
                        run["prompt"],
                        run["mask"],
                        run["client_id"],
                        run["audio_sha256"],
                        run["first_frame_audio_mode"],
                        run["browser_audio_mode"],
                        run["kv_active_range"],
                        run["benchmark_key"],
                    )
                    for run in runs
                }
                if len(identity) != 1:
                    raise ValueError("all 22 browser batch runs must share one configuration")
                (
                    artifact_variant,
                    artifact_resolution,
                    seed,
                    prompt,
                    mask,
                    client_id,
                    audio_sha256,
                    first_frame_audio_mode,
                    browser_audio_mode,
                    kv_active_range,
                    benchmark_key,
                ) = next(iter(identity))
                if artifact_variant != variant or resolution_key(artifact_resolution) != resolution_key_text:
                    raise ValueError("browser summary cell disagrees with run variant/resolution")
                if str(raw_cell.get("browser_benchmark_client_id") or "") != client_id:
                    raise ValueError("browser summary client id disagrees with run artifacts")
                sample_id = f"{mask[0]}:{audio_sha256[:16]}"

                def summary_identity(name: str, expected: Any) -> None:
                    group_value = raw_group.get(name)
                    cell_value = raw_cell.get(name)
                    if (
                        group_value is not None
                        and cell_value is not None
                        and group_value != cell_value
                    ):
                        raise ValueError(f"browser group/cell {name} identity mismatch")
                    declared = cell_value if cell_value is not None else group_value
                    if declared != expected:
                        raise ValueError(
                            f"browser summary {name} disagrees with run artifacts"
                        )

                for identity_name, identity_value in (
                    ("sample_id", sample_id),
                    ("first_frame_audio_mode", first_frame_audio_mode),
                    ("browser_audio_mode", browser_audio_mode),
                    ("kv_active_range", kv_active_range),
                    ("benchmark_key", benchmark_key),
                ):
                    summary_identity(identity_name, identity_value)
                raw_mask = raw_cell.get("mask")
                if not isinstance(raw_mask, Mapping) or (
                    str(raw_mask.get("avatar_id") or ""),
                    int(raw_mask.get("revision")),
                    str(raw_mask.get("image_sha256") or ""),
                    str(raw_mask.get("model_revision") or ""),
                ) != mask:
                    raise ValueError("browser summary mask disagrees with run artifacts")

                declared_metric = (raw_cell.get("metrics") or {}).get("browser_ttff")
                declared_samples = (
                    declared_metric.get("samples") if isinstance(declared_metric, Mapping) else None
                )
                measured_runs = runs[WARMUP_RUNS:]
                artifact_samples = [float(run["browser_ttff_ms"]) for run in measured_runs]
                if (
                    not isinstance(declared_samples, list)
                    or len(declared_samples) != MEASURED_RUNS
                    or any(
                        not math.isclose(float(expected), actual, rel_tol=0.0, abs_tol=1e-6)
                        for expected, actual in zip(declared_samples, artifact_samples)
                    )
                ):
                    raise ValueError("browser summary TTFF samples disagree with run artifacts")

                configuration = {
                    "avatar_id": mask[0],
                    "mask_revision": mask[1],
                    "prompt": prompt,
                    "seed": seed,
                    "audio_sha256": audio_sha256,
                }
                if result["configuration"] is None:
                    result["configuration"] = configuration
                elif result["configuration"] != configuration:
                    raise ValueError(
                        "browser cells have different configuration fingerprints"
                    )

                cell = _aggregate_measured_runs([run["metrics"] for run in measured_runs])
                if cell.get("status") != "ok":
                    raise ValueError("could not aggregate the 20 measured run metrics")
                cell["warmup_run_ids"] = warmup_ids
                cell["warmup_observations_discarded"] = [
                    _one_value_per_run(run["metrics"]) for run in runs[:WARMUP_RUNS]
                ]
                cell["browser_benchmark"] = {
                    "warmup_run_ids": warmup_ids,
                    "measured_run_ids": measured_ids,
                    "client_id": client_id,
                    "source": "persisted_run_artifacts",
                }
                cell["audio_sha256"] = audio_sha256
                cell["sample_id"] = sample_id
                cell["sample_label"] = raw_cell.get("sample_label") or raw_group.get(
                    "sample_label"
                )
                cell["first_frame_audio_mode"] = first_frame_audio_mode
                cell["browser_audio_mode"] = browser_audio_mode
                cell["kv_active_range"] = kv_active_range
                cell["benchmark_key"] = benchmark_key
                cell["seed"] = seed
                cell["prompt"] = prompt
                cell["mask"] = {
                    "avatar_id": mask[0],
                    "revision": mask[1],
                    "image_sha256": mask[2],
                    "model_revision": mask[3],
                }
                cell["quality_status"] = raw_cell.get("quality_status", "pending")

                group = result["resolutions"].setdefault(
                    resolution_key_text,
                    {
                        "resolution": list(artifact_resolution),
                        "variants": {},
                        "winner": "N/A",
                        "steady": not_available(
                            "browser 2+20 batch does not contain the 30-chunk steady protocol"
                        ),
                    },
                )
                if group["resolution"] != list(artifact_resolution):
                    raise ValueError("resolution metadata disagrees across browser summaries")
                group["variants"][variant] = cell

    if result["configuration"] is None or not result["resolutions"]:
        raise ValueError("browser summaries contained no measured cells")
    inferred_cohorts = set()
    for resolution, group in result["resolutions"].items():
        cohort = _variant_cohort(tuple(group["variants"]))
        inferred_cohorts.add(cohort)
        provenance = (
            _validate_required_cohort_provenance(group["variants"], cohort)
            if cohort in {"followup", "transition", "transition-v2", "transition-v3"}
            else _validate_uniform_cell_provenance(
                group["variants"], scope=f"browser artifact cohort {resolution}"
            )
        )
        group["cohort"] = cohort
        group["cohort_provenance"] = provenance
        winner = select_winner(group["variants"])
        group["winner"] = winner if winner is not None else "N/A"
    result["cohort"] = (
        next(iter(inferred_cohorts)) if len(inferred_cohorts) == 1 else "partial"
    )
    return result


def validate_common_payload(payload: Mapping[str, Any]) -> None:
    required = ("avatar_id", "mask_revision", "audio_path", "prompt", "seed")
    missing = [name for name in required if name not in payload]
    if missing:
        raise ValueError(f"request JSON is missing required fields: {missing}")
    if not isinstance(payload["avatar_id"], str) or not payload["avatar_id"].strip():
        raise ValueError("avatar_id must be a non-empty string")
    if isinstance(payload["mask_revision"], bool) or int(payload["mask_revision"]) < 0:
        raise ValueError("mask_revision must be a non-negative integer")
    audio_path = payload["audio_path"]
    if not isinstance(audio_path, str) or not Path(audio_path).is_file():
        raise ValueError("audio_path must name a local readable file")
    if not isinstance(payload["prompt"], str) or not payload["prompt"].strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(payload["seed"], bool):
        raise ValueError("seed must be an integer")
    int(payload["seed"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"experiment API URL (online default: {DEFAULT_BASE_URL})",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--request-json",
        type=Path,
        help="JSON payload shared by every run (avatar/audio/prompt/seed/mask revision)",
    )
    input_group.add_argument(
        "--from-browser-summary",
        nargs="+",
        type=Path,
        metavar="SUMMARY",
        help=(
            "aggregate server and Canvas metrics offline from verified UI browser "
            "batch summaries and their persisted run artifacts"
        ),
    )
    parser.add_argument(
        "--merge-browser-summary",
        nargs="+",
        type=Path,
        metavar="SUMMARY",
        help="overlay server-verified Canvas summaries onto merged server metrics",
    )
    input_group.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        metavar="MATRIX",
        help="merge disjoint per-worker matrices without running inference",
    )
    parser.add_argument(
        "--resolution",
        action="append",
        type=parse_resolution,
        dest="resolutions",
        help="worker WIDTHxHEIGHT; defaults to the resolution reported by /api/health",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        choices=list(VARIANTS),
        help="defaults to variants compatible with the worker world size",
    )
    parser.add_argument(
        "--cohort",
        choices=tuple(BENCHMARK_COHORTS),
        help=(
            "explicit benchmark cohort; followup requires paired controls "
            "A/B/D/E/F/G plus J-N; transition independently reruns A/F/K/N plus O; "
            "cannot be combined with --variants"
        ),
    )
    parser.add_argument("--winner", choices=list(VARIANTS))
    parser.add_argument(
        "--steady-only",
        action="store_true",
        help=(
            "with --request-json, run only A and the explicit --winner until each "
            "has at least 30 steady chunks; requires one --resolution and --base-url"
        ),
    )
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help=(
            "persisted experiment_runs root; required by --from-browser-summary "
            "and by browser-summary overlays that lack an embedded audio hash"
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark_matrix.json"))
    args = parser.parse_args(argv)

    if args.merge:
        if args.resolutions or args.variants or args.cohort or args.winner or args.steady_only:
            parser.error("--merge cannot be combined with run-selection options")
        matrices = [json.loads(path.read_text(encoding="utf-8")) for path in args.merge]
        matrix = merge_benchmark_matrices(matrices)
        if args.merge_browser_summary:
            if args.artifact_root is None:
                parser.error("--merge-browser-summary requires --artifact-root for audio verification")
            browser_summaries = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in args.merge_browser_summary
            ]
            matrix = overlay_browser_summaries(
                matrix, browser_summaries, artifact_root=args.artifact_root
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(args.output)
        return 0

    if args.from_browser_summary:
        if args.merge_browser_summary:
            parser.error("--from-browser-summary cannot be combined with --merge-browser-summary")
        if args.resolutions or args.variants or args.cohort or args.winner or args.steady_only:
            parser.error("offline browser aggregation cannot use run-selection options")
        if args.artifact_root is None:
            parser.error("--from-browser-summary requires --artifact-root")
        summaries = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in args.from_browser_summary
        ]
        matrix = aggregate_browser_batch_artifacts(summaries, args.artifact_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(args.output)
        return 0

    if args.merge_browser_summary:
        parser.error("--merge-browser-summary requires --merge")
    if args.artifact_root is not None:
        parser.error("--artifact-root is only used with offline/merge browser summaries")

    if args.steady_only:
        if args.base_url is None:
            parser.error("--steady-only requires an explicit --base-url")
        if args.winner is None:
            parser.error("--steady-only requires an explicit --winner")
        if args.winner not in WINNER_CANDIDATES:
            parser.error(
                f"--steady-only winner must be one of {' '.join(WINNER_CANDIDATES)}"
            )
        if args.variants is not None:
            parser.error("--steady-only does not accept --variants")
        if args.cohort is not None:
            parser.error("--steady-only does not accept --cohort")
        if args.resolutions is None or len(args.resolutions) != 1:
            parser.error("--steady-only requires exactly one --resolution")

    common_payload = json.loads(args.request_json.read_text(encoding="utf-8"))
    validate_common_payload(common_payload)
    client = HttpRunClient(args.base_url or DEFAULT_BASE_URL, timeout_seconds=args.timeout)
    health = client.health()
    try:
        engine_resolution = tuple(int(value) for value in health["engine_resolution"])
        engine_world_size = int(health["engine_world_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("/api/health omitted engine_resolution or engine_world_size") from exc
    if len(engine_resolution) != 2:
        raise RuntimeError("/api/health returned an invalid engine_resolution")
    resolutions = args.resolutions or [engine_resolution]
    if any(tuple(item) != engine_resolution for item in resolutions):
        parser.error(
            "every requested resolution must match the fixed worker resolution "
            f"{resolution_key(engine_resolution)}"
        )
    if len(resolutions) != 1:
        parser.error("one fixed-resolution worker can benchmark exactly one resolution per run")
    if args.steady_only:
        steady_variants = ("A", str(args.winner))
        incompatible = [
            code for code in steady_variants if VARIANTS[code].world_size != engine_world_size
        ]
        if incompatible:
            parser.error(
                f"worker world size {engine_world_size} cannot run steady variants {incompatible}"
            )
        matrix = run_steady_only_matrix(
            client,
            common_payload=common_payload,
            resolution=resolutions[0],
            winner=str(args.winner),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(args.output)
        return 0
    if args.variants is not None and args.cohort is not None:
        parser.error("--cohort cannot be combined with --variants")
    selected_cohort = args.cohort or "canonical"
    variants = args.variants or [
        code
        for code in BENCHMARK_COHORTS[selected_cohort]
        if VARIANTS[code].world_size == engine_world_size
    ]
    incompatible = [
        code for code in variants if VARIANTS[code].world_size != engine_world_size
    ]
    if incompatible:
        parser.error(
            f"worker world size {engine_world_size} cannot run variants {incompatible}"
        )
    if args.winner is not None and args.winner not in variants:
        parser.error("--winner must also be included in --variants")
    matrix = run_benchmark_matrix(
        client,
        common_payload=common_payload,
        variants=variants,
        resolutions=resolutions,
        forced_winner=args.winner,
        # Canonical R and A-I intentionally run on different worker sizes and
        # are merged later.  Follow-up and transition each form a complete
        # single-card cohort and can be enforced in one invocation.
        required_cohort=(
            args.cohort
            if args.cohort in {"followup", "transition", "transition-v2", "transition-v3"}
            else None
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
