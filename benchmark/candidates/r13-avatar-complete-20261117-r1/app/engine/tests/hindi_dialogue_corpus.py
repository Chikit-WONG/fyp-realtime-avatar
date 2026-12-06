"""Pinned Hindi dialogue corpus preparation and scoring helpers."""

from __future__ import annotations

import hashlib
import html
import json
import os
import time
import unicodedata
import urllib.request
import urllib.parse
import wave
from pathlib import Path

import numpy as np

CORPUS_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hindi-dialogue"
DEFAULT_MANIFEST = CORPUS_ROOT / "manifest.json"
DEFAULT_CORPUS_DIR = CORPUS_ROOT / "wav"
DEFAULT_CACHE_ROOT = Path("/data/cache/dh-engine/hindi-dialogue")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("unsupported Hindi corpus manifest schema")
    ids = [case.get("id") for case in data.get("cases", [])]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Hindi corpus cases must have unique IDs")
    return data


def normalize_text(text: str) -> str:
    """Normalize Hindi/code-mixed text for character error and keyword checks."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character for character in text
        if character.isalnum() or unicodedata.category(character).startswith("M")
    )


def edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_character in enumerate(left, 1):
        current = [row]
        for column, right_character in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_character != right_character),
            ))
        previous = current
    return previous[-1]


def character_error_rate(expected: str, actual: str) -> float:
    expected_normalized = normalize_text(expected)
    actual_normalized = normalize_text(actual)
    if not expected_normalized:
        return 0.0 if not actual_normalized else 1.0
    return edit_distance(expected_normalized, actual_normalized) / len(expected_normalized)


def keyword_recall(keywords: list[str], actual: str) -> float:
    if not keywords:
        return 1.0
    actual_normalized = normalize_text(actual)
    found = sum(normalize_text(keyword) in actual_normalized for keyword in keywords)
    return found / len(keywords)


def lattice_word_error_rate(lattice: list[list[str]], actual: str) -> float:
    """Minimum token error across a Monsoon orthographic-variant lattice."""
    actual_tokens = [normalize_text(token) for token in actual.split() if normalize_text(token)]
    rows = {tuple(range(len(actual_tokens) + 1))}
    for alternatives in lattice:
        next_rows = set()
        for previous in rows:
            for alternative in alternatives:
                row = list(previous)
                expected_tokens = [
                    normalize_text(token) for token in alternative.split() if normalize_text(token)
                ] or [""]
                for expected in expected_tokens:
                    current = [row[0] + 1]
                    for column, observed in enumerate(actual_tokens, 1):
                        current.append(min(
                            current[-1] + 1,
                            row[column] + 1,
                            row[column - 1] + (expected != observed),
                        ))
                    row = current
                next_rows.add(tuple(row))
        # Variant lists are small, but bound pathological future manifests.
        rows = set(sorted(next_rows, key=lambda item: (item[-1], min(item)))[:2048])
    return min(row[-1] for row in rows) / max(1, len(lattice))


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "dh-engine-hindi-corpus/1"})
    error: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            temporary.replace(destination)
            return
        except Exception as exc:  # noqa: BLE001 - retry network/TLS failures uniformly
            error = exc
            temporary.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {url}") from error


def _fetch_json(url: str) -> dict:
    error: Exception | None = None
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dh-engine-hindi-corpus/1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001 - retry network/TLS failures uniformly
            error = exc
            if attempt < 4:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to read {url}") from error


def ensure_source_file(
    source: dict,
    key: str,
    expected_hash: str,
    source_root: Path,
    endpoint: str,
) -> Path:
    relative = Path(str(source[key]))
    destination = source_root / relative
    if not destination.is_file() or sha256(destination) != expected_hash:
        revision = source["revision"]
        repository = source["repository"]
        url = f"{endpoint.rstrip('/')}/datasets/{repository}/resolve/{revision}/{relative.as_posix()}?download=true"
        _download(url, destination)
    actual = sha256(destination)
    if actual != expected_hash:
        raise ValueError(f"source hash mismatch for {relative}: {actual}")
    return destination


def read_metadata(path: Path, audio_path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        item = json.loads(line)
        if item.get("audio_file") == audio_path and item.get("language") == "Hindi":
            rows[item["segment_id"]] = item
    return rows


def derive_wav(source_path: Path, destination: Path, start: float, end: float, rate: int) -> None:
    if end <= start:
        raise ValueError(f"invalid segment range {start}..{end}")
    with wave.open(str(source_path), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("source audio must be signed 16-bit PCM")
        source_rate = source.getframerate()
        channels = source.getnchannels()
        source.setpos(max(0, round(start * source_rate)))
        frames = source.readframes(round((end - start) * source_rate))
    samples = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).astype(np.int32).mean(axis=1).astype(np.int16)
    if source_rate != rate:
        size = max(1, round(len(samples) * rate / source_rate))
        source_x = np.arange(len(samples), dtype=np.float64)
        target_x = np.arange(size, dtype=np.float64) * source_rate / rate
        samples = np.interp(target_x, source_x, samples).astype("<i2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.astype("<i2", copy=False).tobytes())


def derive_media(source_path: Path, destination: Path, start: float, end: float, rate: int) -> None:
    """Decode a compressed source with PyAV, then cut it on the normalized clock."""
    try:
        import av
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyAV is required to prepare compressed corpus audio") from exc
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    blocks: list[np.ndarray] = []
    with av.open(str(source_path)) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for output in resampler.resample(frame):
                blocks.append(output.to_ndarray().reshape(-1).astype("<i2", copy=False))
        for output in resampler.resample(None):
            blocks.append(output.to_ndarray().reshape(-1).astype("<i2", copy=False))
    samples = np.concatenate(blocks) if blocks else np.empty(0, dtype="<i2")
    segment = samples[round(start * rate):round(end * rate)]
    if not len(segment):
        raise ValueError(f"empty decoded segment {start}..{end} from {source_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(segment.astype("<i2", copy=False).tobytes())


def derive_audio(source_path: Path, destination: Path, start: float, end: float, rate: int) -> None:
    if source_path.suffix.lower() == ".wav":
        derive_wav(source_path, destination, start, end, rate)
    else:
        derive_media(source_path, destination, start, end, rate)


def _datasets_server_file(source: dict, file: dict, destination: Path) -> Path:
    metadata_path = destination.with_suffix(destination.suffix + ".metadata.json")
    transcript_path = destination.with_suffix(destination.suffix + ".transcript.json")
    metadata_ok = (
        file.get("metadata_sha256") and metadata_path.is_file()
        and sha256(metadata_path) == file["metadata_sha256"]
    ) or (
        file.get("transcript_sha256") and transcript_path.is_file()
        and sha256(transcript_path) == file["transcript_sha256"]
    )
    if destination.is_file() and sha256(destination) == file["sha256"] and metadata_ok:
        return destination
    query = urllib.parse.urlencode({
        "dataset": source["repository"], "config": source.get("config", "default"),
        "split": source.get("split", "train"), "offset": file["row"], "length": 1,
    })
    payload = _fetch_json(f"https://datasets-server.huggingface.co/rows?{query}")
    row = payload["rows"][0]["row"]
    row_key = source.get("row_key", "file_name")
    expected_row_value = file.get("row_value", file["path"])
    if str(row.get(row_key)) != str(expected_row_value):
        raise ValueError(f"dataset row changed: expected {expected_row_value}, got {row.get(row_key)}")
    if file.get("transcript_sha256"):
        transcript = str(row.get("transcript_json") or "")
        transcript_hash = hashlib.sha256(transcript.encode()).hexdigest()
        if transcript_hash != file["transcript_sha256"]:
            raise ValueError(f"transcript changed for {file['path']}: {transcript_hash}")
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript)
    if file.get("metadata_sha256"):
        fields = source["metadata_fields"]
        metadata = {field: row.get(field) for field in fields}
        encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        actual_metadata_hash = hashlib.sha256(encoded.encode()).hexdigest()
        if actual_metadata_hash != file["metadata_sha256"]:
            raise ValueError(f"metadata changed for {file['path']}: {actual_metadata_hash}")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(encoded)
    expected_gender = file.get("gender")
    if expected_gender and row.get("gender") != expected_gender:
        raise ValueError(f"gender changed for {file['path']}: {row.get('gender')}")
    audio_url = row["audio"][0]["src"]
    if f"/{source['revision']}/" not in audio_url:
        raise ValueError(f"datasets-server returned a different revision for {file['path']}")
    _download(audio_url, destination)
    if sha256(destination) != file["sha256"]:
        raise ValueError(f"source hash mismatch for {file['path']}")
    return destination


def prepare_sources(manifest: dict, corpus_root: Path, endpoint: str) -> dict[str, Path]:
    """Prepare either the legacy single source or a multi-source lifestyle set."""
    if "sources" not in manifest:
        source = manifest["source"]
        source_root = corpus_root / "source"
        return {
            source["audio_path"]: ensure_source_file(
                source, "audio_path", source["audio_sha256"], source_root, endpoint,
            )
        }
    prepared: dict[str, Path] = {}
    for source in manifest["sources"]:
        root = corpus_root / "source" / source["id"]
        if source["kind"] == "datasets-server":
            for file in source["files"]:
                prepared[f"{source['id']}:{file['path']}"] = _datasets_server_file(
                    source, file, root / file["path"],
                )
        elif source["kind"] == "direct":
            descriptor = {
                "repository": source["repository"], "revision": source["revision"],
            }
            for file in source["files"]:
                descriptor["path"] = file["path"]
                prepared[f"{source['id']}:{file['path']}"] = ensure_source_file(
                    descriptor, "path", file["sha256"], root, endpoint,
                )
        else:
            raise ValueError(f"unsupported corpus source kind: {source['kind']}")
    return prepared


def prepare_corpus(manifest_path: Path, cache_root: Path, endpoint: str) -> Path:
    manifest = load_manifest(manifest_path)
    corpus_root = cache_root / manifest["corpus_id"]
    sources = prepare_sources(manifest, corpus_root, endpoint)
    metadata = None
    if "source" in manifest:
        source = manifest["source"]
        source_root = corpus_root / "source"
        metadata_path = ensure_source_file(
            source, "metadata_path", source["metadata_sha256"], source_root, endpoint,
        )
        metadata = read_metadata(metadata_path, source["audio_path"])
    rate = int(manifest["transform"]["sample_rate"])
    for case in manifest["cases"]:
        if metadata is not None:
            source_row = metadata.get(case["segment_id"])
            if source_row is None:
                raise ValueError(f"missing source metadata for {case['segment_id']}")
            for key in ("start_seconds", "end_seconds"):
                if float(source_row[key]) != float(case[key]):
                    raise ValueError(f"{case['segment_id']} {key} changed upstream")
            if source_row["transcript"] != case["text"]:
                raise ValueError(f"{case['segment_id']} transcript changed upstream")
            audio = sources[manifest["source"]["audio_path"]]
        else:
            audio = sources[f"{case['source_id']}:{case['source_audio_path']}"]
        output = corpus_root / "wav" / f"{case['id']}.wav"
        expected = case.get("wav_sha256")
        if not (expected and output.is_file() and sha256(output) == expected):
            derive_audio(audio, output, float(case["start_seconds"]), float(case["end_seconds"]), rate)
        actual = sha256(output)
        if expected and actual != expected:
            raise ValueError(f"derived hash mismatch for {case['id']}: {actual}")
    write_preview(manifest, corpus_root)
    return corpus_root


def default_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


def write_preview(manifest: dict, corpus_root: Path) -> Path:
    """Write a dependency-free browser index for the prepared text/audio pairs."""
    sources = manifest.get("sources") or [{"id": "source", **manifest["source"]}]
    source_links = []
    for source in sources:
        repository, revision = source["repository"], source["revision"]
        source_links.append(
            f'<li><a href="https://huggingface.co/datasets/{repository}/tree/{revision}">{html.escape(repository)}</a> '
            f'· revision <code>{revision}</code> · {html.escape(source.get("license", manifest["license"]))}</li>'
        )
    cards = []
    for case in manifest["cases"]:
        tags = " ".join(f"<span>{html.escape(tag)}</span>" for tag in case["tags"])
        voice = (
            f"source gender={case['speaker_gender']}"
            if case.get("speaker_gender") else
            f"perceived voice={case.get('perceived_voice', 'unknown')} ({case.get('voice_review', 'unreviewed')})"
        )
        speaker = case.get("speaker_role") or f"speaker {case.get('speaker_id', 'unknown')}"
        timing = (
            f"{case['start_seconds']:.1f}–{case['end_seconds']:.1f}s"
            if "start_seconds" in case and "end_seconds" in case
            else f"{case.get('duration_seconds', 0):.1f}s"
        )
        cards.append(f"""
        <article>
          <header><strong>{html.escape(case['id'])}</strong><small>{html.escape(case.get('source_id', 'source'))}/{html.escape(case.get('source_audio_path', case['segment_id']))} · {html.escape(case['segment_id'])} · {html.escape(str(speaker))} · {html.escape(voice)} · {html.escape(timing)}</small></header>
          <p lang="hi">{html.escape(case['text'])}</p>
          <p lang="zh-CN">{html.escape(case.get('text_zh', ''))}</p>
          <audio controls preload="metadata" src="wav/{html.escape(case['id'])}.wav"></audio>
          <div class="tags">{tags}</div>
        </article>""")
    excluded = "".join(
        f"<li><code>{html.escape(segment)}</code>：{html.escape(reason)}</li>"
        for segment, reason in manifest.get("excluded_segments", {}).items()
    )
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>印地语对话回归语料预览</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
    body {{ max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; line-height: 1.55; }}
    .source, article {{ border: 1px solid #8885; border-radius: 12px; padding: 16px; margin: 16px 0; }}
    article header {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; }}
    article p {{ font-size: 1.15rem; }}
    audio {{ width: 100%; }}
    .tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }}
    .tags span {{ border: 1px solid #8886; border-radius: 999px; padding: 2px 8px; font-size: .8rem; }}
    small {{ opacity: .7; }}
  </style>
</head>
<body>
  <h1>印地语对话回归语料预览</h1>
  <section class="source">
    <h2>数据来源与许可</h2>
    <p>归属：{html.escape(manifest['attribution'])}；集合许可证：<strong>{html.escape(manifest['license'])}</strong></p>
    <ul>{''.join(source_links)}</ul>
    <p><strong>说话人说明：</strong>{html.escape(manifest.get('speaker_note', 'Use source speaker labels.'))}</p>
    <p>本页音频由固定源文件按 manifest 切片、降混并转换为 16 kHz 单声道 PCM；Git 不分发第三方音频。</p>
  </section>
  <h2>固定文字 + 语音（{len(manifest['cases'])} 条）</h2>
  {''.join(cards)}
  <h2>排除项</h2><ul>{excluded}</ul>
</body>
</html>
"""
    destination = corpus_root / "index.html"
    destination.write_text(document)
    return destination


def select_cases(manifest: dict, suite: str, selected: set[str] | None = None) -> list[dict]:
    cases = manifest["cases"]
    if selected:
        unknown = selected - {case["id"] for case in cases}
        if unknown:
            raise ValueError("unknown corpus cases: " + ", ".join(sorted(unknown)))
        return [case for case in cases if case["id"] in selected]
    if suite == "smoke":
        return [case for case in cases if "smoke" in case["tags"]]
    if suite == "full":
        return list(cases)
    raise ValueError(f"unknown suite: {suite}")


def compare_reports(
    baseline: dict,
    candidate: dict,
    *,
    cer_delta: float = 0.10,
    recall_delta: float = 0.25,
    latency_delta_ms: float = 750.0,
    gap_delta_ms: float = 500.0,
) -> dict:
    """Report regressions while allowing already-known baseline failures."""
    baseline_cases = {result["id"]: result for result in baseline.get("results", [])}
    candidate_cases = {result["id"]: result for result in candidate.get("results", [])}
    regressions: list[dict] = []
    protected_checks = (
        "no_errors", "one_turn", "not_cut_off", "host_replied",
        "first_audio", "first_video", "audio_continuity", "video_received",
    )
    for case_id, earlier in baseline_cases.items():
        current = candidate_cases.get(case_id)
        if current is None:
            regressions.append({"id": case_id, "metric": "case", "reason": "missing"})
            continue
        for check in protected_checks:
            if earlier.get("checks", {}).get(check) is True and current.get("checks", {}).get(check) is not True:
                regressions.append({"id": case_id, "metric": check, "before": True, "after": False})
        earlier_error = earlier.get("asr_error_rate", earlier["cer"])
        current_error = current.get("asr_error_rate", current["cer"])
        if current_error > earlier_error + cer_delta:
            regressions.append({"id": case_id, "metric": "asr_error_rate", "before": earlier_error, "after": current_error})
        if current["keyword_recall"] < earlier["keyword_recall"] - recall_delta:
            regressions.append({"id": case_id, "metric": "keyword_recall", "before": earlier["keyword_recall"], "after": current["keyword_recall"]})
        for metric, allowance in (
            ("client_audio_ms", latency_delta_ms),
            ("client_video_ms", latency_delta_ms),
            ("client_max_gap_ms", gap_delta_ms),
        ):
            before = earlier.get(metric)
            after = current.get(metric)
            if isinstance(before, (int, float)) and isinstance(after, (int, float)) and after > before + allowance:
                regressions.append({"id": case_id, "metric": metric, "before": before, "after": after})
    return {
        "passed": not regressions,
        "baseline_engine_version": baseline.get("runtime", {}).get("engine_version"),
        "regressions": regressions,
    }
