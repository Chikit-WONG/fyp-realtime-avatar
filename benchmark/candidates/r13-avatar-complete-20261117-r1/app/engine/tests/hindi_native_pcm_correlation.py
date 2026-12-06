"""Locate engine PCM content in a Native browser receiver capture.

This measures content alignment inside the receiver track. It cannot verify
speaker output, displayed video, or sender-to-receiver latency across clocks.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np


MATCH_RATE = 8_000
MIN_OVERLAP_SEC = 0.5
WINDOW_SEC = 1.0
MIN_WINDOW_CORRELATION = 0.65
MAX_ORIGIN_SPREAD_MS = 40.0


def _decode(pcm: str, samples: int) -> np.ndarray:
    values = np.frombuffer(base64.b64decode(pcm), dtype="<i2")
    if len(values) != samples:
        raise ValueError("PCM block sample count mismatch")
    return values.astype(np.float64) / 32768.0


def _source_samples(capture: dict) -> np.ndarray:
    blocks = capture.get("blocks", [])
    if not blocks:
        raise ValueError("source PCM blocks missing")
    first = blocks[0]["rtp_pts"]
    end = max(block["rtp_pts"] - first + block["content_end_sample"]
              - block["content_start_sample"] for block in blocks)
    samples = np.zeros(end, dtype=np.float64)
    for block in blocks:
        start = block["rtp_pts"] - first
        length = block["content_end_sample"] - block["content_start_sample"]
        samples[start:start + length] = _decode(block["pcmS16LeBase64"], length)
    return samples


def _receiver_samples(clip: dict) -> np.ndarray:
    blocks = clip.get("blocks", [])
    if not blocks:
        raise ValueError("receiver PCM blocks missing")
    return np.concatenate([_decode(block["pcmS16LeBase64"], block["samples"])
                           for block in blocks])


def _resample(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate <= 0:
        raise ValueError("invalid sample rate")
    if sample_rate == MATCH_RATE:
        return samples
    count = int(round(len(samples) * MATCH_RATE / sample_rate))
    return np.interp(np.arange(count) * sample_rate / MATCH_RATE,
                     np.arange(len(samples)), samples)


def _match(source: np.ndarray, receiver: np.ndarray, minimum_overlap_sec=MIN_OVERLAP_SEC
           ) -> tuple[float, float, int, float]:
    source = source - np.mean(source)
    receiver = receiver - np.mean(receiver)
    minimum = round(minimum_overlap_sec * MATCH_RATE)
    if min(len(source), len(receiver)) < minimum or np.std(source) < 0.002:
        raise ValueError("insufficient speech content for correlation")
    length = len(source) + len(receiver) - 1
    fft_size = 1 << (length - 1).bit_length()
    product = np.fft.rfft(receiver, fft_size) * np.fft.rfft(source[::-1], fft_size)
    correlation = np.fft.irfft(product, fft_size)[:length]
    lags = np.arange(-(len(source) - 1), len(receiver))
    receiver_start = np.maximum(lags, 0)
    source_start = np.maximum(-lags, 0)
    overlap = np.minimum(len(receiver) - receiver_start, len(source) - source_start)
    receiver_squares = np.r_[0, np.cumsum(receiver * receiver)]
    source_squares = np.r_[0, np.cumsum(source * source)]
    energy = ((receiver_squares[receiver_start + overlap] - receiver_squares[receiver_start])
              * (source_squares[source_start + overlap] - source_squares[source_start]))
    valid = (overlap >= minimum) & (energy > 1e-6)
    if not np.any(valid):
        raise ValueError("no energetic overlap")
    scores = np.zeros(length)
    scores[valid] = correlation[valid] / np.sqrt(energy[valid])
    winner = int(np.argmax(scores))
    alternatives = scores.copy()
    alternatives[max(0, winner - MATCH_RATE // 10):winner + MATCH_RATE // 10 + 1] = 0
    margin = float(scores[winner] - max(0, float(np.max(alternatives))))
    return (float(scores[winner]), float(lags[winner] * 1000 / MATCH_RATE),
            int(overlap[winner]), margin)


def _window_alignment(source: np.ndarray, receiver: np.ndarray) -> dict:
    width = round(WINDOW_SEC * MATCH_RATE)
    windows = []
    for start in range(0, len(source) - width + 1, width):
        candidates = []
        segment = source[start:start + width]
        for scale in np.arange(0.98, 1.0201, 0.002):
            scaled = np.interp(np.arange(round(width * scale)) / scale,
                               np.arange(width), segment)
            try:
                score, lag_ms, overlap, margin = _match(
                    scaled, receiver, minimum_overlap_sec=0.8)
            except ValueError:
                continue
            candidates.append((score, lag_ms, overlap, margin, scale))
        if not candidates:
            continue
        score, lag_ms, overlap, margin, scale = max(candidates, key=lambda item: item[0])
        windows.append({"source_start_ms": start * 1000 / MATCH_RATE,
                        "correlation": round(score, 4), "peak_margin": round(margin, 4),
                        "overlap_ms": round(overlap * 1000 / MATCH_RATE, 2),
                        "time_scale": round(float(scale), 4),
                        "origin_offset_ms": round(lag_ms - start * 1000 / MATCH_RATE * scale, 2)})
    strong = [window for window in windows
              if window["correlation"] >= MIN_WINDOW_CORRELATION
              and window["peak_margin"] >= 0.05]
    groups = [[other for other in strong
               if anchor["origin_offset_ms"] <= other["origin_offset_ms"]
               <= anchor["origin_offset_ms"] + MAX_ORIGIN_SPREAD_MS]
              for anchor in strong]
    matched = max(groups, key=len, default=[])
    try:
        whole_correlation = round(_match(source, receiver)[0], 4)
    except ValueError:
        whole_correlation = None
    return {"windows": windows, "matched": matched,
            "content_matched": len(matched) >= 2,
            "whole_correlation": whole_correlation}


def analyze(source_capture: dict, receiver_capture: dict) -> dict:
    result = {"status": "not_verified", "scope": "receiver_track_content_alignment",
              "av_sync_status": "not_verified", "physical_playback_status": "not_verified"}
    try:
        source = _resample(_source_samples(source_capture), source_capture["sample_rate"])
        clips = receiver_capture["clips"]
        matches = []
        for index, clip in enumerate(clips):
            receiver = _resample(_receiver_samples(clip), clip["sampleRate"])
            alignment = _window_alignment(source, receiver)
            matches.append((alignment, index, clip))
        if not matches:
            raise ValueError("receiver PCM clips missing")
        alignment, index, clip = max(matches, key=lambda item: (
            len(item[0]["matched"]),
            np.median([window["correlation"] for window in item[0]["matched"]])
            if item[0]["matched"] else 0))
        matched = alignment["matched"]
        score = float(np.median([window["correlation"] for window in matched])) if matched else None
        lag_ms = float(np.median([window["origin_offset_ms"] for window in matched])) if matched else None
        result.update({"turn": source_capture.get("turn"), "run": source_capture.get("run"),
                       "receiver_clip_index": index, "correlation": round(score, 4) if score is not None else None,
                       "peak_margin": round(min(window["peak_margin"] for window in matched), 4)
                       if matched else None,
                       "matched_windows": len(matched), "windows": alignment["windows"],
                       "whole_correlation": alignment["whole_correlation"],
                       "receiver_lag_vs_capture_start_ms": round(lag_ms, 2) if lag_ms is not None else None,
                       "source_pts_offset_ms": source_capture.get("pts_offset_ms")})
        if not alignment["content_matched"]:
            result["reason"] = "Fewer than two distinct, high-correlation windows share one content offset"
            return result
        first = clip["blocks"][0]
        clock = first.get("outputClock", {})
        if not all(isinstance(clock.get(key), (int, float))
                   for key in ("contextTime", "performanceTime")) or not isinstance(
                       first.get("playbackTimeSec"), (int, float)):
            result["reason"] = "browser output clock mapping missing"
            return result
        receiver_start_ms = (clock["performanceTime"]
                             + (first["playbackTimeSec"] - clock["contextTime"]) * 1000)
        result["receiver_matched_at_ms"] = round(receiver_start_ms + lag_ms, 2)
        result["status"] = "content_matched"
        result["reason"] = ("Browser receiver-track content matched; engine and browser clocks "
                            "are not calibrated, and physical output was not captured")
    except (KeyError, TypeError, ValueError) as error:
        result["reason"] = str(error)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pcm", type=Path)
    parser.add_argument("receiver_pcm", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.source_pcm.read_text()),
                     json.loads(args.receiver_pcm.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['status']}: {result.get('reason', '')}")


if __name__ == "__main__":
    main()
