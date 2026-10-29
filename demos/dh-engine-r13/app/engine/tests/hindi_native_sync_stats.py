"""Diagnostic receiver-track sync estimate from simultaneous WebRTC stats polls.

W3C defines audio minus video estimatedPlayoutTimestamp as a useful track
sync estimate: https://www.w3.org/TR/webrtc-stats/#dom-rtcinboundrtpstreamstats-estimatedplayouttimestamp
It does not measure the HTML video display or the audible output device.
"""

import math


def _percentile(values, percent):
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percent / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def analyze(samples):
    """Analyze polls from browser.syncStats; positive offset means audio leads."""
    offsets = []
    for sample in samples:
        streams = sample.get("streams", [])
        audio = [stream for stream in streams if stream.get("kind") == "audio"]
        video = [stream for stream in streams if stream.get("kind") == "video"]
        if len(audio) != 1 or len(video) != 1:
            continue
        timestamps = [audio[0].get("estimatedPlayoutTimestamp"),
                      video[0].get("estimatedPlayoutTimestamp")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in timestamps):
            continue
        offsets.append(timestamps[0] - timestamps[1])

    audio_lead = [max(0, offset) for offset in offsets]
    video_lead = [max(0, -offset) for offset in offsets]
    return {
        "status": "not_verified",
        "scope": "receiver_track_estimate",
        "polls": len(samples),
        "paired_polls": len(offsets),
        "coverage": len(offsets) / len(samples) if samples else 0.0,
        "signed_offset_ms": {
            "p50": _percentile(offsets, 50),
            "min": min(offsets, default=None),
            "max": max(offsets, default=None),
        },
        "audio_lead_ms": {"p95": _percentile(audio_lead, 95),
                          "max": max(audio_lead, default=None)},
        "video_lead_ms": {"p95": _percentile(video_lead, 95),
                          "max": max(video_lead, default=None)},
        "limitation": "Receiver track estimates do not verify displayed video or audible output timing.",
    }
