"""Deterministic packages that mimic the two failure modes we care about.

Used by the metrics tests (so L0/L1 can be validated without a GPU) and by the
judge sensitivity checks (a judge that cannot tell these apart from a live
recording is not evidence).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from .package import USER_SPEECH, PackageWriter


@dataclass
class SyntheticSpec:
    """A scripted timeline plus the pixel behaviour of each phase.

    ``mad_idle``/``mad_speak`` are the frame-to-frame mean absolute differences
    the generated pixels should produce, which lets a test assert the motion
    metrics directly.
    """

    arm: str = "synthetic"
    scenario: str = "unit"
    fps: int = 20
    seconds: float = 14.0
    width: int = 256
    height: int = 416
    user_windows: list[tuple[float, float]] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    cues: list[dict] = field(default_factory=list)
    poses: list[tuple[float, str]] = field(default_factory=list)
    drift_px: float = 10.0
    # "oscillate" = a talking head that shifts and comes back; "linear" = the
    # slow one-way slide the drift metric is supposed to catch.
    drift_mode: str = "oscillate"
    mad_idle: float = 3.0
    mad_speak: float = 9.0
    roi_idle: float = 0.06
    roi_speak: float = 0.18
    freeze_ranges: list[tuple[float, float]] = field(default_factory=list)
    samples: dict[str, float] = field(default_factory=dict)
    extra_meta: dict = field(default_factory=dict)

    def phase(self, t: float) -> str:
        for turn in self.turns:
            if turn["speak_start"] <= t < turn["speak_end"]:
                return "speak"
        return "idle"


def build_package(root: str | Path, spec: SyntheticSpec) -> Path:
    """Write a package that follows ``spec`` exactly."""
    import numpy as np
    from PIL import Image

    root = Path(root)
    meta = {
        "kind": "synthetic",
        "arm": spec.arm,
        "scenario": spec.scenario,
        "fps": spec.fps,
        "width": spec.width,
        "height": spec.height,
        **spec.extra_meta,
    }
    step = 1.0 / spec.fps
    frames = max(1, int(round(spec.seconds * spec.fps)))
    rng = np.random.default_rng(7)
    canvas = (rng.integers(0, 255, size=(spec.height, spec.width, 3)) // 8 * 8).astype(
        np.uint8
    )
    with PackageWriter(root, meta) as writer:
        previous: bytes | None = None
        for i in range(frames):
            t = round(i * step, 4)
            phase = spec.phase(t)
            frozen = any(lo <= t < hi for lo, hi in spec.freeze_ranges)
            if frozen and previous is not None:
                jpeg = previous
            else:
                frame = canvas.copy()
                # A patch whose area sets the measured MAD, whose brightness
                # changes every frame so consecutive frames always differ, and
                # whose x position sets the lateral drift.
                area = spec.roi_idle if phase == "idle" else spec.roi_speak
                if spec.drift_mode == "linear":
                    offset = spec.drift_px * (t / max(1e-6, spec.seconds) - 0.5)
                else:
                    offset = (
                        spec.drift_px * math.sin(2 * math.pi * t / 3.0)
                        + 0.5 * math.sin(2 * math.pi * t / 7.0)
                    )
                x = int(spec.width / 2 + offset)
                x = max(0, min(spec.width - 1, x))
                half = int(spec.height * math.sqrt(area) / 2)
                x0, x1 = max(0, x - half), min(spec.width, x + half)
                y0, y1 = int(spec.height * 0.35), int(spec.height * 0.35) + 2 * half
                # A level cycle keeps consecutive differences near-constant so
                # the MAD per phase is predictable.
                level = 128 + ((i * 37) % 101) - 50
                frame[y0:y1, x0:x1] = level
                # A unique marker pixel makes every frame distinct by
                # construction: the generator must never fake a replay.
                marker_row = (i // spec.width) % spec.height
                marker_col = i % spec.width
                frame[marker_row, marker_col] = 255 if i % 2 == 0 else 0
                jpeg = _encode(frame)
            writer.add_frame(t=t, run=f"{spec.arm}-run", index=i, pts_ms=i * 50, jpeg=jpeg)
            previous = jpeg
        for start, end in spec.user_windows:
            writer.add_event(k=USER_SPEECH, t=start, end=end)
        for turn in spec.turns:
            writer.add_event(k="turn", **turn)
        for cue in spec.cues:
            writer.add_event(k="cue", **cue)
        for at, pose in spec.poses:
            writer.add_event(k="pose", t=at, pose=pose)
        for name, value in spec.samples.items():
            writer.add_event(k="sample", name=name, value=value)
    return root


def _encode(frame) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def good_spec(**overrides) -> SyntheticSpec:
    """A recording that should clear every metrics KPI."""
    spec = SyntheticSpec(
        arm="good",
        scenario="listen-then-reply",
        seconds=24.0,
        user_windows=[(1.0, 3.0), (9.6, 11.6)],
        turns=[
            {
                "t": 3.2,
                "speak_start": 3.2,
                "speak_end": 8.6,
                "text": "听得到啊，怎么了？",
                "clauses": [4.6],
            },
            {
                "t": 12.0,
                "speak_start": 12.0,
                "speak_end": 17.4,
                "text": "那倒也是，可能我刚才走神了。",
                "clauses": [13.4],
            },
        ],
        cues=[
            {"t": 3.35, "hold": 0.8, "source": "listen", "prompt": "one small nod"},
            {"t": 3.5, "hold": 1.6, "source": "action", "prompt": "nods twice"},
            {"t": 11.9, "hold": 0.8, "source": "listen", "prompt": "one slow breath"},
            {"t": 12.1, "hold": 1.6, "source": "action", "prompt": "small smile"},
        ],
        poses=[
            (0.0, "rest"),
            (3.2, "speak"),
            (8.6, "rest"),
            (12.0, "speak"),
            (17.4, "rest"),
        ],
        mad_idle=3.0,
        mad_speak=9.0,
        drift_px=10.0,
        samples={"stage_elapsed": 0.78, "stage_elapsed_p95": 0.95},
    )
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec


def broken_spec(**overrides) -> SyntheticSpec:
    """The demo's current failure modes: frozen frames and mistimed cues."""
    spec = good_spec(
        arm="broken",
        scenario="frozen-and-mistimed",
        freeze_ranges=[(0.0, 2.0), (9.8, 11.2)],
        cues=[
            {"t": 1.6, "hold": 1.6, "source": "listen", "prompt": "one small nod"},
            {"t": 4.0, "hold": 1.6, "source": "listen", "prompt": "one slow breath"},
            {"t": 10.4, "hold": 1.6, "source": "listen", "prompt": "brief glance"},
        ],
        poses=[(0.0, "rest")],
    )
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec
