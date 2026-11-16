"""On-disk layout of one evaluation recording.

One package is one deterministic replay of a scripted conversation against a
real LiveAct worker.  Everything the metrics need lives in the package so a
result can be recomputed and audited later without the GPU:

    <root>/meta.json      scenario, arm, worker, fps, size, knob snapshot
    <root>/frames.jsonl   one line per captured AVF1 frame
    <root>/events.jsonl   labelled timeline: speech windows, cues, poses, turns
    <root>/frames/*.jpg   the frames themselves, in capture order

Timestamps are seconds relative to the first captured frame; ``wall`` keeps the
absolute clock for cross-checking against engine logs.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

log = logging.getLogger("motion_eval.package")

USER_SPEECH = "user_speech"
ASSISTANT_SPEECH = "assistant_speech"


@dataclass(frozen=True)
class Frame:
    """One AVF1 frame as received by the gateway, before WebRTC encoding."""

    t: float
    run: str
    index: int
    pts_ms: Optional[int]
    path: Path

    @property
    def key(self) -> tuple[str, int]:
        return (self.run, self.index)


@dataclass(frozen=True)
class Window:
    """A labelled interval on the package timeline."""

    kind: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlap(self, start: float, end: float) -> float:
        return max(0.0, min(self.end, end) - max(self.start, start))

    def contains_ratio(self, start: float, end: float) -> float:
        span = max(1e-6, end - start)
        return self.overlap(start, end) / span


@dataclass(frozen=True)
class Cue:
    """A motion prompt the policy asked the worker to play.

    ``source`` separates the three things that can move the avatar:
    ``listen`` (listening micro-behaviour), ``action`` (reply gesture) and
    ``session`` (the upstream Roadmap nudge).
    """

    t: float
    hold: float
    source: str
    prompt: str = ""

    @property
    def end(self) -> float:
        return self.t + self.hold


@dataclass(frozen=True)
class Turn:
    """One assistant reply: when its audio is audible, and its clause starts."""

    start: float
    speak_start: float
    speak_end: float
    text: str = ""
    clauses: tuple[float, ...] = ()

    def window(self) -> Window:
        return Window(ASSISTANT_SPEECH, self.speak_start, self.speak_end)


@dataclass
class EvalPackage:
    root: Path
    meta: dict
    frames: list[Frame] = field(default_factory=list)
    cues: list[Cue] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    poses: list[tuple[float, str]] = field(default_factory=list)
    samples: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    _cache: dict[Path, object] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- lookup
    @property
    def arm(self) -> str:
        return str(self.meta.get("arm") or "unknown")

    @property
    def fps(self) -> float:
        return float(self.meta.get("fps") or 20.0)

    @property
    def duration(self) -> float:
        return self.frames[-1].t if self.frames else 0.0

    def by_kind(self, kind: str) -> list[Window]:
        return [w for w in self.windows if w.kind == kind]

    def cues_from(self, source: str) -> list[Cue]:
        return [c for c in self.cues if c.source == source]

    def pose_at(self, t: float) -> str:
        current = "unknown"
        for at, name in self.poses:
            if at > t:
                break
            current = name
        return current

    # --------------------------------------------------------------- pixels
    def image(self, frame: Frame):
        """Decode a frame to HxWx3 uint8, cached per process."""
        import numpy as np
        from PIL import Image

        cached = self._cache.get(frame.path)
        if cached is None:
            with Image.open(frame.path) as image:
                cached = np.asarray(image.convert("RGB"), dtype=np.uint8)
            self._cache[frame.path] = cached
        return cached

    def iter_images(self, frames: Iterable[Frame] | None = None):
        import numpy as np

        for frame in self.frames if frames is None else frames:
            yield frame, np.asarray(self.image(frame), dtype=np.int16)


def load_package(root: str | Path) -> EvalPackage:
    """Read a package directory written by :class:`PackageWriter`."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    package = EvalPackage(root=root, meta=meta)
    for line in _lines(root / "frames.jsonl"):
        package.frames.append(
            Frame(
                t=float(line["t"]),
                run=str(line.get("run") or ""),
                index=int(line["index"]),
                pts_ms=None if line.get("pts_ms") is None else int(line["pts_ms"]),
                path=root / str(line["file"]),
            )
        )
    for line in _lines(root / "events.jsonl"):
        kind = str(line.get("k") or "")
        try:
            if kind in (USER_SPEECH, ASSISTANT_SPEECH):
                package.windows.append(
                    Window(kind, float(line["t"]), float(line["end"]))
                )
            elif kind == "turn":
                turn = Turn(
                    start=float(line["t"]),
                    speak_start=float(line.get("speak_start", line["t"])),
                    speak_end=float(line.get("speak_end", line["t"])),
                    text=str(line.get("text") or ""),
                    clauses=tuple(float(x) for x in line.get("clauses") or ()),
                )
                package.turns.append(turn)
                # A reply's audible span is a speech window: metrics should not
                # need to re-derive it from the turn records.
                package.windows.append(turn.window())
            elif kind == "cue":
                package.cues.append(
                    Cue(
                        t=float(line["t"]),
                        hold=float(line.get("hold") or 0.8),
                        source=str(line.get("source") or "listen"),
                        prompt=str(line.get("prompt") or ""),
                    )
                )
            elif kind == "pose":
                package.poses.append((float(line["t"]), str(line.get("pose") or "")))
            elif kind == "sample":
                package.samples[str(line["name"])] = float(line["value"])
            elif kind in ("chunk", "pause_trigger", "user_window_open"):
                # Bookkeeping the replay rig records for diagnostics only.
                continue
            else:
                package.notes.append(f"unknown event kind: {kind}")
        except (KeyError, TypeError, ValueError) as exc:  # noqa: BLE001
            package.notes.append(f"malformed {kind} event: {exc}")
    package.frames.sort(key=lambda frame: frame.t)
    package.cues.sort(key=lambda cue: cue.t)
    package.windows.sort(key=lambda window: window.start)
    package.poses.sort(key=lambda item: item[0])
    return package


class PackageWriter:
    """Append-only writer used by the replay rig."""

    def __init__(self, root: str | Path, meta: dict):
        self.root = Path(root)
        (self.root / "frames").mkdir(parents=True, exist_ok=True)
        (self.root / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._frames = (self.root / "frames.jsonl").open("w", encoding="utf-8")
        self._events = (self.root / "events.jsonl").open("w", encoding="utf-8")
        self.frame_count = 0

    def add_frame(
        self,
        *,
        t: float,
        run: str,
        index: int,
        pts_ms: Optional[int],
        jpeg: bytes,
    ) -> Path:
        name = f"frames/{self.frame_count:06d}.jpg"
        path = self.root / name
        path.write_bytes(jpeg)
        self.frame_count += 1
        self._write(
            self._frames,
            {"t": round(t, 4), "run": run, "index": index, "pts_ms": pts_ms, "file": name},
        )
        return path

    def add_event(self, **fields: object) -> None:
        self._write(self._events, fields)

    def close(self) -> None:
        self._frames.close()
        self._events.close()

    def __enter__(self) -> "PackageWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _write(handle, payload: dict) -> None:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


def _lines(path: Path) -> Iterator[dict]:
    if not path.is_file():
        log.warning("missing %s", path)
        return
    with path.open(encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                log.warning("%s:%d not JSON: %s", path.name, number, exc)
