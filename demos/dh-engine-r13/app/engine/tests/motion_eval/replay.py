"""Deterministic motion A/B replay against a real LiveAct worker.

Both arms replay the same scripted conversation (same avatar, seed, chunk
schedule and reply audio), so the only difference is the motion policy:

* ``baseline`` - the shipped behaviour: one listening pose for the whole run
  and a wall-clock cue bag, with ``DH_MOTION=off``;
* ``candidate`` - the speaking pose, reply-aware listening cues and the pause
  reaction from :mod:`engine.motion`.

The rig drives ``AvatarLive`` directly, exactly like
``scripts/integration/bench_chunk_burst_ab.py``: no LLM, no TTS, no browser.
It writes an evaluation package (frames plus the labelled timeline) that the
offline metrics and the local judge both consume.

    python -m engine.tests.motion_eval.replay --arm both \
        --url http://127.0.0.1:5011 --out /data/dh-engine-cache/motion-eval/runs
"""
from __future__ import annotations

import argparse
import asyncio
import audioop
import json
import logging
import os
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

from engine import listen_style, motion
from server.llm.control import LIVEACT_ACTION
from engine.tests.motion_eval.package import ASSISTANT_SPEECH, USER_SPEECH, PackageWriter
from engine.tests.motion_eval.report import render_markdown
from engine.tests.motion_eval.metrics import evaluate
from engine.tests.motion_eval.package import load_package

log = logging.getLogger("motion_eval.replay")

SR = 24000
FPS = 20
# A scripted step that fires later than this means the arm's timeline collapsed
# (slow warm-up, busy worker); such a recording must not be judged.
SCRIPT_DRIFT_LIMIT_MS = 500.0
# One gesture per reply, the way the session's control tag asks for it; the
# arms differ in where the freed gesture falls back to.
GESTURES = ("nod", "smile", "nod")
DEFAULT_AVATAR = Path(__file__).resolve().parents[2] / "assets" / "avatar.jpeg"
DEFAULT_VOICE = Path(__file__).resolve().parents[2] / "assets" / "voice.wav"


@dataclass
class Step:
    at: float
    kind: str
    payload: dict = field(default_factory=dict)


@dataclass
class Scenario:
    name: str
    seconds: float
    steps: list[Step]


def scenarios() -> dict[str, Scenario]:
    """The fixed evaluation corpus.

    ``listen-reply`` is the interaction the demo is judged on: the user talks,
    pauses, gets an answer, talks again.  ``long-listen`` is the case where the
    avatar is listening for a long stretch and every cue must therefore land in
    the user's pauses rather than during the answers.
    """
    listen_reply = Scenario(
        name="listen-reply",
        seconds=36.0,
        steps=[
            # Long idle stretches on purpose: the shipped cue bag only fires
            # after a 4-8 s dwell, so a scenario without them cannot show
            # whether those cues land in a pause or inside a reply.
            Step(2.0, "user_start"),
            Step(4.5, "user_pause"),
            Step(4.8, "pause_reaction"),
            Step(5.2, "user_end"),
            Step(5.6, "reply", {"clauses": [1.3]}),
            Step(12.0, "user_start"),
            Step(14.5, "user_pause"),
            Step(14.8, "pause_reaction"),
            Step(15.2, "user_end"),
            Step(15.6, "reply", {"clauses": [1.5]}),
            Step(22.0, "user_start"),
            Step(25.0, "user_pause"),
            Step(25.3, "pause_reaction"),
            Step(26.0, "user_end"),
            Step(26.4, "reply", {"clauses": [1.4]}),
        ],
    )
    long_listen = Scenario(
        name="long-listen",
        seconds=22.0,
        steps=[
            Step(1.0, "user_start"),
            Step(3.0, "user_pause"),
            Step(3.3, "pause_reaction"),
            Step(3.4, "user_resume"),
            Step(6.0, "user_pause"),
            Step(6.3, "pause_reaction"),
            Step(6.4, "user_end"),
            Step(6.8, "reply", {"clauses": [1.4]}),
            Step(11.0, "user_start"),
            Step(14.0, "user_pause"),
            Step(14.3, "pause_reaction"),
            Step(14.4, "user_end"),
            Step(14.8, "reply", {"clauses": [1.2]}),
        ],
    )
    return {listen_reply.name: listen_reply, long_listen.name: long_listen}


def load_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != 16000 or handle.getnchannels() != 1:
            raise ValueError("reply audio must be 16 kHz mono")
        source = handle.readframes(handle.getnframes())
    converted, _ = audioop.ratecv(source, 2, 1, 16000, SR, None)
    return converted


def trim_silence(pcm: bytes, threshold: int = 220) -> bytes:
    """Start the reply at its first audible sample so the window is honest."""
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2")
    loud = np.nonzero(np.abs(samples.astype("int32")) > threshold)[0]
    if loud.size == 0:
        return pcm
    start = max(0, int(loud[0]) - SR // 50)
    return pcm[start * 2:]


async def upload_avatar(url: str, image: Path) -> str:
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
        response = await client.post(
            f"{url}/api/avatars",
            files={"image": (image.name, image.read_bytes(), "image/jpeg")},
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
    avatar = str((payload.get("avatar") or {}).get("avatar_id") or "")
    if not avatar:
        raise RuntimeError("worker did not return an avatar id")
    # The mask preparation runs in the background; wait for readiness.
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0)) as client:
        for _ in range(1200):
            state = (await client.get(f"{url}/api/avatars/{avatar}")).json()
            status = (state.get("avatar") or {}).get("status")
            if status == "ready":
                return avatar
            if status == "failed":
                raise RuntimeError(f"avatar preparation failed: {state}")
            await asyncio.sleep(0.5)
    raise TimeoutError("avatar preparation did not finish")


async def wait_for_worker(url: str, *, timeout: float = 240.0) -> bool:
    """Best-effort pause before creating a run.

    ``queued_or_live_runs`` is *not* a usable idle signal: after a few
    interrupted batches it read 33 while exactly one run was live (20 failed,
    11 cancelled, 8 completed, 1 chunk - gpu2, 2026-10-10).  So this only waits
    a short grace period and lets the create call decide; the arm retry covers
    a worker that is still busy.

    Make sure nothing else holds the GPU first: stopping the engine container
    does *not* end its parked run, so finish that run on the worker (its id is
    in the engine log) before starting a batch.
    """
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
            health = (await client.get(f"{url}/api/health")).json()
    except Exception as exc:  # noqa: BLE001
        log.warning("worker health failed: %s", exc)
        return False
    busy = int(health.get("queued_or_live_runs") or 0)
    log.info("worker reports queued_or_live_runs=%d (ledger may be stale)", busy)
    await asyncio.sleep(min(15.0, max(2.0, timeout / 10)))
    return busy == 0


async def run_arm(
    *,
    arm: str,
    scenario: Scenario,
    url: str,
    out_dir: Path,
    avatar_id: str,
    reply_pcm: bytes,
    seed: int = 42,
    warm_timeout: float = 240.0,
) -> Path:
    """Replay one arm and write its evaluation package."""
    os.environ["DH_MOTION"] = "1" if arm == "candidate" else "off"
    from server.avatar.live import AvatarLive
    from server.avatar.liveact_client import (
        FRAME_END_INDEX,
        FRAME_HEADER,
        FRAME_HEADER_SIZE,
        LiveActClient,
    )

    motion.install()
    await wait_for_worker(url)
    client = LiveActClient(
        url,
        avatar_id,
        variant="V",
        resolution="256x416",
        stage1_audio_frames=29,
        chunk_schedule="1,2,4",
        # The deployed pipeline creates the persistent run with
        # ``CONFIG.models.liveact_prompt``, which listen_style rewrites to the
        # rest pose; the rig has to start from the same base prompt.
        prompt=listen_style.REST_PROMPT,
    )
    package_dir = out_dir / f"{scenario.name}-{arm}"
    frames: list[tuple[float, str, int, Optional[int], bytes]] = []
    events: list[dict] = []
    # One clock for the whole arm: everything recorded before the scripted
    # timeline starts is dropped, so no event can carry a bogus time base.
    state: dict[str, Any] = {
        "t0": time.monotonic(),
        "ready": False,
        "pending_turn": None,
        "playback_started_at": None,
    }

    async def send_json(message: dict) -> None:
        if not state["ready"]:
            return
        kind = str(message.get("type") or "")
        if kind == "avatar_chunk":
            events.append(
                {
                    "kind": "chunk",
                    "t": round(time.monotonic() - state["t0"], 4),
                    "index": message.get("index"),
                    "video_sec": message.get("video_sec"),
                    "elapsed_ms": message.get("elapsed_ms"),
                }
            )

    async def send_bytes(record: bytes) -> None:
        if not state.get("ready"):
            return
        if len(record) < FRAME_HEADER_SIZE:
            return
        _, index, pts_ms, _, _, _ = FRAME_HEADER.unpack_from(record, 0)
        if index == FRAME_END_INDEX:
            return
        frames.append(
            (
                time.monotonic() - state["t0"],
                client.avatar_id,
                int(index),
                int(pts_ms),
                record[FRAME_HEADER_SIZE:],
            )
        )

    async def on_playback_start() -> None:
        state["playback_started_at"] = time.monotonic()
        gesture = state.get("pending_gesture")
        if gesture:
            # The session queued the control tag before the audio opened, and
            # the worker applies the gesture at this opening.
            events.append(
                {
                    "kind": "cue",
                    "t": round(state["playback_started_at"] - state["t0"], 4),
                    "source": "action",
                    "prompt": gesture[:80],
                }
            )
            state["pending_gesture"] = None
        pending = state.get("pending_turn")
        if pending is None:
            return
        started = state["t0"]
        speak_start = round(state["playback_started_at"] - started, 4)
        events.append(
            {
                "kind": "turn",
                "t": speak_start,
                "speak_start": speak_start,
                "speak_end": round(speak_start + len(pending["pcm"]) / 2 / SR, 4),
                "clauses": [
                    round(speak_start + float(offset), 4)
                    for offset in pending.get("clauses") or ()
                ],
                "text": pending.get("text") or "评测回复音频",
            }
        )
        state["pending_turn"] = None

    live = AvatarLive(
        client,
        sr=SR,
        fps=FPS,
        sid=f"eval-{arm}",
        send_json=send_json,
        send_bytes=send_bytes,
        on_playback_start=on_playback_start,
    )
    motion.set_event_sink(lambda event: events.append(_sink_event(event, state)))

    async def pause_reaction() -> None:
        if arm == "candidate":
            sent = await motion.pause_reaction(live)
            events.append(
                {
                    "kind": "pause_trigger",
                    "t": round(time.monotonic() - state["t0"], 4),
                    "sent": bool(sent),
                }
            )
        else:
            # Baseline: the shipped pipeline answers the pause through the
            # session's upstream nudge.
            events.append(
                {"kind": "pause_trigger", "t": round(time.monotonic() - state["t0"], 4)}
            )
            events.append(
                {
                    "kind": "cue",
                    "t": round(time.monotonic() - state["t0"], 4),
                    "source": "session",
                    "prompt": "nudge_listen",
                }
            )
            await live.nudge_listen()

    try:
        await live.ensure_started()
        await asyncio.wait_for(live.wait_until_warm(), timeout=warm_timeout)
        state["ready"] = True
        # The warm-up frames are the bootstrap, not the scripted interaction.
        frames.clear()
        # Anchor the script *after* the warm-up: anchoring it at the start of
        # the arm let a slow warm-up swallow the first steps, which then fired
        # in one burst (two replies 0.35 s apart, gpu2 2026-10-10) and produced
        # a recording that still passed several KPIs.
        started = time.monotonic()
        drift_ms: list[float] = []
        user_window: Optional[float] = None
        for step in sorted(scenario.steps, key=lambda item: item.at):
            await asyncio.sleep(max(0.0, started + step.at - time.monotonic()))
            # Same clock base as every other recorded event (``t0``); ``started``
            # is only the scheduling anchor.  Mixing the two bases shifted the
            # user windows by the warm-up time and made the pause metric read 0
            # on an otherwise healthy run (gpu2, 2026-10-10).
            now = round(time.monotonic() - state["t0"], 4)
            # Lateness against the schedule, not against the script's own
            # clock: ``now`` carries the warm-up offset (``started - t0``) and
            # subtracting only ``step.at`` reported the warm-up time as drift
            # (2152 vs 2153 ms on both arms, gpu2 2026-10-10).
            drift_ms.append(
                round((time.monotonic() - (started + step.at)) * 1000, 1)
            )
            if step.kind == "user_start":
                # Speaking again ends the previous pause episode.
                motion.reset_pause_reaction(live)
                user_window = now
                events.append({"kind": "user_window_open", "t": now})
            elif step.kind == "user_pause":
                # The pause closes the speech window: what follows is silence,
                # which is exactly where a listening reaction belongs.
                if user_window is not None:
                    events.append(
                        {"kind": "user_window", "t": user_window, "end": now}
                    )
                    user_window = None
            elif step.kind == "pause_reaction":
                await pause_reaction()
            elif step.kind in ("user_end", "user_resume"):
                if user_window is not None:
                    events.append(
                        {
                            "kind": "user_window",
                            "t": user_window,
                            "end": now,
                        }
                    )
                    user_window = None
                if step.kind == "user_resume":
                    motion.reset_pause_reaction(live)
                    user_window = now
            elif step.kind == "reply":
                play_q: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
                state["playback_started_at"] = None
                index = int(state.get("reply_index", 0))
                state["reply_index"] = index + 1
                gesture = LIVEACT_ACTION.get(GESTURES[index % len(GESTURES)])
                if gesture:
                    # The session applies the control tag before the audio
                    # opens, and the gesture itself waits for the speech.
                    state["pending_gesture"] = gesture
                    await live.apply_action(gesture)
                state["pending_turn"] = {
                    "clauses": step.payload.get("clauses") or (),
                    "text": step.payload.get("text") or "",
                    "pcm": reply_pcm,
                }
                await live.begin_turn(play_q)
                await live.feed(reply_pcm)
                await play_q.put(reply_pcm)
                await play_q.put(None)
                await live.end_turn()
                deadline = time.monotonic() + 5.0
                while state["pending_turn"] is not None and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
        # Record the whole scenario, not just up to the last step: the video
        # clock runs behind the audio, so stopping at the last step truncated
        # the tail of the final reply (seen on gpu2, 2026-10-10).
        await asyncio.sleep(max(0.0, started + scenario.seconds - time.monotonic()))
        await asyncio.sleep(1.0)
    finally:
        motion.set_event_sink(None)
        run_id = live.run_id
        await live.close()
    _record_stage_timings(events)

    package_dir.mkdir(parents=True, exist_ok=True)
    worst_drift = max(drift_ms) if drift_ms else 0.0
    valid = worst_drift <= SCRIPT_DRIFT_LIMIT_MS
    if not valid:
        log.warning(
            "[%s] script drifted %.0f ms (limit %.0f); package marked invalid",
            arm,
            worst_drift,
            SCRIPT_DRIFT_LIMIT_MS,
        )
    with PackageWriter(
        package_dir,
        {
            "kind": "replay",
            "arm": arm,
            "scenario": scenario.name,
            "valid": valid,
            "script_drift_ms": worst_drift,
            "fps": FPS,
            "worker": url,
            "avatar_id": avatar_id,
            "seed": seed,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "env": {
                key: os.environ.get(key)
                for key in ("DH_MOTION", "DH_LISTEN_STYLE", "DH_LISTEN_CUE_MIN_SEC",
                            "DH_LISTEN_CUE_MAX_SEC", "LIVEACT_CHUNK_SCHEDULE")
            },
        },
    ) as writer:
        for at, run, index, pts_ms, jpeg in frames:
            writer.add_frame(t=at - (frames[0][0] if frames else 0.0), run=run,
                             index=index, pts_ms=pts_ms, jpeg=jpeg)
        offset = frames[0][0] if frames else 0.0
        for event in events:
            event = dict(event)
            kind = event.pop("kind")
            name = {
                "user_window": USER_SPEECH,
                "turn": "turn",
                "cue": "cue",
                "pose": "pose",
                "chunk": "chunk",
            }.get(kind, kind)
            if "t" in event and isinstance(event["t"], float):
                event["t"] = round(event["t"] - offset, 4)
            for key in ("end", "speak_start", "speak_end"):
                if isinstance(event.get(key), float):
                    event[key] = round(event[key] - offset, 4)
            if event.get("clauses"):
                event["clauses"] = [round(value - offset, 4) for value in event["clauses"]]
            writer.add_event(k=name, **event)
    log.info("[%s] wrote %s frames to %s", arm, len(frames), package_dir)
    return package_dir


def _sink_event(event: dict, state: dict) -> dict:
    return {
        "kind": str(event.get("kind") or "cue"),
        "t": round((event.get("mono") or time.monotonic()) - state.get("t0", 0.0), 4),
        "source": event.get("source") or "policy",
        "prompt": event.get("prompt") or "",
        "pose": event.get("pose"),
        "stages": event.get("stages"),
    }


def _record_stage_timings(events: list[dict]) -> None:
    """Stage timing straight from the worker's own chunk events.

    Each ``avatar_chunk`` carries the generation time of that stage, so the
    latency guardrail needs no ``metrics.json`` (the worker only writes that
    when it archives the HLS/MP4 copy, which the deployment turns off).
    """
    elapsed = [
        float(event["elapsed_ms"])
        for event in events
        if event.get("kind") == "chunk" and event.get("elapsed_ms") is not None
    ]
    if not elapsed:
        log.warning("no chunk timings recorded")
        return
    ordered = sorted(elapsed)
    p50 = ordered[len(ordered) // 2] / 1000.0
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))] / 1000.0
    events.append({"kind": "sample", "name": "stage_elapsed", "value": round(p50, 6)})
    events.append(
        {"kind": "sample", "name": "stage_elapsed_p95", "value": round(p95, 6)}
    )
    log.info("stage_elapsed p50 %.3fs p95 %.3fs over %d chunks", p50, p95, len(ordered))


async def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    corpus = scenarios()
    scenario = corpus[args.scenario]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.arm == "both":
        # Each arm needs a pristine process: the motion policy patches
        # AvatarLive in place, so one process cannot host both arms.
        avatar_id = args.avatar_id or await upload_avatar(args.url, Path(args.avatar))
        repo_root = str(Path(__file__).resolve().parents[3])
        for arm in ("baseline", "candidate"):
            command = [
                sys.executable, "-m", "engine.tests.motion_eval.replay",
                "--arm", arm,
                "--scenario", args.scenario,
                "--out", str(out_dir),
                "--url", args.url,
                "--avatar", args.avatar,
                "--avatar-id", avatar_id,
                "--voice", args.voice,
                "--reply-sec", str(args.reply_sec),
            ]
            log.info("running %s arm: %s", arm, " ".join(command))
            for attempt in range(int(os.environ.get("DH_MOTION_EVAL_ARM_ATTEMPTS", "3") or 3)):
                result = subprocess.run(command, check=False, cwd=repo_root)
                if result.returncode == 0:
                    break
                log.warning("%s arm failed (exit %s), retrying", arm, result.returncode)
                await asyncio.sleep(20.0)
                await wait_for_worker(args.url)
            if result.returncode != 0:
                raise RuntimeError(f"{arm} arm failed after retries")
        metrics = {
            arm: evaluate(load_package(out_dir / f"{scenario.name}-{arm}"))
            for arm in ("baseline", "candidate")
        }
        report = render_markdown(
            metrics["candidate"],
            baseline_metrics=metrics["baseline"],
            title=f"动作评估 {scenario.name}",
        )
        (out_dir / f"report-{scenario.name}.md").write_text(report, encoding="utf-8")
        (out_dir / f"metrics-{scenario.name}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(report)
        return

    avatar_id = args.avatar_id or await upload_avatar(args.url, Path(args.avatar))
    reply_pcm = trim_silence(load_pcm(Path(args.voice)))
    # The same bounded reply in both arms: long enough to keep the body moving
    # well past a gesture's hold, short enough to keep a run cheap.
    limit = int(float(args.reply_sec) * SR) * 2
    reply_pcm = reply_pcm[:limit]
    log.info("avatar %s, reply %.2fs", avatar_id, len(reply_pcm) / 2 / SR)
    package = await run_arm(
        arm=args.arm,
        scenario=scenario,
        url=args.url,
        out_dir=out_dir,
        avatar_id=avatar_id,
        reply_pcm=reply_pcm,
    )
    report = render_markdown(
        evaluate(load_package(package)),
        title=f"动作评估 {scenario.name} / {args.arm}",
    )
    (out_dir / f"report-{scenario.name}-{args.arm}.md").write_text(report, encoding="utf-8")
    print(report)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("EVAL_WORKER_URL", "http://127.0.0.1:5011"))
    parser.add_argument("--arm", choices=("baseline", "candidate", "both"), default="both")
    parser.add_argument("--scenario", default="listen-reply", choices=tuple(scenarios()))
    parser.add_argument("--out", default="/data/dh-engine-cache/motion-eval/runs")
    parser.add_argument("--avatar", default=str(DEFAULT_AVATAR))
    parser.add_argument("--avatar-id", default=os.environ.get("EVAL_AVATAR_ID", ""))
    parser.add_argument("--voice", default=str(DEFAULT_VOICE))
    parser.add_argument("--reply-sec", type=float, default=4.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
