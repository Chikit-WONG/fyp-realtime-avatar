"""Drive one gesture arm on a lab LiveAct worker and record it.

    python3 -m engine.tests.action_lab.run \
        --url http://127.0.0.1:5012 \
        --gesture cheek --arms all \
        --out /data/dh-engine-lab/action-lab/arms

Every arm replays the same scripted shape against the same worker, avatar and
seed, and writes an evaluation package (frames + media clock + the exact prompt
that was commanded when).  See :mod:`engine.tests.action_lab.arms` for what the
arms change and :mod:`engine.tests.action_lab.metrics` for the numbers.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import engine  # noqa: F401  - puts the Roadmap submodule on sys.path for `server.*`
from engine.tests.action_lab import channels as ch
from engine.tests.action_lab.arms import ACTION_IDS, Arm, select
from engine.tests.action_lab.metrics import analyse, render_row, write_metrics
from engine.tests.motion_eval.package import PackageWriter
from engine.tests.motion_eval.replay import upload_avatar, wait_for_worker

log = logging.getLogger("action_lab.run")

SR = 24000
FPS = 20
RESOLUTION = "256x416"
# The shipped cheek rest holds 4 stages (3.2 s); a control arm burns the same
# 3.2 s of timeline so its drift is comparable.
CONTROL_WINDOW_SEC = 3.2
LANDMARK_PY = Path(__file__).with_name("signals.py")
LANDMARK_PYTHON = Path("/data/dh-engine-lab/action-lab/venv-eval/bin/python")
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VOICE = Path(__file__).resolve().parents[2] / "assets" / "voice.wav"


async def run_arm(
    *,
    arm: Arm,
    url: str,
    avatar_id: str,
    out_dir: Path,
    warm_timeout: float = 420.0,
    resolution: str = RESOLUTION,
    speak: bool = False,
    voice: str = "",
    label: str = "",
    worker_plan: bool = False,
    chunk_schedule: str = "1,2,4",
) -> Path:
    from server.avatar.live import AvatarLive
    from server.avatar.liveact_client import (
        FRAME_END_INDEX,
        FRAME_HEADER,
        FRAME_HEADER_SIZE,
        LiveActClient,
    )
    from engine import listen_style
    from engine.tests.motion_eval.replay import load_pcm, trim_silence

    client = LiveActClient(
        url,
        avatar_id,
        variant="V",
        resolution=resolution,
        stage1_audio_frames=29,
        chunk_schedule=chunk_schedule,
        prompt=listen_style.REST_PROMPT,
    )
    frames: list[tuple[float, str, int, Optional[int], bytes]] = []
    events: list[dict[str, Any]] = []
    state: dict[str, Any] = {
        "t0": time.monotonic(),
        "ready": False,
        "chunks": 0,
        "indices": set(),
        "video_sec": 0.0,
        "last_pts_ms": None,
    }

    async def send_json(message: dict) -> None:
        if not state["ready"]:
            return
        if str(message.get("type") or "") != "avatar_chunk":
            return
        # One stage emits two chunk events (the 4-frame tail of the previous
        # stage and the 12-frame head of the new one) under the same index.  A
        # stage is an index, not an event: counting events made every wait half
        # as long as asked, which cut the action window short.
        index = message.get("index")
        if index not in state["indices"]:
            state["indices"].add(index)
            state["chunks"] += 1
        state["video_sec"] = float(message.get("video_sec") or state["video_sec"])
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
        if not state["ready"] or len(record) < FRAME_HEADER_SIZE:
            return
        _, index, pts_ms, _, _, _ = FRAME_HEADER.unpack_from(record, 0)
        if index == FRAME_END_INDEX:
            return
        state["last_pts_ms"] = int(pts_ms)
        frames.append(
            (
                time.monotonic() - state["t0"],
                run_id,
                int(index),
                int(pts_ms),
                record[FRAME_HEADER_SIZE:],
            )
        )

    async def wait_video(seconds: float, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while state["video_sec"] < seconds:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"video clock stuck at {state['video_sec']:.2f}s "
                    f"(wanted {seconds:.2f}s)"
                )
            await asyncio.sleep(0.1)

    async def wait_chunks(count: int, *, timeout: float) -> None:
        target = state["chunks"] + int(count)
        deadline = time.monotonic() + timeout
        while state["chunks"] < target:
            if time.monotonic() > deadline:
                raise TimeoutError(f"only {state['chunks']} of {target} stages arrived")
            await asyncio.sleep(0.05)

    def note(kind: str, **fields: Any) -> None:
        events.append(
            {
                "kind": kind,
                "t": round(time.monotonic() - state["t0"], 4),
                "video_sec": round(state["video_sec"], 3),
                # Command time in the viewer's clock: the PTS of the newest
                # frame already emitted.  The worker generates ahead of that, so
                # a prompt lands one to two stages later; the metrics find the
                # rise instead of trusting this number.
                "cmd_pts_sec": (
                    None
                    if state["last_pts_ms"] is None
                    else round(state["last_pts_ms"] / 1000.0, 3)
                ),
                **fields,
            }
        )

    async def on_playback_start() -> None:
        note("playback")

    live = AvatarLive(
        client,
        sr=SR,
        fps=FPS,
        sid=f"lab-{arm.name}",
        send_json=send_json,
        send_bytes=send_bytes,
        # No speech is played in a gesture arm: the gesture itself is the only
        # thing under test, so the playback hook only records when it happens.
        on_playback_start=on_playback_start,
    )

    window_sec: Optional[float] = None
    run_id = ""
    # Production gestures fire while the reply is playing, and the fallback pose
    # then depends on the reply being audible (``motion.after_pose``).  Without
    # speech the arms are exercised in a condition that never happens in
    # production, so an arm can ask for it.
    reply_pcm = b""
    if speak:
        source = Path(voice) if voice else Path(DEFAULT_VOICE)
        reply_pcm = trim_silence(load_pcm(source))[: int(6.0 * SR) * 2]

    async def start_reply() -> None:
        play_q: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        await live.begin_turn(play_q)
        await live.feed(reply_pcm)
        await play_q.put(reply_pcm)
        await play_q.put(None)
        await live.end_turn()

    try:
        await live.ensure_started()
        run_id = live.run_id
        # Full-phase warmup on the 416x720 dual-card worker can exceed the
        # gateway's 45 s first-frame deadline after a cold restart. The lab
        # explicitly waits for generation, bounded by its own warmup budget.
        warm_deadline = time.monotonic() + warm_timeout
        while not live._mark_warm_if_ready():
            if not live.alive or time.monotonic() > warm_deadline:
                raise TimeoutError("worker did not generate its warmup frames")
            await asyncio.sleep(0.2)
        state["ready"] = True
        frames.clear()
        await wait_video(arm.prelude_sec, timeout=180.0)
        if reply_pcm:
            events.append(
                {
                    "kind": "reply",
                    "t": round(time.monotonic() - state["t0"], 4),
                    "video_sec": round(state["video_sec"], 3),
                    "seconds": round(len(reply_pcm) / 2 / SR, 2),
                }
            )
            await start_reply()
        if arm.control:
            # Same timeline as a gesture arm, no prompt: whatever changes here is
            # drift the run has on its own.
            await wait_video(state["video_sec"] + CONTROL_WINDOW_SEC, timeout=90.0)
            window_sec = round(state["video_sec"], 3)
            note("window_end", stages=0)
        else:
            note(
                "commanded",
                phase=0,
                stages=arm.stages,
                after_name=arm.after_name,
                prompt=arm.text[:200],
            )
            if arm.burst:
                # The engine's turn burst does this at the reply opening, which is
                # also where the gesture fires: the first blocks of the window
                # become 0.2-0.4 s instead of 0.8 s.
                try:
                    await client.request_chunk_burst(
                        live.run_id, live.turn_seq, chunks=arm.burst
                    )
                    note("burst", chunks=list(arm.burst))
                except Exception as exc:  # noqa: BLE001 - a burst is best effort
                    log.warning("[%s] chunk burst refused: %s", arm.name, exc)
            if worker_plan:
                from engine import avatar_actions as aa, motion
                spec = aa.GESTURES.get(arm.action)
                if spec is None:
                    release, release_stages = aa.custom_release(arm.text)
                    spec = aa.Gesture(
                        arm.text, aa.CUSTOM_SECONDS, needs_release=True,
                        release=release, release_stages=release_stages,
                    )
                phases = aa.plan_phases(live, spec)
                after = motion.SPEAK_PROMPT if reply_pcm else aa.terminal_pose(live)
                command_id = str(time.time_ns())
                await aa.submit_plan(client, live.run_id, phases, after, arm.skip, command_id)
                note("plan", command_id=command_id, phases=phases, after=after)
                deadline = time.monotonic() + 120
                while True:
                    status = await aa.read_plan(client, live.run_id)
                    if status.get("command_id") == command_id and status.get("terminal"):
                        if live.video_frames >= int(status["end_index"]):
                            note("plan_terminal", **status)
                            break
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"worker plan did not finish: {status}")
                    await asyncio.sleep(0.1)
            elif arm.phases:
                # A scripted window: each phase gets exactly its own blocks, so
                # the release can happen while the action window is still open.
                for index, (prompt, blocks) in enumerate(arm.phases):
                    if index:
                        note(
                            "phase",
                            phase=index,
                            stages=blocks,
                            prompt=prompt[:200],
                        )
                    await client.set_prompt(live.run_id, prompt)
                    await wait_chunks(blocks, timeout=120.0)
                await client.set_prompt(live.run_id, arm.after)
            else:
                await client.set_prompt(
                    live.run_id, arm.text, stages=arm.stages, after=arm.after,
                    skip=arm.skip,
                )
                # The worker counts its own stages and reverts to `after` by
                # itself; one extra stage means the window is definitely over.
                await wait_chunks(arm.stages + 1, timeout=120.0)
            window_sec = round(state["video_sec"], 3)
            note("window_end", stages=arm.stages)
            if not worker_plan and arm.settle and arm.settle != arm.after:
                await wait_chunks(arm.settle_after_chunks, timeout=60.0)
                note("settle", prompt=arm.settle[:200], stages=arm.settle_stages)
                if arm.settle_stages:
                    # The shipped gesture release is a window the worker counts
                    # and then falls back to ``after`` by itself.
                    await client.set_prompt(
                        live.run_id, arm.settle, stages=arm.settle_stages,
                        after=arm.after,
                    )
                else:
                    await client.set_prompt(live.run_id, arm.settle)
        await wait_video(state["video_sec"] + arm.tail_sec, timeout=120.0)
    finally:
        await live.close()
    log.info("[%s] closed run %s with %d frames", arm.name, run_id, len(frames))

    # ``label`` carries the repeat index: without it every repeat of an arm
    # overwrote the previous package and the noise floor could not be measured.
    package_dir = out_dir / (label or arm.name)
    offset = frames[0][0] if frames else 0.0
    meta = {
        "kind": "action_lab",
        "worker_plan": worker_plan,
        "arm": asdict(arm),
        "arm_name": label or arm.name,
        "gesture": arm.action,
        "fps": FPS,
        "resolution": resolution,
        "worker": url,
        "avatar_id": avatar_id,
        "run_id": run_id,
        "window_end_video_sec": window_sec,
        "frames": len(frames),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with PackageWriter(package_dir, meta) as writer:
        for at, run, index, pts_ms, jpeg in frames:
            writer.add_frame(t=at - offset, run=run, index=index, pts_ms=pts_ms, jpeg=jpeg)
        for event in events:
            event = dict(event)
            if isinstance(event.get("t"), float):
                event["t"] = round(event["t"] - offset, 4)
            writer.add_event(**event)
    log.info("[%s] wrote %s frames to %s", arm.name, len(frames), package_dir)
    return package_dir


def events_of(package_dir: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (Path(package_dir) / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def event_media(package_dir: str | Path, kind: str) -> Optional[float]:
    """Media time of the last event of ``kind``, in seconds."""
    found = [
        float(event["cmd_pts_sec"])
        for event in events_of(package_dir)
        if event.get("kind") == kind and event.get("cmd_pts_sec") is not None
    ]
    return found[-1] if found else None


def anchor_times(package_dir: str | Path) -> tuple[float, Optional[float]]:
    """The gesture command and the end of its window, both in media seconds."""
    command = event_media(package_dir, "commanded")
    window_end = event_media(package_dir, "window_end")
    if command is None:
        if window_end is None:
            raise ValueError(f"{package_dir}: no anchored event recorded")
        # Control arm: it has no gesture, and the window end is its anchor.
        return window_end, window_end
    return command, window_end


def landmark_pass(package_dir: Path, *, cmd_sec: float, window_end_sec: Optional[float]) -> dict:
    """Run the MediaPipe signal extractor in the lab venv; skip if it is absent."""
    if not LANDMARK_PYTHON.exists():
        log.warning("no landmark venv at %s; skipping signal extraction", LANDMARK_PYTHON)
        return {}
    command = [
        str(LANDMARK_PYTHON),
        str(LANDMARK_PY),
        "--package",
        str(package_dir),
        "--scale",
        "2.0",
        "--cmd-sec",
        str(cmd_sec),
        "--out",
        str(package_dir / "signals.json"),
    ]
    result = subprocess.run(command, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        log.warning(
            "[%s] signal pass failed: %s", package_dir.name, result.stderr[-400:]
        )
        return {}
    try:
        return json.loads((package_dir / "signals.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("[%s] signal output unreadable: %s", package_dir.name, exc)
        return {}


async def main(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = select(args.gesture, args.arms)
    if not args.dry_run:
        # A worker that is still warming refuses the connection rather than
        # answering health, so retry instead of starting the first arm against a
        # socket that is not there yet.
        deadline = time.monotonic() + args.warm_timeout
        while True:
            if await wait_for_worker(args.url, timeout=args.warm_timeout):
                break
            if time.monotonic() > deadline:
                raise SystemExit(
                    f"worker at {args.url} did not answer within {args.warm_timeout:.0f}s"
                )
            log.info("worker not up yet; waiting")
            await asyncio.sleep(10.0)
    avatar_id = args.avatar_id or await upload_avatar(args.url, Path(args.avatar))
    log.info("avatar %s, %d arm(s) on %s", avatar_id, len(arms), args.url)

    rows: list[str] = []
    entries: list[dict] = []
    failures: list[str] = []
    control: dict[str, dict[str, float]] = {}
    for repeat in range(args.repeat):
        for arm in arms:
            name = arm.name if repeat == 0 else f"{arm.name}_r{repeat + 1}"
            log.info("=== %s ===", name)
            try:
                package_dir = await run_arm(
                    arm=arm,
                    url=args.url,
                    avatar_id=avatar_id,
                    out_dir=out_dir,
                    warm_timeout=args.warm_timeout,
                    resolution=args.resolution,
                    speak=args.speak,
                    voice=args.voice,
                    label=name,
                    worker_plan=args.worker_plan,
                )
            except Exception as exc:  # noqa: BLE001 - one bad arm must not kill the batch
                log.error("[%s] failed: %s", name, exc)
                failures.append(f"{name}: {exc}")
                continue
            cmd_sec, window_end_sec = anchor_times(package_dir)
            metrics = analyse(package_dir, cmd_pts_sec=cmd_sec)
            metrics["arm"] = name
            metrics["repeat"] = repeat
            write_metrics(package_dir, metrics)
            signals = {} if args.defer_analysis else landmark_pass(
                package_dir, cmd_sec=cmd_sec, window_end_sec=window_end_sec
            )
            line = render_row(metrics)
            if signals:
                if arm.control:
                    control = ch.control_thresholds(
                        package_dir, cmd_sec=cmd_sec, window_end_sec=window_end_sec
                    )
                verdict = ch.analyse_arm(
                    package_dir,
                    action=arm.action,
                    cmd_sec=cmd_sec,
                    window_end_sec=window_end_sec,
                    control=control or None,
                )
                verdict["repeat"] = repeat
                (package_dir / "verdict.json").write_text(
                    json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                entries.append(verdict)
                line = ch.render_verdict(verdict)
            rows.append(line)
            print(line, flush=True)
            await asyncio.sleep(args.between_arms)

    print("\n== recovery ==")
    for row in rows:
        print(row)
    if entries:
        # Merge with an earlier batch in the same directory: two batches used to
        # overwrite each other's summary, which silently dropped one batch's
        # verdicts (seen when the ok batch ran before the thumbsup batch).
        merged: dict[str, dict] = {}
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            try:
                for item in json.loads(summary_path.read_text(encoding="utf-8")):
                    if isinstance(item, dict) and item.get("arm"):
                        merged[item["arm"]] = item
            except (OSError, ValueError):
                pass
        for item in entries:
            if item.get("arm"):
                merged[item["arm"]] = item
        summary_path.write_text(
            json.dumps(sorted(merged.values(), key=lambda item: item["arm"]),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {out_dir / 'summary.json'}")
    for failure in failures:
        print(f"FAILED {failure}")
    return 1 if failures else 0


def _hand_suffix(hands: dict) -> str:
    """The hand-side numbers, or a note that the hands were not visible."""
    if not hands:
        return "  [no landmark pass]"
    up = hands.get("hand_up_sec")
    linger = hands.get("linger_sec")
    ended = hands.get("hand_at_end_ratio")
    drift = hands.get("shot_drift") or {}
    return (
        f"  up={_fmt(up)} linger={_fmt(linger)} "
        f"endhand={_fmt(ended, 2)} drift_scale={_fmt(drift.get('scale'), 2)} "
        f"drift_dy={_fmt(drift.get('dy'), 2)}"
    )


def _fmt(value: Optional[float], places: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5012")
    parser.add_argument(
        "--resolution",
        default=RESOLUTION,
        help="the resolution the lab worker was started with (WxH); the worker "
        "rejects a run that asks for a different geometry",
    )
    parser.add_argument("--out", default="/data/dh-engine-lab/action-lab/arms")
    parser.add_argument(
        "--gesture",
        default="cheek",
        help="action id, or 'all' to sweep every mapped id plus one control arm; "
        f"known ids: {', '.join(ACTION_IDS)}",
    )
    parser.add_argument("--arms", default="all")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--between-arms", type=float, default=3.0)
    parser.add_argument("--warm-timeout", type=float, default=420.0)
    parser.add_argument(
        "--avatar",
        default=str(Path(__file__).resolve().parents[2] / "assets" / "avatar.jpeg"),
    )
    parser.add_argument("--avatar-id", default="")
    parser.add_argument(
        "--speak",
        action="store_true",
        help="play a reply under the gesture, the way production always does",
    )
    parser.add_argument("--defer-analysis", action="store_true", help="record first; run landmark analysis separately")
    parser.add_argument("--worker-plan", action="store_true", help="execute the bounded production worker plan")
    parser.add_argument("--voice", default=str(DEFAULT_VOICE))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="skip the idle check before uploading the avatar",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(parse_args())))
