#!/usr/bin/env python3
"""把合成的印地语用户音按真实麦克风时序灌进 /ws，观察回合节奏。

上行与浏览器相同：16 kHz mono int16，每帧 80 ms，空闲也持续送静音。
用来抓误切、该接不接、插话是否生效，而不是只测文本通路。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import websockets

FRAME_MS = 80
SR = 16000
FRAME = SR * FRAME_MS // 1000  # 1280


def trim_silence(pcm: np.ndarray, thresh: int = 220, pad_ms: int = 48) -> np.ndarray:
    """去掉合成音头尾静音，避免句中停顿场景被 TTS 尾巴提前 ARMED。"""
    if pcm.size == 0:
        return pcm
    voiced = np.where(np.abs(pcm.astype(np.int32)) >= thresh)[0]
    if voiced.size == 0:
        return pcm
    pad = int(SR * pad_ms / 1000)
    start = max(0, int(voiced[0]) - pad)
    end = min(pcm.size, int(voiced[-1]) + 1 + pad)
    return pcm[start:end]


def resample_24k_to_16k(pcm: bytes) -> np.ndarray:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return x.astype(np.int16)
    n_out = max(1, int(round(x.size * SR / 24000)))
    idx = np.linspace(0, x.size - 1, n_out)
    return np.interp(idx, np.arange(x.size), x).astype(np.int16)


def synth_chatterbox(base: str, text: str, spk: str, cache: Path) -> np.ndarray:
    key = hashlib.sha1(f"{spk}\t{text}".encode()).hexdigest()[:16]
    path = cache / f"{key}.s16"
    if path.exists() and path.stat().st_size > 0:
        return np.frombuffer(path.read_bytes(), dtype=np.int16)
    req = urllib.request.Request(
        f"{base.rstrip('/')}/tts",
        data=json.dumps({"text": text, "spk_id": spk, "emotion": "calm"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        raw = r.read()
    audio = resample_24k_to_16k(raw)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio.tobytes())
    return audio


@dataclass
class Event:
    t: float
    kind: str
    data: dict


@dataclass
class SceneResult:
    scene_id: str
    ok: bool
    detail: str
    commits: int = 0
    interrupts: int = 0
    asr_finals: list[str] = field(default_factory=list)
    commit_reasons: list[str] = field(default_factory=list)
    speech_end_to_commit_ms: Optional[float] = None
    metrics: dict = field(default_factory=dict)


class ReplayClient:
    def __init__(self, ws):
        self.ws = ws
        self.t0 = time.monotonic()
        self.events: list[Event] = []
        self._pending: list[np.ndarray] = []
        self._closed = False
        self.hello: dict = {}
        self._playback_task: Optional[asyncio.Task] = None

    def now(self) -> float:
        return time.monotonic() - self.t0

    def queue(self, pcm: np.ndarray):
        if pcm.size:
            self._pending.append(np.ascontiguousarray(pcm, dtype=np.int16))

    def note(self, kind: str, data: dict | None = None):
        self.events.append(Event(self.now(), kind, data or {}))

    async def send_json(self, obj: dict):
        await self.ws.send(json.dumps(obj, ensure_ascii=False))

    async def pump(self):
        silent = np.zeros(FRAME, dtype=np.int16)
        buf = np.zeros(0, dtype=np.int16)
        while not self._closed:
            tick = time.monotonic()
            while buf.size < FRAME and self._pending:
                buf = np.concatenate([buf, self._pending.pop(0)])
            if buf.size >= FRAME:
                frame, buf = buf[:FRAME], buf[FRAME:]
            else:
                frame = silent
            await self.ws.send(frame.tobytes())
            wait = FRAME_MS / 1000 - (time.monotonic() - tick)
            if wait > 0:
                await asyncio.sleep(wait)

    async def recv_loop(self):
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                kind = msg.get("type") or ""
                if kind in ("pcm", "avatar_chunk", "avatar_first_frame", "vad"):
                    if kind == "pcm":
                        self.note("pcm", {"sr": msg.get("sr")})
                    continue
                self.note(kind, msg)
                if kind == "avatar_stream_ready" and msg.get("run_id"):
                    await self.send_json({"type": "avatar_play_ready", "run_id": msg["run_id"]})
                elif kind == "bot_done":
                    sec = float(msg.get("audio_sec") or 1.6)
                    if self._playback_task and not self._playback_task.done():
                        self._playback_task.cancel()
                    self._playback_task = asyncio.create_task(self._ack_playback(sec))
                elif kind == "interrupt":
                    if self._playback_task and not self._playback_task.done():
                        self._playback_task.cancel()
        except websockets.ConnectionClosed:
            self.note("closed", {})
        finally:
            self._closed = True

    def since(self, t0: float, kinds: set[str]) -> list[Event]:
        return [e for e in self.events if e.t >= t0 and e.kind in kinds]

    def last(self, kind: str, after: float = 0.0) -> Optional[Event]:
        for e in reversed(self.events):
            if e.t >= after and e.kind == kind:
                return e
        return None

    async def _ack_playback(self, sec: float):
        try:
            await asyncio.sleep(min(max(sec, 0.4), 8.0) + 0.2)
            await self.send_json({"type": "playback_done"})
        except asyncio.CancelledError:
            return

    async def wait_listening(self, after: float, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._closed:
            for e in reversed(self.events):
                if e.t >= after and e.kind == "state" and (
                    e.data.get("state") or ""
                ).lower() == "listening":
                    return True
            await asyncio.sleep(0.05)
        return False

    async def wait_for(self, kinds: set[str], after: float, timeout: float) -> Optional[Event]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._closed:
            ev = None
            for e in reversed(self.events):
                if e.t >= after and e.kind in kinds:
                    ev = e
                    break
            if ev:
                return ev
            await asyncio.sleep(0.02)
        return None


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(n and n in text for n in needles)


async def _wait_commits(cli: ReplayClient, after: float, timeout: float) -> list[Event]:
    deadline = time.monotonic() + timeout
    commits: list[Event] = []
    while time.monotonic() < deadline:
        commits = [
            e for e in cli.since(after, {"action"})
            if e.data.get("name") == "COMMIT"
        ]
        if commits:
            return commits
        await asyncio.sleep(0.05)
    return commits


async def _play_clip(cli: ReplayClient, pcm: np.ndarray) -> None:
    cli.queue(pcm)
    await asyncio.sleep(pcm.size / SR + 0.02)


def _commit_reasons(cli: ReplayClient, after: float) -> list[str]:
    reasons = []
    for e in cli.since(after, {"state"}):
        r = e.data.get("reason") or ""
        if "eot" in r or "timeout" in r:
            reasons.append(r)
    return reasons[-4:]


async def run_scene(cli: ReplayClient, scene: dict[str, Any]) -> SceneResult:
    sid = scene["id"]
    mark = cli.now()
    cli.note("scene_start", {"id": sid})
    expect = scene["expect"]
    result = SceneResult(scene_id=sid, ok=False, detail="")

    if expect == "commit_once":
        await _play_clip(cli, scene["clips"][0]["pcm"])
        speech_end = cli.now()
        commits = await _wait_commits(cli, mark, scene.get("timeout", 12))
        if commits:
            await cli.wait_for({"asr_final"}, commits[0].t, 3.0)
        finals = [e.data.get("text") or "" for e in cli.since(mark, {"asr_final"})]
        metrics = cli.last("metrics", mark)
        result.commits = len(commits)
        result.asr_finals = finals
        if commits:
            result.speech_end_to_commit_ms = (commits[0].t - speech_end) * 1000
        if metrics:
            result.metrics = {
                k: metrics.data.get(k)
                for k in (
                    "speech_end_to_first_audio_ms",
                    "commit_to_first_audio_ms",
                    "audio_source",
                )
                if metrics.data.get(k) not in (None, "")
            }
        result.commit_reasons = _commit_reasons(cli, mark)
        needles = tuple(scene.get("asr_needles") or ())
        asr_ok = (
            scene.get("asr_optional")
            or (not needles)
            or any(_contains_any(t, needles) for t in finals)
        )
        max_ms = scene.get("max_commit_ms", 1500)
        lat_ok = (
            result.speech_end_to_commit_ms is not None
            and 0 <= result.speech_end_to_commit_ms <= max_ms
        )
        result.ok = result.commits >= 1 and asr_ok and lat_ok
        result.detail = (
            f"commits={result.commits} commit_ms={result.speech_end_to_commit_ms} "
            f"asr={finals!r} reasons={result.commit_reasons} metrics={result.metrics}"
        )
        done = await cli.wait_for({"bot_done"}, mark, scene.get("reply_timeout", 25))
        await cli.wait_listening(done.t if done else mark, 12)
        await asyncio.sleep(0.55)

    elif expect == "hold_then_one_commit":
        first, second = scene["clips"][0], scene["clips"][1]
        await _play_clip(cli, first["pcm"])
        await asyncio.sleep(first.get("pause_after_ms", 0) / 1000)
        gap_end = cli.now()
        early = [
            e for e in cli.since(mark, {"action"})
            if e.data.get("name") == "COMMIT" and e.t <= gap_end
        ]
        await _play_clip(cli, second["pcm"])
        speech_end = cli.now()
        await _wait_commits(cli, mark, scene.get("timeout", 14))
        await asyncio.sleep(0.55)
        commits = [
            e for e in cli.since(mark, {"action"})
            if e.data.get("name") == "COMMIT"
        ]
        if commits:
            await cli.wait_for({"asr_final"}, commits[-1].t, 3.0)
        finals = [e.data.get("text") or "" for e in cli.since(mark, {"asr_final"})]
        result.commits = len(commits)
        result.asr_finals = finals
        if commits:
            result.speech_end_to_commit_ms = (commits[0].t - speech_end) * 1000
        needles = tuple(scene.get("asr_needles") or ())
        asr_ok = (not needles) or any(_contains_any(t, needles) for t in finals)
        late = [e for e in commits if e.t >= gap_end - 0.01]
        result.ok = (not early) and len(late) == 1 and asr_ok
        result.detail = (
            f"early_cut={bool(early)} commits={result.commits} "
            f"commit_ms={result.speech_end_to_commit_ms} asr={finals!r} "
            f"reasons={_commit_reasons(cli, mark)}"
        )
        done = await cli.wait_for({"bot_done"}, mark, scene.get("reply_timeout", 25))
        await cli.wait_listening(done.t if done else mark, 12)
        await asyncio.sleep(0.55)

    elif expect == "barge_in":
        await _play_clip(cli, scene["clips"][0]["pcm"])
        speaking = await cli.wait_for({"bot_speaking"}, mark, scene.get("timeout", 20))
        if speaking is None:
            result.detail = "bot never started speaking"
            return result
        await asyncio.sleep(scene.get("barge_after_ms", 350) / 1000)
        barge = scene["clips"][1]["pcm"]
        barge_t = cli.now()
        await _play_clip(cli, barge)
        ev = await cli.wait_for({"interrupt"}, barge_t, 4.0)
        actions = [
            e for e in cli.since(barge_t, {"action"})
            if e.data.get("name") == "INTERRUPT"
        ]
        result.interrupts = 1 if ev or actions else 0
        result.ok = result.interrupts == 1
        dt = (ev.t - barge_t) * 1000 if ev else None
        result.detail = f"interrupt={result.ok} after_ms={dt} bot_speaking_at={speaking.t:.2f}"
        # 插话本身会变成下一轮用户话，先让它 COMMIT/回复完，避免污染后面的短接话。
        done = await cli.wait_for({"bot_done"}, barge_t, scene.get("reply_timeout", 25))
        await cli.wait_listening(done.t if done else barge_t, 12)
        await asyncio.sleep(0.55)

    elif expect == "one_commit_after_end":
        pcm = scene["clips"][0]["pcm"]
        play_start = cli.now()
        await _play_clip(cli, pcm)
        speech_end = cli.now()
        early = [
            e for e in cli.since(mark, {"action"})
            if e.data.get("name") == "COMMIT" and e.t < speech_end - 0.08
        ]
        commits = await _wait_commits(cli, mark, scene.get("timeout", 16))
        if commits:
            await cli.wait_for({"asr_final"}, commits[0].t, 3.0)
        finals = [e.data.get("text") or "" for e in cli.since(mark, {"asr_final"})]
        result.commits = len(commits)
        result.asr_finals = finals
        if commits:
            result.speech_end_to_commit_ms = (commits[0].t - speech_end) * 1000
        needles = tuple(scene.get("asr_needles") or ())
        asr_ok = (not needles) or any(_contains_any(t, needles) for t in finals)
        max_ms = scene.get("max_commit_ms", 1500)
        lat_ok = (
            result.speech_end_to_commit_ms is not None
            and 0 <= result.speech_end_to_commit_ms <= max_ms
        )
        result.ok = (not early) and result.commits == 1 and asr_ok and lat_ok
        result.detail = (
            f"early_cut={bool(early)} play={speech_end - play_start:.2f}s "
            f"commits={result.commits} commit_ms={result.speech_end_to_commit_ms} "
            f"asr={finals!r} reasons={_commit_reasons(cli, mark)}"
        )
        done = await cli.wait_for({"bot_done"}, mark, scene.get("reply_timeout", 30))
        await cli.wait_listening(done.t if done else mark, 12)
        await asyncio.sleep(0.55)

    elif expect == "consecutive_turns":
        turns_ok = 0
        details = []
        for i, clip in enumerate(scene["clips"]):
            turn_mark = cli.now()
            await _play_clip(cli, clip["pcm"])
            speech_end = cli.now()
            commits = await _wait_commits(cli, turn_mark, scene.get("timeout", 12))
            finals = [e.data.get("text") or "" for e in cli.since(turn_mark, {"asr_final"})]
            needles = tuple(clip.get("asr_needles") or scene.get("asr_needles") or ())
            asr_ok = (
                clip.get("asr_optional")
                or (not needles)
                or any(_contains_any(t, needles) for t in finals)
            )
            commit_ms = (commits[0].t - speech_end) * 1000 if commits else None
            ok = bool(commits) and asr_ok
            turns_ok += int(ok)
            details.append(
                f"t{i + 1}: commits={len(commits)} commit_ms={commit_ms} "
                f"asr={finals!r} ok={ok}"
            )
            done = await cli.wait_for({"bot_done"}, turn_mark, scene.get("reply_timeout", 25))
            await cli.wait_listening(done.t if done else turn_mark, 12)
            await asyncio.sleep(0.55)
        result.commits = turns_ok
        result.ok = turns_ok == len(scene["clips"])
        result.detail = "; ".join(details)

    else:
        result.detail = f"unknown expect {expect}"

    cli.note("scene_end", {"id": sid, "ok": result.ok})
    return result


SCENES = [
    {
        "id": "complete_weather",
        "expect": "commit_once",
        "max_commit_ms": 1200,
        "asr_needles": ("मौसम", "अच्छा"),
        "clips": [{"text": "आज मौसम बहुत अच्छा है।", "pause_after_ms": 0}],
    },
    {
        "id": "mid_pause_to",
        "expect": "hold_then_one_commit",
        "asr_needles": ("बारिश", "घर"),
        "clips": [
            {"text": "अगर कल बारिश हुई तो", "pause_after_ms": 450},
            {"text": "हम घर पर रहेंगे।", "pause_after_ms": 0},
        ],
    },
    {
        "id": "barge_during_reply",
        "expect": "barge_in",
        "barge_after_ms": 400,
        "clips": [
            {"text": "आपका नाम क्या है?", "pause_after_ms": 0},
            {"text": "रुको एक सेकंड।", "pause_after_ms": 0},
        ],
    },
    {
        "id": "short_ack",
        "expect": "commit_once",
        "max_commit_ms": 1600,
        "asr_optional": True,
        "asr_needles": ("ठीक", "हाँ", "हां", "जी"),
        "clips": [{"text": "ठीक है।", "pause_after_ms": 0}],
    },
    {
        "id": "hanging_aur",
        "expect": "hold_then_one_commit",
        "asr_needles": ("जाऊँगा", "बाजार"),
        "clips": [
            {"text": "कल मैं जाऊँगा और", "pause_after_ms": 500},
            {"text": "फिर बाजार जाऊँगा।", "pause_after_ms": 0},
        ],
    },
    {
        "id": "short_haan",
        "expect": "commit_once",
        "max_commit_ms": 1400,
        "asr_optional": True,
        "asr_needles": ("हाँ", "हां", "जी"),
        "clips": [{"text": "हाँ।", "pause_after_ms": 0}],
    },
    {
        "id": "long_family",
        "expect": "one_commit_after_end",
        "max_commit_ms": 2200,
        "timeout": 18,
        "asr_needles": ("परिवार", "सदस्य"),
        "clips": [{
            "text": (
                "मेरे परिवार में चार सदस्य हैं और हम सब मुंबई में रहते हैं, "
                "सप्ताहांत पर हम साथ में बाजार जाते हैं।"
            ),
            "pause_after_ms": 0,
        }],
    },
    {
        "id": "mid_pause_english",
        "expect": "hold_then_one_commit",
        "asr_needles": ("also", "have", "people", "family", "भी", "परिवार"),
        "clips": [
            {"text": "I also have", "pause_after_ms": 450},
            {"text": "four people in my family.", "pause_after_ms": 0},
        ],
    },
    {
        "id": "mid_pause_long_gap",
        "expect": "hold_then_one_commit",
        "asr_needles": ("बारिश", "घर"),
        "clips": [
            {"text": "अगर कल बारिश हुई तो", "pause_after_ms": 750},
            {"text": "हम घर पर रहेंगे।", "pause_after_ms": 0},
        ],
    },
    {
        "id": "consecutive_three",
        "expect": "consecutive_turns",
        "clips": [
            {"text": "नमस्ते, आप कौन हैं?", "asr_needles": ("नमस्ते", "Namaste", "कौन", "आप")},
            {"text": "आज मौसम कैसा है?", "asr_needles": ("मौसम", "मोस", "आज", "केसा", "कैसा")},
            {"text": "धन्यवाद।", "asr_needles": ("धन्यवाद", "शुक्रिया"), "asr_optional": True},
        ],
    },
]


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws?lang=hi")
    ap.add_argument("--tts", default="http://127.0.0.1:8005")
    ap.add_argument("--spk", default="spk_hindi_video_783e")
    ap.add_argument("--cache", default="/tmp/roadmap-hi-replay")
    ap.add_argument("--only", default="", help="comma-separated scene ids")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    scenes = [s for s in SCENES if not only or s["id"] in only]
    cache = Path(args.cache)
    print("synthesize user clips…")
    for scene in scenes:
        for clip in scene["clips"]:
            pcm = trim_silence(synth_chatterbox(args.tts, clip["text"], args.spk, cache))
            clip["pcm"] = pcm
            print(f"  {clip['text']!r}  {pcm.size / SR:.2f}s")

    print(f"connect {args.url}")
    async with websockets.connect(args.url, max_size=32 << 20) as ws:
        first = json.loads(await ws.recv())
        if first.get("type") == "busy":
            print("BUSY", first.get("message"))
            return 2
        if first.get("type") != "hello":
            print("unexpected hello", first)
            return 2
        cli = ReplayClient(ws)
        cli.hello = first
        comps = first.get("components") or {}
        print(
            "hello",
            first.get("sid"),
            "text_eot=", comps.get("text_eot"),
            "smart_turn=", comps.get("smart_turn"),
            "asr=", comps.get("asr"),
        )
        turn_cfg = first.get("turn_cfg") or {}
        print(
            "turn",
            {k: turn_cfg[k] for k in (
                "vad_silence_ms", "hard_timeout_ms", "eot_threshold",
                "single_evidence_eot", "interrupt_min_speech_ms",
                "incomplete_grace_ms", "armed_max_ms",
            ) if k in turn_cfg},
        )
        pump = asyncio.create_task(cli.pump())
        recv = asyncio.create_task(cli.recv_loop())
        await asyncio.sleep(0.5)
        results: list[SceneResult] = []
        try:
            for scene in scenes:
                print(f"\n=== {scene['id']} ===")
                res = await run_scene(cli, scene)
                results.append(res)
                print(("PASS" if res.ok else "FAIL"), res.detail)
        finally:
            cli._closed = True
            recv.cancel()
            pump.cancel()
            for t in (recv, pump):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass

    print("\n======== summary ========")
    failed = 0
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL':4}  {r.scene_id:22}  {r.detail}")
        failed += 0 if r.ok else 1
    print(f"{len(results) - failed}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
