"""Generate same-voice listening comparisons through the real session/TTS path.

The LLM is a deterministic streaming fixture so every arm says the same words.
The model, reference encoding, HTTP facade and session audio path are real.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import time
import wave

import numpy as np

from engine import app  # noqa: F401 - install the gateway hooks
from engine import tts_delivery, tts_emotion
from server.config import Config, ModelCfg
from server.session import Components, Session
from server.tts.cosyvoice_client import CosyVoiceClient

CASES = [
    ("chat", "calm", [("natural", "今天忙了一天吧。"),
                       ("curious", "现在想歇会儿，还是想找我聊聊天？")]),
    ("comfort", "gentle", [("gentle", "准备了这么久，没赶上确实挺可惜的。"),
                            ("encouraging", "不过，我们还有机会。"),
                            ("natural", "先歇一会儿，明天再想办法吧。")]),
    ("goodnews", "happy", [("happy", "真的啊，你终于拿到录取通知了！"),
                           ("gentle", "这段时间辛苦了。"),
                           ("curious", "打算怎么庆祝一下？")]),
]


def write_wav(path: Path, pcm: bytes, rate: int):
    if not pcm or len(pcm) % 2:
        raise ValueError("expected nonempty PCM16 audio")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(pcm)


class Socket:
    def __init__(self):
        self.messages = []
        self.pcm = bytearray()
        self.started = time.monotonic()
        self.first_ms = None

    async def send_text(self, data):
        row = json.loads(data)
        if row.get("type") == "pcm":
            if self.first_ms is None:
                self.first_ms = (time.monotonic() - self.started) * 1000
            self.pcm.extend(base64.b64decode(row["data"]))
        else:
            self.messages.append(row)


class FixtureLLM:
    def __init__(self, text):
        self.text = text

    async def stream(self, messages):
        for offset in range(0, len(self.text), 3):
            yield self.text[offset:offset + 3]
            await asyncio.sleep(0)


async def probe(args):
    args.output.mkdir(parents=True, exist_ok=True)
    client = CosyVoiceClient(args.url)
    await client.probe()
    state = tts_emotion._state(client)
    if not state.is_voxcpm() or not state.independent_fragments() or state.has_transcript(args.speaker):
        raise ValueError("choose a known reference-only VoxCPM Omni speaker")
    requests = []

    async def record(request):
        if request.url.path == "/tts":
            requests.append(json.loads(request.content))

    client.client.event_hooks["request"] = [record]
    results = []
    try:
        for run in range(args.runs):
            for case, emotion, segments in CASES:
                text = "".join(line for _, line in segments)
                for arm in ("baseline", "natural", "segmented", "inline_experimental"):
                    os.environ["DH_TTS_NATURAL_SPEECH"] = "0" if arm == "baseline" else "1"
                    os.environ["DH_TTS_SEGMENT_DELIVERY"] = "1" if arm == "segmented" else "0"
                    requests.clear()
                    state.pinned.clear()
                    socket = Socket()
                    if arm == "inline_experimental":
                        raw = "".join(f"({tts_delivery.STYLES[style]}){line}" for style, line in segments)
                        chunks = []
                        async for chunk in client.synth(raw, spk_id=args.speaker, emotion=emotion):
                            if socket.first_ms is None:
                                socket.first_ms = (time.monotonic() - socket.started) * 1000
                            chunks.append(chunk)
                        socket.pcm.extend(b"".join(chunks))
                        llm_text = None
                    else:
                        body = "".join(f"<delivery={style}>{line}" for style, line in segments) if arm == "segmented" else text
                        llm_text = f"[emo={emotion} act=none]\n" + body
                        cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk=args.speaker,
                                                     lang="zh", system_prompt="Speak conversational Chinese."))
                        session = Session(socket, cfg, Components(lambda: None, lambda: None,
                                                                 FixtureLLM(llm_text), client), "delivery-probe")
                        session._translate_later = lambda *a: None
                        session._flush_translations = lambda: None
                        try:
                            await session._run_reply("Continue the conversation.", None)
                            actual = session.history[-1]["content"].strip()
                            if actual != text or any("<delivery" in json.dumps(row) for row in socket.messages):
                                raise AssertionError("delivery leaked into subtitles/history or spoken text changed")
                        finally:
                            if session._bot_done_timer is not None:
                                session._bot_done_timer.cancel()
                                await asyncio.gather(session._bot_done_timer, return_exceptions=True)
                    elapsed = (time.monotonic() - socket.started) * 1000
                    pcm = bytes(socket.pcm)
                    path = args.output / f"{case}-{arm}-{run + 1}.wav"
                    write_wav(path, pcm, client.sample_rate)
                    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
                    rms = float(np.sqrt(np.mean(samples ** 2)))
                    row = {"case": case, "arm": arm, "run": run + 1, "file": str(path.resolve()),
                           "text": text, "llm_fixture": llm_text, "requests": list(requests),
                           "first_pcm_ms": round(socket.first_ms or 0, 1), "elapsed_ms": round(elapsed, 1),
                           "audio_sec": round(len(samples) / client.sample_rate, 3),
                           "rms": round(rms, 6), "clipping_fraction": float(np.mean(np.abs(samples) >= .999)),
                           "events": socket.messages}
                    results.append(row)
                    (args.output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
                    print(json.dumps({k: row[k] for k in ("case", "arm", "run", "file", "first_pcm_ms", "audio_sec", "rms")}, ensure_ascii=False), flush=True)
    finally:
        await client.aclose()


async def probe_llm(args):
    from engine.platform_assets import ensure_emotion_speakers
    from server.llm.qwen_client import QwenClient

    args.output.mkdir(parents=True, exist_ok=True)
    tts = CosyVoiceClient(args.url)
    await tts.probe()
    state = tts_emotion._state(tts)
    if not state.is_voxcpm() or not state.independent_fragments() or state.has_transcript(args.speaker):
        raise ValueError("choose a known reference-only VoxCPM Omni speaker")
    before = (await tts.client.get(args.url + "/speakers")).json()["speakers"]
    raw = (Path(__file__).parents[1] / "assets/voice_ref.wav").read_bytes()
    clone = await tts.clone(raw, prompt_text="", name="Local delivery validation", spk_id="delivery_probe_clone")
    variants = await ensure_emotion_speakers(tts, clone["id"], raw, "Local delivery validation")
    after = (await tts.client.get(args.url + "/speakers")).json()["speakers"]
    if variants or len(after) - len(before) not in {0, 1}:
        raise AssertionError("Omni cloning unexpectedly created emotion speakers")
    (args.output / "clone-check.json").write_text(json.dumps({
        "speaker": clone["id"], "reference_only": not bool(clone.get("prompt_text")),
        "emotion_speakers": variants, "speakers_before": len(before), "speakers_after": len(after),
    }, ensure_ascii=False, indent=2))
    llm = QwenClient(args.llm_url, "gemma-4-26B-A4B-it", max_tokens=384)
    results = []
    prompts = [("chat", "今天忙了一天，现在终于能坐下来歇会儿了。"),
               ("comfort", "准备了半个月，面试还是没过，感觉白忙了。"),
               ("goodnews", "我终于拿到心仪学校的录取通知了！")]
    os.environ["DH_TTS_SEGMENT_DELIVERY"] = "1"
    os.environ["DH_TTS_NATURAL_SPEECH"] = "1"
    try:
        for case, user in prompts:
            raw_deltas, requests = [], []

            class RecordingLLM:
                async def stream(self, messages):
                    async for delta in llm.stream(messages):
                        raw_deltas.append(delta)
                        yield delta

            async def record(request):
                if request.url.path == "/tts":
                    requests.append(json.loads(request.content))

            tts.client.event_hooks["request"] = [record]
            socket = Socket()
            cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk=args.speaker, lang="zh"))
            session = Session(socket, cfg, Components(lambda: None, lambda: None, RecordingLLM(), tts), "real-llm-probe")
            session._translate_later = lambda *a: None
            session._flush_translations = lambda: None
            try:
                await session._run_reply(user, None)
                path = args.output / f"real-llm-{case}.wav"
                write_wav(path, bytes(socket.pcm), tts.sample_rate)
                if any("<delivery" in json.dumps(row) for row in socket.messages):
                    raise AssertionError("delivery leaked into session messages")
                row = {"case": case, "user": user, "raw_llm": "".join(raw_deltas),
                       "text": session.history[-1]["content"], "file": str(path.resolve()),
                       "requests": requests, "first_pcm_ms": socket.first_ms,
                       "audio_sec": len(socket.pcm) / (2 * tts.sample_rate)}
                results.append(row)
                (args.output / "real-llm-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
                print(json.dumps(row, ensure_ascii=False), flush=True)
            finally:
                if session._bot_done_timer is not None:
                    session._bot_done_timer.cancel()
                    await asyncio.gather(session._bot_done_timer, return_exceptions=True)
    finally:
        await tts.aclose()
        await llm.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18105")
    parser.add_argument("--speaker", default="delivery_lab")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llm-url", help="also probe a real Gemma 4 OpenAI-compatible endpoint")
    parser.add_argument("--llm-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    if args.llm_only and not args.llm_url:
        parser.error("--llm-only requires --llm-url")
    if not args.llm_only:
        asyncio.run(probe(args))
    if args.llm_url:
        asyncio.run(probe_llm(args))


if __name__ == "__main__":
    main()
