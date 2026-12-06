"""Run parenthetical cue inheritance through the installed Session pipeline."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import time

from engine.tests.tts_delivery_probe import Socket, FixtureLLM, write_wav
from server.config import Config, ModelCfg
from server.session import Components, Session, TurnMetrics
from server.tts.cosyvoice_client import CosyVoiceClient


async def probe(args):
    os.environ["DH_TTS_SEGMENT_DELIVERY"] = "1"
    os.environ["DH_TTS_NATURAL_SPEECH"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    tts = CosyVoiceClient(args.url)
    await tts.probe()
    requests = []

    async def record(request):
        if request.url.path == "/tts":
            requests.append(json.loads(request.content))

    tts.client.event_hooks["request"] = [record]
    segments = []
    current_case = ""
    original_synth = tts.synth

    async def capture_synth(*call_args, **call_kwargs):
        pcm = bytearray()
        started = time.monotonic()
        first_ms = None
        async for chunk in original_synth(*call_args, **call_kwargs):
            if first_ms is None:
                first_ms = (time.monotonic() - started) * 1000
            pcm.extend(chunk)
            yield chunk
        path = args.output / f"{current_case}-segment{len(segments) + 1}.wav"
        write_wav(path, bytes(pcm), tts.sample_rate)
        segments.append({"file": str(path.resolve()), "first_pcm_ms": first_ms,
                         "elapsed_ms": (time.monotonic() - started) * 1000,
                         "audio_sec": len(pcm) / (2 * tts.sample_rate),
                         "start_audio_sec": sum(r["audio_sec"] for r in segments)})

    if args.capture_segments:
        tts.synth = capture_synth
    fixture = FixtureLLM("")
    socket = Socket()
    cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk=args.speaker, lang="zh"))
    session = Session(socket, cfg, Components(lambda: None, lambda: None, fixture, tts), "inherit-probe")
    session._translate_later = lambda *a: None
    session._flush_translations = lambda: None
    first = "准备了这么久，没赶上确实挺可惜的"
    middle = "不过，我们还有机会。"
    last = "先歇一会儿，明天再想办法吧。"
    cases = [
        ("sentences_inherited", "[emo=gentle act=none]\n(轻声细语，语气柔和)" + first + "。"
         + "(语气温和，带着鼓励)" + middle + last),
        ("commas_inherited", "[emo=gentle act=none]\n(轻声细语，语气柔和)" + first + "，"
         + "(语气温和，带着鼓励)" + middle + last),
        ("next_turn_reset", "[emo=calm act=none]\n" + first + "。" + middle + last),
    ]
    results = []
    try:
        for name, raw in cases:
            if args.case and name != args.case:
                continue
            current_case = name
            fixture.text = raw
            requests.clear()
            segments.clear()
            socket.pcm.clear()
            socket.messages.clear()
            socket.started = time.monotonic()
            socket.first_ms = None
            session.metrics = TurnMetrics()
            await session._run_reply("没赶上，想聊聊。", None)
            if session._bot_done_timer is not None:
                session._bot_done_timer.cancel()
                await asyncio.gather(session._bot_done_timer, return_exceptions=True)
            session.turn.on_bot_done()
            expected = first + ("，" if name == "commas_inherited" else "。") + middle + last
            actual = "".join(re.sub(r"^\([^)]*\)", "", r["text"]) for r in requests)
            assert actual == expected, (name, actual)
            assert len(requests) == 3
            if name == "next_turn_reset":
                assert all(r["text"].startswith("(平静自然地说话)") for r in requests)
            else:
                assert requests[0]["text"].startswith("(轻声细语，语气柔和)")
                assert all(r["text"].startswith("(语气温和，带着鼓励)") for r in requests[1:])
            assert all(r["text"].count("(") == 1 for r in requests)
            path = args.output / f"{name}.wav"
            write_wav(path, bytes(socket.pcm), tts.sample_rate)
            row = {"case": "comfort", "arm": name, "run": 1, "raw_llm_fixture": raw,
                   "text": expected, "file": str(path.resolve()), "requests": list(requests),
                   "first_pcm_ms": socket.first_ms, "audio_sec": len(socket.pcm) / (2 * tts.sample_rate),
                   "segments": list(segments)}
            results.append(row)
            (args.output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await tts.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18105")
    parser.add_argument("--speaker", default="delivery_lab")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=["sentences_inherited", "commas_inherited", "next_turn_reset"])
    parser.add_argument("--capture-segments", action="store_true")
    asyncio.run(probe(parser.parse_args()))


if __name__ == "__main__":
    main()
