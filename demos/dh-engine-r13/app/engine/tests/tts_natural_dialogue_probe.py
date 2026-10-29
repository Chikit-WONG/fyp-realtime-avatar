"""Exercise real multi-turn LLM and segmented TTS, with same-text audio controls."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import time

from engine.tests.tts_delivery_probe import Socket, FixtureLLM, write_wav
from engine import tts_emotion
from server.config import Config, ModelCfg
from server.llm.qwen_client import QwenClient
from server.session import Components, Session, TurnMetrics, FragmentCache
from server.tts.cosyvoice_client import CosyVoiceClient


async def probe(args):
    args.output.mkdir(parents=True, exist_ok=True)
    tts = CosyVoiceClient(args.url)
    await tts.probe()
    state = tts_emotion._state(tts)
    assert state.independent_fragments() and not state.has_transcript(args.speaker)
    llm = QwenClient(args.llm_url, args.model, temperature=.7, max_tokens=384)
    raw, requests = [], []

    class RecordingLLM:
        async def stream(self, messages):
            async for delta in llm.stream(messages):
                raw.append(delta)
                yield delta

    async def record(request):
        if request.url.path == "/tts":
            requests.append(json.loads(request.content))

    tts.client.event_hooks["request"] = [record]
    socket = Socket()
    cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk=args.speaker, lang="zh"))
    session = Session(socket, cfg, Components(lambda: None, lambda: None, RecordingLLM(), tts), "natural-dialogue")
    session._translate_later = lambda *a: None
    session._flush_translations = lambda: None
    turns = [
        ("chat", "今天忙了一天，现在终于能坐下来歇会儿了。"),
        ("vent", "准备了半个月，面试还是没过。先别给我建议，我就是有点烦。"),
        ("encourage", "不过还有一次补录机会，要不明天再看看？"),
        ("goodnews", "对了，我妹妹终于拿到心仪学校的录取通知了！"),
        ("no_question", "别一直问我啦，你随便说点日常的。"),
        ("reset", "我明天想睡个懒觉。"),
        ("mixed", "第一轮报名没赶上，准备那么久真可惜。不过还有补录机会，先安慰我一句，再鼓励我明天去试试吧。"),
    ]
    rows = []

    async def render(name, user):
        socket.pcm.clear()
        socket.messages.clear()
        socket.started = time.monotonic()
        socket.first_ms = None
        session.metrics = TurnMetrics()
        requests.clear()
        raw.clear()
        await session._run_reply(user, None)
        if session._bot_done_timer is not None:
            session._bot_done_timer.cancel()
            await asyncio.gather(session._bot_done_timer, return_exceptions=True)
        session.turn.on_bot_done()
        text = session.history[-1]["content"]
        clean = "".join(re.sub(r"^\([^)]*\)", "", r["text"]) for r in requests)
        assert re.sub(r"\s", "", clean) == re.sub(r"\s", "", text), (clean, text)
        assert requests and socket.pcm
        assert all(r["text"].count("(") <= 1 and "<delivery" not in r["text"] for r in requests)
        assert "<delivery" not in json.dumps(socket.messages)
        path = args.output / f"{name}.wav"
        write_wav(path, bytes(socket.pcm), tts.sample_rate)
        row = {"case": name, "user": user, "text": text, "raw_llm": "".join(raw),
               "requests": list(requests), "file": str(path.resolve()),
               "first_pcm_ms": socket.first_ms, "elapsed_ms": (time.monotonic()-socket.started)*1000,
               "audio_sec": len(socket.pcm)/(2*tts.sample_rate)}
        rows.append(row)
        (args.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    try:
        os.environ["DH_TTS_EMOTION"] = "1"
        os.environ["DH_TTS_SEGMENT_DELIVERY"] = "1"
        os.environ["DH_TTS_NATURAL_SPEECH"] = "1"
        for name, user in turns:
            await render(name, user)
        # Controls use identical words and the same real Session/TTS path.
        # Separate sessions prevent conversational history from contaminating controls.
        for source in [row for row in rows if row["case"] in {"chat", "vent", "encourage", "goodnews", "mixed"}]:
            session.history.clear()
            session._frag_cache = FragmentCache()
            session.comps.llm = FixtureLLM("[emo=calm act=none]\n" + source["text"])
            os.environ["DH_TTS_EMOTION"] = "0"
            os.environ["DH_TTS_SEGMENT_DELIVERY"] = "0"
            os.environ["DH_TTS_NATURAL_SPEECH"] = "0"
            await render(source["case"] + "-baseline", "同文对照")
    finally:
        await tts.aclose()
        await llm.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8105")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="gemma-4-26B-A4B-it")
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(probe(parser.parse_args()))


if __name__ == "__main__":
    main()
