"""Save raw and smoothed versions of the exact same real segmented TTS output."""
import argparse
import asyncio
import json
from pathlib import Path
import time

from engine.tests.tts_delivery_probe import FixtureLLM, Socket, write_wav
from engine import tts_loudness
from server.config import Config, ModelCfg
from server.session import Components, Session, TurnMetrics
from server.tts.cosyvoice_client import CosyVoiceClient


async def probe(args):
    args.output.mkdir(parents=True, exist_ok=True)
    tts = CosyVoiceClient(args.url)
    await tts.probe()
    if args.speculative == "failed":
        original_synth = tts.synth
        failed = False
        async def fail_later_fragment_once(text, *call_args, **call_kwargs):
            nonlocal failed
            if "不过，我们还有机会" in text and not failed:
                failed = True
                raise RuntimeError("injected speculative fragment failure")
            async for chunk in original_synth(text, *call_args, **call_kwargs):
                yield chunk
        tts.synth = fail_later_fragment_once
    fixture, socket = FixtureLLM(""), Socket()
    cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk=args.speaker, lang="zh"))
    session = Session(socket, cfg, Components(lambda: None, lambda: None, fixture, tts), "loudness-probe")
    session._translate_later = lambda *a: None
    session._flush_translations = lambda: None
    rows = []
    cases = [
        ("comfort", "[emo=gentle act=none]\n(轻声细语，语气柔和)准备了这么久，没赶上确实挺可惜的，"
         "(语气温和，带着鼓励)不过，我们还有机会。先歇一会儿，明天再想办法吧。"),
        ("reset", "[emo=calm act=none]\n明天休息就睡个懒觉吧。醒了再想吃点什么。"),
    ]
    try:
        for name, text in cases:
            records, raw_parts, output_parts = [], [], []
            def capture(raw, output, rate, record):
                raw_parts.append(raw)
                output_parts.append(output)
                entry = dict(record)
                entry["raw_file"] = str((args.output / f"{name}-raw-segment{len(records)+1}.wav").resolve())
                entry["smooth_file"] = str((args.output / f"{name}-smooth-segment{len(records)+1}.wav").resolve())
                write_wav(Path(entry["raw_file"]), raw, rate)
                write_wav(Path(entry["smooth_file"]), output, rate)
                records.append(entry)
            token = tts_loudness.observer.set(capture)
            fixture.text = text
            socket.pcm.clear()
            socket.messages.clear()
            socket.started = time.monotonic()
            socket.first_ms = None
            session.metrics = TurnMetrics()
            try:
                spec = None
                if args.speculative != "none":
                    if args.speculative == "late":
                        session._spec_tts_allowed = lambda: False
                    await session._launch_spec("聊聊吧。", arm_tts=args.speculative in {"early", "failed"})
                    spec = session._spec
                    await spec.task
                    if args.speculative == "late":
                        spec.tts_task = asyncio.create_task(spec.tts_starter())
                    await spec.tts_task
                    if args.speculative == "failed" and name == "comfort":
                        assert spec.tts_error and spec.first_sent == "准备了这么久，没赶上确实挺可惜的，"
                    spec.ctrl.defer = False
                    session.metrics.speculative_hit = True
                await session._run_reply("聊聊吧。", spec)
            finally:
                tts_loudness.observer.reset(token)
            if session._bot_done_timer is not None:
                session._bot_done_timer.cancel()
                await asyncio.gather(session._bot_done_timer, return_exceptions=True)
            session.turn.on_bot_done()
            raw, output = b"".join(raw_parts), b"".join(output_parts)
            assert bytes(socket.pcm) == output
            assert len(raw) == len(output) and raw_parts[0] == output_parts[0]
            assert records[0]["target_dbfs"] is None and records[0]["gain_db"] == 0
            assert all(abs(record["gain_db"]) <= 1.5 for record in records)
            for arm, pcm in [("raw", raw), ("smooth", output)]:
                path = args.output / f"{name}-{arm}.wav"
                write_wav(path, pcm, tts.sample_rate)
                rows.append({"case": name, "arm": arm, "file": str(path.resolve()),
                             "text": session.history[-1]["content"], "segments": records,
                             "audio_sec": len(pcm)/(2*tts.sample_rate), "first_pcm_ms": socket.first_ms})
            (args.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            print(json.dumps({"case": name, "segments": records, "first_pcm_ms": socket.first_ms},ensure_ascii=False),flush=True)
    finally:
        await tts.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8105")
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--speculative", choices=["none", "early", "late", "failed"], default="none")
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(probe(parser.parse_args()))


if __name__ == "__main__":
    main()
