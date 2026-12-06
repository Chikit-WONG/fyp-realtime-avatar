"""Transcribe the fixed voice reference with the existing FunASR adapter."""
from __future__ import annotations

import argparse
import asyncio
import wave

import numpy as np

from server.asr.funasr_stream import FunASRStreaming


async def transcribe(wav_path: str, model_path: str, device: str) -> str:
    with wave.open(wav_path, "rb") as source:
        sample_rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    if sample_rate != 16_000:
        target = np.arange(round(len(samples) * 16_000 / sample_rate)) * sample_rate / 16_000
        samples = np.interp(target, np.arange(len(samples)), samples).astype(np.int16)
    recognizer = FunASRStreaming(model_path, device)
    await recognizer.start()
    for offset in range(0, len(samples) - 1279, 1280):
        await recognizer.feed(samples[offset : offset + 1280])
    return await recognizer.finish()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(asyncio.run(transcribe(args.wav, args.model, args.device)))


if __name__ == "__main__":
    main()
