"""Measure speech level and non-speech energy separately in saved PCM clips."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly, welch
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


def db(value):
    return float(20 * np.log10(max(float(value), 1e-10)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-probe", action="store_true")
    parser.add_argument("--probe-glob", default="tts-noise-probe/*.wav")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = load_silero_vad(onnx=True)
    paths = sorted(args.root.glob("tts-delivery-0.23.0/*-1.wav"))
    paths += sorted(args.root.glob("tts-delivery-0.23.1/*.wav"))
    paths += sorted(args.root.glob("tts-delivery-0.23.0/single-request-controls/*.wav"))
    paths += [args.root / "tts-delivery-0.23.0/reference.wav"]
    if args.only_probe:
        paths = []
    paths += sorted(args.root.glob(args.probe_glob))
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with wave.open(str(path)) as source:
            sr = source.getframerate()
            x = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if sr != 16000:
            x = resample_poly(x, 16000, sr)
        speech = get_speech_timestamps(torch.from_numpy(x.copy()), model, sampling_rate=16000,
                                      threshold=.5, min_speech_duration_ms=100,
                                      min_silence_duration_ms=100, speech_pad_ms=0)
        occupied = np.zeros(len(x), dtype=bool)
        excluded = np.zeros(len(x), dtype=bool)
        for span in speech:
            occupied[span["start"]:span["end"]] = True
            excluded[max(0, span["start"] - 1600):min(len(x), span["end"] + 1600)] = True
        frame = 320
        n = len(x) // frame
        blocks = x[:n * frame].reshape(n, frame)
        energy = np.mean(blocks.astype(np.float64) ** 2, axis=1)
        quiet = ~excluded[:n * frame].reshape(n, frame).any(axis=1)
        voiced = occupied[:n * frame].reshape(n, frame).mean(axis=1) > .8
        level = db(np.sqrt(np.median(energy[voiced]))) if voiced.any() else None
        noise = db(np.sqrt(np.median(energy[quiet]))) if quiet.any() else None
        bands = None
        if quiet.any():
            frequencies, density = welch(blocks[quiet], fs=16000, nperseg=320, axis=1)
            power = density.mean(axis=0)
            total = float(power.sum()) or 1e-20
            bands = {name: float(power[(frequencies >= lo) & (frequencies < hi)].sum() / total)
                     for name, lo, hi in (("below_300hz", 0, 300), ("300_to_4000hz", 300, 4000),
                                          ("above_4000hz", 4000, 8001))}
        row = {"file": str(path), "duration_sec": len(x) / 16000,
               "speech_median_dbfs": level, "nonspeech_median_dbfs": noise,
               "speech_noise_contrast_db": None if noise is None or level is None else level - noise,
               "nonspeech_measured_sec": int(quiet.sum()) * .02,
               "low_energy_p10_dbfs": db(np.sqrt(np.percentile(energy, 10))),
               "whole_rms_dbfs": db(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
               "peak_dbfs": db(np.max(np.abs(x))), "zero_fraction": float(np.mean(x == 0)),
               "nonspeech_spectral_fractions": bands, "speech_intervals_samples": speech}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("file", "speech_median_dbfs", "nonspeech_median_dbfs", "nonspeech_measured_sec")}), flush=True)
    (args.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    (args.output / "method.txt").write_text("Silero VAD selects speech regions. Non-speech frames exclude speech and 100 ms on both sides. Report median 20 ms RMS, not a perceptual noise score or calibrated true SNR. Breathing, reverb, quiet phonemes and VAD errors may remain. Regions shorter than 0.2 s have limited evidence. No gain or denoising is applied.\n")


if __name__ == "__main__":
    main()
