"""Cross-check selected TTS clips with FireRedASR, without transcript hints."""
import argparse
import json
from pathlib import Path
import re
import wave

import numpy as np
from scipy.signal import resample_poly

from server.asr.firered_aed import load_model, transcribe_offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--additional-results", type=Path)
    parser.add_argument("--additional-only", action="store_true")
    args = parser.parse_args()
    load_model(args.model, args.source, "cuda:0", fast_decode=True)
    paths = [args.input / f"{case}-inline_experimental-1.wav" for case in ("chat", "comfort", "goodnews")]
    paths += [args.input / "single-request-controls" / f"{name}.wav" for name in (
        "single_plain", "single_front_gentle", "single_front_encouraging", "single_multi_reversed")]
    if args.additional_results:
        if args.additional_only:
            paths = []
        paths += [Path(row["file"]) for row in json.loads(args.additional_results.read_text())]
    destination = (args.additional_results.parent / "firered-verification.json") if args.additional_only else (
        args.input / "audio-audit/firered-verification.json")
    rows = []
    for path in paths:
        with wave.open(str(path)) as source:
            sr = source.getframerate()
            pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        if sr != 16000:
            pcm = np.clip(resample_poly(pcm.astype(np.float32), 16000, sr), -32768, 32767).astype(np.int16)
        text = transcribe_offline(pcm)
        row = {"file": str(path), "asr": text,
               "middle_sentence_found": "我们还有机会" in re.sub(r"\W", "", text)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        destination.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
