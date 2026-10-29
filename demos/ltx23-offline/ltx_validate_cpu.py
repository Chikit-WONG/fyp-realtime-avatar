#!/usr/bin/env python3
"""Validate the installed LTX Conda/source on CPU and stage exact paired fixtures."""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import wave

ROOT = Path("/data/user/ckwong627/workdir/fyp-senior-study-20261015")
FIXTURES = Path("/data/user/ckwong627/workdir/fyp-liveact-cudnn-ab-20261015/fixtures/frozen")
EXPECTED = {
    "avatar.png": "83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4",
    "pose.jpg": "4d3b6fb18974843cea9818fac5357ea7f0f96f7ccb47da7a7c330803c9a1b9cb",
    "render.wav": "8fed0d26a91ea58d89f10e017708f52e9ae4a664f8ad6b51fc32e7a96d08514c",
}
CROP_PCM_SHA = "61e109ecb4503639ef2f81faa6833b4f96c9536cf1d3486fdb260d2266ac76e6"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    assert args.root.resolve() == ROOT
    prefix = ROOT / "envs/public-ltx23-conda"
    assert Path(sys.prefix) == prefix
    assert (prefix / "conda-meta/history").is_file()
    assert sys.version_info[:3] == (3, 12, 12)
    assert os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    source = ROOT / "source/tavus-ltx-falconv2-study"
    pythonpaths = [str(source / f"packages/{name}/src") for name in ("ltx-core", "ltx-pipelines")]
    assert os.environ.get("PYTHONPATH", "").split(":") == pythonpaths
    report = {"status": "running", "prefix": str(prefix), "python": sys.version.split()[0],
              "glibc": platform.libc_ver(), "pythonpath": pythonpaths, "gpu_used": False,
              "model_weights_loaded": False, "model_weights_verified": False}
    try:
        wheels = json.loads((ROOT / "tools/ltx_wheels.json").read_text())["wheels"]
        versions = {item["name"]: importlib.metadata.version(item["name"]) for item in wheels}
        assert all(versions[item["name"]] == item["version"] for item in wheels)
        report["locked_distribution_versions"] = versions
        check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
        assert check.returncode == 0, check.stdout
        report["pip_check"] = check.stdout.strip()
        imports = {}
        for name in ("torch", "torchaudio", "torchvision", "av", "transformers", "sentencepiece", "safetensors",
                     "ltx_core", "ltx_pipelines", "ltx_pipelines.a2vid_two_stage", "ltx_pipelines.utils.blocks",
                     "ltx_pipelines.utils.media_io"):
            module = importlib.import_module(name)
            imports[name] = getattr(module, "__file__", None)
        for name, package in (("ltx_core", "ltx-core"), ("ltx_pipelines", "ltx-pipelines")):
            assert Path(imports[name]).is_relative_to(source / "packages" / package / "src")
        report["import_paths"] = imports
        inventory = json.loads((ROOT / "tools/ltx_archive_inventory.json").read_text())
        original_source = {name: record for name, record in inventory.items() if name.startswith("source/")}
        assert original_source
        for name, record in original_source.items():
            path = ROOT / name
            assert path.stat().st_size == record["bytes"] and digest(path) == record["sha256"], name
        report["original_source_files_verified"] = len(original_source)

        from PIL import Image
        import torch
        from ltx_pipelines.utils.media_io import decode_audio_from_file
        assert not torch.cuda.is_initialized()
        frozen = json.loads((FIXTURES / "manifest.json").read_text())
        paired = ROOT / "data/eval/liveact-v8-paired"
        paired.mkdir(parents=True, exist_ok=True)
        copied = {}
        for name, expected in EXPECTED.items():
            original, target = FIXTURES / name, paired / name
            assert frozen["files"][name] == expected and digest(original) == expected
            if not target.exists():
                with original.open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            assert not target.is_symlink() and digest(target) == expected
            copied[name] = {"source": str(original), "staged": str(target), "sha256": expected}
        with Image.open(paired / "pose.jpg") as picture:
            assert picture.size == (320, 544)
        with wave.open(str(paired / "render.wav"), "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, 48000, 513600)
            original_pcm = audio.readframes(186240)
        assert hashlib.sha256(original_pcm).hexdigest() == CROP_PCM_SHA
        module_spec = importlib.util.spec_from_file_location("ltx_benchmark", ROOT / "tools/ltx_benchmark.py")
        benchmark = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(benchmark)
        decoded = decode_audio_from_file(str(paired / "render.wav"), torch.device("cpu"), 0, 3.88)
        assert decoded is not None and decoded.sampling_rate == 48000 and decoded.waveform.shape[-1] >= 186240
        clip = paired / "render-first-3.88s.wav"
        if not clip.exists():
            benchmark.write_pcm16(clip, decoded.waveform[..., :186240], decoded.sampling_rate)
        with wave.open(str(clip), "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, 48000, 186240)
            assert audio.readframes(186240) == original_pcm
        assert not torch.cuda.is_initialized()
        command = [str(prefix / "bin/python"), str(ROOT / "tools/ltx_benchmark.py"),
                   "--root=" + str(ROOT), "--image=" + str(paired / "pose.jpg"),
                   "--audio=" + str(paired / "render.wav"),
                   "--gemma-revision=68f7ee4fbd59087436ada77ed2d62f373fdd4482",
                   "--width=384", "--height=640", "--num-frames=97", "--fps=25", "--steps=30",
                   "--seed=42", "--audio-start-time=0", "--output-dir=" + str(ROOT / "results/public-ltx23-paired-001"), "--run"]
        previous = sys.argv
        try:
            sys.argv = command[1:]
            parsed = benchmark.arguments()
        finally:
            sys.argv = previous
        assert parsed.image == paired / "pose.jpg" and parsed.audio == paired / "render.wav"
        plan = {"status": "cpu_inputs_verified_gpu_run_pending", "files": copied,
                "crop": {"path": str(clip), "sha256": digest(clip), "pcm_sha256": CROP_PCM_SHA,
                         "samples": 186240, "sample_rate": 48000, "duration_seconds": 3.88},
                "liveact_reference": {"job": "722987", "arms": ["baseline/fixed-00", "candidate/fixed-00"],
                                      "width": 320, "height": 544, "fps": 20, "steps": 3, "renderer_gpus": 2},
                "ltx_settings": {"width": 384, "height": 640, "fps": 25, "frames": 97, "steps": 30, "gpus": 1},
                "command_argv": command,
                "run_prerequisites": ["Complete official model hashes and first smoke test", "Budget-reserved single-GPU Slurm allocation in the same SIF"],
                "limitation": "LTX single pose-image condition differs from LiveAct pose plus identity; resolution/fps differ. No GPU/model inference performed."}
        (ROOT / "tools/ltx_paired_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        report.update(status="passed", paired_inputs=copied, crop_pcm_sha256=CROP_PCM_SHA,
                      paired_plan=str(ROOT / "tools/ltx_paired_plan.json"), cuda_initialized=False)
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, detail=str(error))
        raise
    finally:
        (ROOT / "tools/ltx_cpu_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
