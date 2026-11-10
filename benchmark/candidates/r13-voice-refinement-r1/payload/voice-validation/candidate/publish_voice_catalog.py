"""Package explicitly reviewed, already registered voices into a new directory.

Offline only. No TTS requests, voice registration, auth changes or deployment.
Inputs come from the normal authenticated registration / preview workflow.
Run with --assets ASSET_DIR --plan REVIEWED_PLAN.json --output NEW_DIRECTORY.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re


def package(assets, plan_path, output):
    assets, plan_path, output = Path(assets), Path(plan_path), Path(output)
    plan = json.loads(plan_path.read_text("utf-8"))
    if plan.get("schema") != 1 or not isinstance(plan.get("voices"), list) or not 1 <= len(plan["voices"]) <= 12:
        raise ValueError("one to twelve reviewed voices required")
    if output.exists():
        raise ValueError("output must be new; preserve all previous catalogs")
    helper_path = Path(__file__).parent / "app/engine/public_voices.py"
    spec = importlib.util.spec_from_file_location("catalog_validation", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    rows, samples, seen = [], {}, set()
    for source in plan["voices"]:
        identifier = source["id"]
        if not isinstance(identifier, str) or not helper.ID.fullmatch(identifier) or identifier in seen:
            raise ValueError("invalid or duplicate voice")
        seen.add(identifier)
        if source.get("audition_reviewed") is not True or source.get("reference_use_authorized") is not True:
            raise ValueError("audition and reference-use review required")
        if source.get("lang") not in ("zh", "hi"):
            raise ValueError("invalid language")
        sample = (plan_path.parent / source["preview_file"]).resolve()
        receipt_path = (plan_path.parent / source["synthesis_receipt"]).resolve()
        receipt = json.loads(receipt_path.read_text("utf-8"))
        if sample.stat().st_size > helper.MAX_AUDIO_BYTES:
            raise ValueError("audition too large")
        raw = sample.read_bytes(); helper._wav(raw)
        audio_sha = helper.digest(raw)
        if identifier == helper.DEFAULT:
            speaker = source["builtin_speaker"]
            asset_sha = helper.digest(speaker.encode("utf-8"))
        else:
            metadata_raw = (assets / (identifier + ".json")).read_bytes()
            metadata = json.loads(metadata_raw)
            if (metadata.get("status") != "ready" or metadata.get("voice_id") != identifier or
                    metadata.get("lang", "zh") != source["lang"]):
                raise ValueError("voice must already be registered and ready")
            speaker, asset_sha = metadata["spk_id"], helper.digest(metadata_raw)
        if not isinstance(speaker, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,100}", speaker):
            raise ValueError("invalid registered speaker")
        for field, expected in {"voice_id": identifier, "speaker": speaker, "asset_sha256": asset_sha,
                                "audio_sha256": audio_sha, "lang": source["lang"], "text": source["preview_text"],
                                "tts_configuration_sha256": plan["tts_configuration_sha256"]}.items():
            if receipt.get(field) != expected:
                raise ValueError("synthesis receipt mismatch: " + field)
        if receipt.get("synthesis_complete") is not True or receipt.get("synthetic_fixture") is not False:
            raise ValueError("completed real synthesis required")
        for field, limit in (("name", 40), ("description", 160), ("preview_text", 250)):
            if not isinstance(source.get(field), str) or not 1 <= len(source[field].strip()) <= limit:
                raise ValueError("invalid public metadata: " + field)
        if not helper.SHA.fullmatch(plan["tts_configuration_sha256"]):
            raise ValueError("invalid TTS configuration SHA")
        entry = {k: source[k] for k in ("id", "name", "description", "lang", "preview_text", "audition_reviewed", "reference_use_authorized")}
        entry.update(asset_sha256=asset_sha, preview_sha256=audio_sha,
                     tts_configuration_sha256=plan["tts_configuration_sha256"])
        rows.append(entry);samples[identifier] = raw
    # Validate every input before the first output write. Never activate here.
    output.mkdir(parents=True, exist_ok=False)
    for identifier, raw in samples.items():
        (output / (identifier + ".wav")).write_bytes(raw)
    catalog = json.dumps(dict(schema=1, voices=rows), ensure_ascii=False, indent=2) + "\n"
    (output / "catalog.json").write_text(catalog, encoding="utf-8")
    return dict(voices=[r["id"] for r in rows], catalog_sha256=helper.digest(catalog.encode("utf-8")), deployed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.assets, args.plan, args.output)))
