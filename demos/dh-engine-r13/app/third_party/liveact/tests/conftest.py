"""Opt-in temporary media for historical gallery configuration tests."""
import base64
import json
from pathlib import Path
import wave

import pytest


@pytest.fixture
def tracked_gallery_config(tmp_path):
    """Copy a tracked config unchanged and supply synthetic assets below tmp_path.

    Config/cohort assertions still exercise the strict production loader and its
    path resolution and file hashing, without depending on historical user audio.
    """
    fixture_root = tmp_path / "gallery-config-fixture"
    script_dir = fixture_root / "scripts"
    script_dir.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[1]

    def materialize(filename):
        source = repo_root / "scripts" / filename
        payload = json.loads(source.read_text(encoding="utf-8"))
        for sample in payload["samples"]:
            for field in ("avatar", "audio"):
                path = (script_dir / sample[field]).resolve()
                if not path.is_relative_to(fixture_root.resolve()):
                    raise ValueError("Tracked fixture paths must stay inside the temporary tree")
                path.parent.mkdir(parents=True, exist_ok=True)
                if field == "audio":
                    with wave.open(str(path), "wb") as audio:
                        audio.setnchannels(1)
                        audio.setsampwidth(2)
                        audio.setframerate(16000)
                        audio.writeframes(b"\x00\x00" * 16000 * 8)
                else:
                    path.write_bytes(base64.b64decode(
                        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aCJ0AAAAASUVORK5CYII="
                    ))
        destination = script_dir / filename
        destination.write_bytes(source.read_bytes())
        return destination

    return materialize
