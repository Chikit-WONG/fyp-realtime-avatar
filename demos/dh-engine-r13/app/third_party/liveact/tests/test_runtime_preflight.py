import importlib.metadata
import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("runtime_preflight", Path(__file__).parents[1] / "scripts/check_runtime.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_runtime_preflight_checks_versions_without_loading_model():
    def version(name):
        result = MODULE.PINNED.get(name, "1.0")
        return result + "+cu128" if name == "torch" else result
    assert MODULE.inspect(version, lambda _: "/usr/bin/fake")["ok"]


def test_runtime_preflight_reports_missing_and_mismatched_dependencies():
    def version(name):
        if name == "lightx2v":
            raise importlib.metadata.PackageNotFoundError(name)
        return "0.0"
    result = MODULE.inspect(version, lambda _: None)
    assert not result["ok"]
    assert "missing package: lightx2v" in result["errors"]
    assert "missing command: ffmpeg" in result["errors"]
    assert any("torch: expected" in value for value in result["errors"])
