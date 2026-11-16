import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("wrong_revision,dirty", [(True, False), (False, True)])
def test_source_fetch_preserves_existing_modified_or_different_checkout(tmp_path, monkeypatch,
                                                                     wrong_revision, dirty):
    spec = importlib.util.spec_from_file_location("fetch_sources", ROOT / "scripts/fetch_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    target = tmp_path / "third_party/example"
    target.mkdir(parents=True)
    original = target / "local.py"
    original.write_text("local changes must survive\n")
    calls = []

    def read_only_git(*args, cwd=None):
        calls.append(args)
        assert args in [("rev-parse", "HEAD"), ("status", "--porcelain")]
        if args[0] == "rev-parse":
            return "other-revision" if wrong_revision else "pinned-revision"
        return " M local.py" if dirty else ""

    monkeypatch.setattr(module, "git", read_only_git)
    with pytest.raises(RuntimeError, match="preserved"):
        module.fetch({"path": "third_party/example", "revision": "pinned-revision", "url": "unused"})
    assert original.read_text() == "local changes must survive\n"
    assert calls
