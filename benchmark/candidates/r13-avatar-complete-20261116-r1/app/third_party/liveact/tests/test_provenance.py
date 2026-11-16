from types import SimpleNamespace

from liveact_experiments.provenance import collect_git_metadata


def test_collect_git_metadata_records_full_revision_and_dirty_state(tmp_path):
    revision = "0123456789abcdef0123456789abcdef01234567"
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        if command[-2:] == ["rev-parse", "HEAD"]:
            return SimpleNamespace(returncode=0, stdout=revision + "\n")
        return SimpleNamespace(returncode=0, stdout=" M demo.py\n")

    result = collect_git_metadata(tmp_path, runner=runner)
    assert result == {"git_revision": revision, "git_dirty": True}
    expected_safe_directory = f"safe.directory={tmp_path.resolve()}"
    assert all(call[0][1:3] == ["-c", expected_safe_directory] for call in calls)
    assert [call[0][3:] for call in calls] == [
        ["rev-parse", "HEAD"],
        ["status", "--porcelain=v1", "--untracked-files=normal"],
    ]
    assert all(call[1]["check"] is False for call in calls)


def test_collect_git_metadata_is_best_effort(tmp_path):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git")

    assert collect_git_metadata(tmp_path, runner=unavailable) == {
        "git_revision": None,
        "git_dirty": None,
    }
