import gc
import weakref

import pytest

from liveact_experiments.events import RunRecord, RunRegistry, pack_frame, pack_frame_end


def finish(registry, directory, name):
    record = RunRecord(name, directory / name, "V", (256, 416))
    record.frames.push([pack_frame(0, 0, 1, 1, b"jpeg")])
    registry.add(record)
    record.status = "completed"
    record.frames.close()
    record.channel.publish("completed")
    return record


def test_history_is_bounded_without_evicting_active_runs(tmp_path):
    registry = RunRegistry(max_completed=2)
    active = RunRecord("active", tmp_path / "active", "V", (256, 416))
    registry.add(active)
    for index in range(20):
        finish(registry, tmp_path, str(index))
    assert {r.run_id for r in registry.list()} == {"active", "18", "19"}
    assert registry.require("active") is active


def test_eviction_releases_frames_but_keeps_existing_listener_valid(tmp_path):
    registry = RunRegistry(max_completed=1)
    old = finish(registry, tmp_path, "old")
    frames = old.frames
    channel_reference = weakref.ref(frames)
    listener = frames.listen()
    del old
    finish(registry, tmp_path, "new")
    assert registry.get("old") is None
    assert list(listener) == [pack_frame(0, 0, 1, 1, b"jpeg"), pack_frame_end()]
    del listener, frames
    gc.collect()
    assert channel_reference() is None


def test_terminal_status_does_not_evict_a_still_open_stream(tmp_path):
    registry = RunRegistry(max_completed=1)
    closing = RunRecord("closing", tmp_path / "closing", "V", (256, 416), status="cancelled")
    registry.add(closing)
    for index in range(3):
        finish(registry, tmp_path, str(index))
    assert registry.get("closing") is closing


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_invalid_retention_limit(value):
    with pytest.raises(ValueError):
        RunRegistry(max_completed=value)
