from liveact_experiments.events import EventChannel, RunRecord, RunRegistry


def test_event_channel_replays_and_closes():
    channel = EventChannel()
    channel.publish("preparing", stage="avatar")
    channel.publish("first_frame", url="/frame.jpg")
    channel.publish("completed", url="/video.mp4")
    events = list(channel.listen())
    assert [line.split("\n", 1)[0] for line in events] == [
        "id: 1",
        "id: 2",
        "id: 3",
    ]
    assert '"event":"first_frame"' in events[1]
    assert channel.closed


def test_registry_rejects_duplicate(tmp_path):
    registry = RunRegistry()
    record = RunRecord("abc", tmp_path / "abc", "A", (416, 720))
    registry.add(record)
    assert registry.require("abc") is record
    try:
        registry.add(record)
    except KeyError:
        pass
    else:
        raise AssertionError("duplicate run id was accepted")
