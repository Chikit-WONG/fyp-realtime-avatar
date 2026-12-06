import json

import pytest

from engine.tests.dit_lab.summarize_dev_zjh import inspect


@pytest.fixture
def recording(tmp_path):
    root = tmp_path / "baseline-1"
    root.mkdir()
    frames = [{"run": "v-test", "index": i, "pts_ms": i * 50, "t": i * 0.05} for i in range(25, 30)]
    (root / "frames.jsonl").write_text("\n".join(map(json.dumps, frames)))
    events = [{"kind": "chunk", "index": i, "elapsed_ms": 650 + i} for i in range(8)]
    (root / "events.jsonl").write_text("\n".join(map(json.dumps, events + events)))
    log = ["[Generate][v-test] start"]
    log += [f"[StageTiming] stage={i} latents=4 elapsed={650+i} wait=10 encode=2 step1=550 vae=89"
            for i in range(8)]
    (tmp_path / "baseline-1.worker.log").write_text("\n".join(log))
    return root


def test_counts_delivered_stages_once(recording):
    report = inspect(recording)
    assert report["delivery_ms"]["count"] == 2
    assert report["delivery_ms"]["p50"] == 656.5
    assert report["contiguous_unique_source"]


@pytest.mark.parametrize("change", ["repeat", "gap", "pts"])
def test_rejects_invalid_source_contract(recording, change):
    path = recording / "frames.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if change == "repeat":
        rows.append(rows[-1])
    elif change == "gap":
        rows.pop(2)
    else:
        rows[2]["pts_ms"] += 1
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(AssertionError):
        inspect(recording)


def test_rejects_inconsistent_delivery_event(recording):
    with (recording / "events.jsonl").open("a") as file:
        file.write('\n{"kind":"chunk","index":6,"elapsed_ms":1}')
    with pytest.raises(AssertionError, match="inconsistent delivery"):
        inspect(recording)
