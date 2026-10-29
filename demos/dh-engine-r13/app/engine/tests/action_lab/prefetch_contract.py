"""Exercise the actual worker prefetch method without CUDA or model imports."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace


def check(source: Path) -> dict:
    raw = source.read_bytes()
    tree = ast.parse(raw)
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_stream_prefetch_next")
    namespace = {"os": os}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    received = []
    worker = SimpleNamespace(
        args=SimpleNamespace(seed=42), _stream_prefetch_index=None,
        _initial_noise=lambda *args, **kwargs: "noise",
        stream_step0=SimpleNamespace(submit=lambda *args, **kwargs: received.append((args, kwargs))),
    )
    plan = SimpleNamespace(stage=lambda index: ("stage", index))
    current, future = object(), object()
    static = {"context": current}
    submitted = namespace["_stream_prefetch_next"](
        worker, 7, plan, static, {"seed": 42}, True, (1, 1), None, None, 0,
        next_context=future,
    )
    assert submitted and received[0][0][:3] == (7, ("stage", 7), "noise")
    assert received[0][0][3] is future
    assert static["context"] is current
    assert worker._stream_prefetch_index == 7
    return {"source_sha256": hashlib.sha256(raw).hexdigest(),
            "future_context_pinned": True, "current_context_unchanged": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().source), indent=2))
