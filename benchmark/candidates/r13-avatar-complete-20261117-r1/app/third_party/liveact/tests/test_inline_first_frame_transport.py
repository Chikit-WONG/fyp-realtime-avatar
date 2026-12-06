import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]
DEMO = (ROOT / "demo.py").read_text(encoding="utf-8")
SCRIPT = (ROOT / "static" / "experiment.js").read_text(encoding="utf-8")


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_worker_inlines_jpeg_in_sse_and_keeps_artifact_url_fallback():
    write_start = DEMO.index("def _write_first_frame")
    write_end = DEMO.index("def _mask_tensors", write_start)
    write = DEMO[write_start:write_end]
    event_start = DEMO.index("'first_frame',", write_end)
    event_end = DEMO.index("first_frame_emitted = True", event_start)
    event = DEMO[event_start:event_end]

    assert "**inline_jpeg_event_fields(payload)" in write
    assert "first-frame.jpg" in event
    assert "url=f'/api/runs/{run_id}/first-frame.jpg'" in event
    assert "fallback_url=f'/api/runs/{run_id}/first-frame.jpg'" in event
    assert "preferred_transport='sse_inline_base64'" in event
    # Inspect every first-frame publisher semantically, including the V fast
    # path. Whitespace or multiline keyword values cannot change this contract.
    publishers = [
        node for node in ast.walk(ast.parse(DEMO))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_publish"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "first_frame"
    ]
    assert publishers, "the worker must publish a first-frame event"
    for publisher in publishers:
        values = {keyword.arg: keyword.value for keyword in publisher.keywords}
        for field in ("inline_jpeg_base64", "inline_jpeg_bytes"):
            expected = ast.parse(f"jpeg_metrics[{field!r}]", mode="eval").body
            assert ast.dump(values[field]) == ast.dump(expected)


def test_browser_prefers_inline_blob_and_fetches_only_in_the_else_fallback():
    paint = _function_source("paintFirstFrame", "decodeImageBlob")
    inline_branch = paint.index("if (hasInlineJpeg)")
    fallback_branch = paint.index("} else {", inline_branch)
    fetch = paint.index("await fetch(url", fallback_branch)

    assert "inlineJpegBlobFromEvent(payload)" in paint
    assert inline_branch < fallback_branch < fetch
    assert paint.count("await fetch(url") == 1
    assert 'transport = "sse_inline_base64"' in paint[:fallback_branch]
    assert 'transport = "url_fetch"' in paint[fallback_branch:]


def test_inline_transport_still_ends_at_real_canvas_paint_and_preserves_media_order():
    paint = _function_source("paintFirstFrame", "decodeImageBlob")
    draw = paint.index("context.drawImage(bitmap, 0, 0)")
    raf = paint.index("await nextPaint()")
    paint_timestamp = paint.index("const paintPerf = performance.now()")
    audio = paint.index("requestAudibleAudioAfterFirstPaint()")
    hls = paint.index("flushPendingHlsAfterFirstPaint()")

    assert draw < raf < paint_timestamp < audio < hls
    assert "browserTtff = paintPerf - clickPerfMs" in paint


def test_browser_metrics_record_transport_without_reposting_the_base64_payload():
    post = _function_source("postBrowserMetrics", "switchToHls")
    assert "first_frame_transport: values.firstFrameTransport" in post
    assert "first_frame_transport_bytes: values.firstFrameTransportBytes" in post
    assert "first_frame_transport_ms: values.firstFrameTransportMs" in post
    assert "first_frame_inline_base64_chars: values.firstFrameInlineBase64Chars" in post
    assert "inline_jpeg_base64" not in post
