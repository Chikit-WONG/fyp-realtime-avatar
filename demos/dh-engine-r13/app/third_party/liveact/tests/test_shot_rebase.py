import numpy as np
import pytest

torch = pytest.importorskip("torch")

from liveact_experiments.stream_prompt_hold import StreamPromptHold
from shot_rebase import (
    apply_reference_slots,
    concat_kv_banks,
    cond_image_from_rgb_u8,
    original_face_clip_rgb,
    parse_shot_rebase,
    sample_token_indices,
    slice_face_kv_banks,
    slot_token_range,
    torso_box,
    upper_face_box,
)


def test_parse_shot_rebase_defaults_to_native_identity():
    parsed = parse_shot_rebase({
        "action_start_stage": 3,
        "action_stages": 4,
        "action_prompt": "sit back slightly",
        "after_prompt": "stay seated further back",
        "lock": "generated",
    })
    assert parsed["lock_stage"] == 7
    assert parsed["identity"] == "native"
    assert parsed["keep_identity"] is True
    generated = parse_shot_rebase({
        "action_start_stage": 3,
        "action_stages": 4,
        "action_prompt": "sit back slightly",
        "after_prompt": "stay seated further back",
        "lock": "generated",
        "identity": "generated",
    })
    assert generated["keep_identity"] is False
    prompt_only = parse_shot_rebase({
        "action_start_stage": 3,
        "action_stages": 4,
        "action_prompt": "sit back slightly",
        "after_prompt": "speak naturally",
    })
    assert prompt_only["lock"] == ""
    assert prompt_only["identity"] == ""
    assert parse_shot_rebase(None) is None
    with pytest.raises(ValueError):
        parse_shot_rebase({"action_prompt": "x", "after_prompt": "y", "action_stages": 0})
    with pytest.raises(ValueError):
        parse_shot_rebase({
            "action_start_stage": 3,
            "action_stages": 4,
            "action_prompt": "sit back slightly",
            "after_prompt": "stay seated further back",
            "lock": "generated",
            "identity": "hybrid",
        })


def test_original_face_clip_rgb_keeps_tiny_frames():
    original = np.zeros((20, 16, 3), dtype=np.uint8)
    original[..., 0] = 255
    cropped = original_face_clip_rgb(original, 20, 16)
    assert cropped.shape == (20, 16, 3)
    assert int(cropped[10, 8, 0]) == 255


def test_slice_face_kv_keeps_upper_face_tokens_only():
    frame_len = 4
    banks = {
        0: {
            0: (
                torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1),
                torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1) + 10,
            )
        }
    }
    sliced = slice_face_kv_banks(banks, [0, 1], frame_len, reference_latents=2)
    torch.testing.assert_close(sliced[0][0][0], torch.tensor([[[[0.]], [[1.]], [[4.]], [[5.]]]]))
    assert upper_face_box([10, 20, 90, 120]) == [10, 20, 90, 82]
    with pytest.raises(ValueError):
        slice_face_kv_banks(banks, [4], frame_len, reference_latents=2)


def test_torso_box_targets_clothing_below_the_face():
    box = torso_box([40, 20, 120, 100], 256, 416)
    assert box[0] < 40 and box[2] > 120
    assert box[1] > 100 and box[3] > box[1]
    assert box[3] <= 416


def test_clothing_token_selection_is_bounded_and_stable():
    indices = torch.arange(400)
    sampled = sample_token_indices(indices, 64)
    assert sampled.numel() == 64
    assert sampled[0] == 0 and sampled[-1] == 399
    assert torch.equal(sample_token_indices(indices, 64), sampled)


def test_clothing_kv_concat_preserves_steps_and_layers():
    left = {0: {0: (torch.ones(4, 4, 2), torch.ones(4, 4, 2))}}
    right = {0: {0: (torch.full((4, 2, 2), 2.0), torch.full((4, 2, 2), 2.0))}}
    combined = concat_kv_banks(left, right)
    assert combined[0][0][0].shape == (4, 6, 2)
    assert combined[0][0][0][:, :4].eq(1).all()
    assert combined[0][0][0][:, 4:].eq(2).all()


def test_slot_token_range_matches_convkv_layout():
    assert slot_token_range(10, 0, 2) == (0, 20)
    assert slot_token_range(10, 2, 4) == (20, 40)


def test_apply_reference_slots_replaces_prefix_and_clears_long_term():
    frame_len = 4
    layer = {
        "k": torch.arange(24, dtype=torch.float32).view(1, 24, 1, 1).expand(1, 24, 2, 2).contiguous().clone(),
        "v": torch.ones(1, 24, 2, 2),
        "fp8_kv_cache": False,
    }
    cache = {0: {0: layer}}
    ref_k = torch.full((1, 8, 2, 2), 9.0)
    ref_v = torch.full((1, 8, 2, 2), -3.0)
    applied = apply_reference_slots(cache, {0: {0: (ref_k, ref_v)}}, frame_len)
    torch.testing.assert_close(layer["k"][:, :8], ref_k)
    torch.testing.assert_close(layer["v"][:, :8], ref_v)
    assert torch.count_nonzero(layer["k"][:, 8:16]) == 0
    assert torch.count_nonzero(layer["v"][:, 8:16]) == 0
    assert layer["k"][0, 16, 0, 0] == 16
    assert applied["cleared_long_term_tokens"] == 8
    kept = {
        "k": torch.arange(24, dtype=torch.float32).view(1, 24, 1, 1).expand(1, 24, 2, 2).contiguous().clone(),
        "v": torch.ones(1, 24, 2, 2),
        "fp8_kv_cache": False,
    }
    apply_reference_slots({0: {0: kept}}, {0: {0: (ref_k, ref_v)}}, frame_len, clear_long_term=False)
    assert kept["k"][0, 8, 0, 0] == 8
    assert kept["k"][0, 16, 0, 0] == 16


def test_cond_image_from_rgb_u8_is_model_layout():
    rgb = torch.zeros(8, 6, 3, dtype=torch.uint8)
    rgb[..., 0] = 255
    cond = cond_image_from_rgb_u8(rgb, 8, 6, "cpu")
    assert tuple(cond.shape) == (1, 3, 1, 8, 6)
    assert cond.dtype == torch.bfloat16
    assert cond[0, 0, 0].max().item() > 0.9


def test_prompt_hold_emits_lock_and_keeps_identity():
    hold = StreamPromptHold()
    hold.current = "idle"
    assert hold.set_spec("sit back", stages=2, after="stay back", lock="generated") == "sit back"
    assert hold.identity == "native"
    assert hold.advance() == (None, "hold")
    assert hold.advance() == (None, "hold")
    changed, event = hold.advance()
    assert event == "settle"
    hold.anchor_ready = True
    assert changed == hold.settle_prompt
    assert not hold.terminal
    hold.advance()
    hold.advance()
    assert hold.advance() == ("stay back", "lock")
    assert hold.lock == ""
    assert hold.identity == "native"


def test_prompt_hold_without_lock_still_reverts():
    hold = StreamPromptHold()
    hold.set_spec("wave", stages=1, after="idle")
    assert hold.advance() == (None, "hold")
    changed, event = hold.advance()
    assert changed == "idle"
    assert event == "revert"
    assert hold.identity == ""


def test_prompt_hold_skip_then_lock_keeps_native_identity():
    hold = StreamPromptHold()
    hold.current = "idle"
    assert hold.set_spec(
        "sit back", stages=1, after="stay back", skip=1, lock="generated",
    ) is None
    assert hold.advance() == (None, "skip")
    changed, event = hold.advance()
    assert event == "apply"
    assert changed == "sit back"
    assert hold.identity == "native"
    assert hold.advance() == (hold.settle_prompt, "settle")
    hold.anchor_ready = True
    hold.advance()
    hold.advance()
    changed, event = hold.advance()
    assert event == "lock"
    assert hold.identity == "native"


@pytest.mark.parametrize("stale", [False, True])
def test_stream_producer_installs_shot_and_its_own_identity_bank_on_ordered_thread(monkeypatch, stale):
    from contextlib import nullcontext
    import queue
    import threading
    from types import SimpleNamespace
    from liveact_experiments.step0_stream import StreamingStepZero

    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    producer = object.__new__(StreamingStepZero)
    producer.device = torch.device("cpu")
    producer.graph = False
    producer.frame_len = 2
    producer.cache = {0: {"k": torch.zeros(1, 12, 1, 1),
                          "v": torch.zeros(1, 12, 1, 1), "fp8_kv_cache": False}}
    producer.raw_model = SimpleNamespace(blocks=[SimpleNamespace(self_attn=SimpleNamespace())])
    producer.y = torch.zeros(1)
    producer.clip_context = torch.zeros(1)
    producer.ref_target_masks = torch.zeros(1)
    producer.reference_bank = None
    producer.timestep_values = [1000, 900]
    producer.queue = queue.Queue()
    producer.stop = threading.Event()
    producer.result_lock = threading.Condition()
    producer.error = None
    producer.capacity = 6
    producer.decode_busy = threading.Event()
    producer.stages_done = 0
    producer.compute_ms = []
    producer.results = {}
    producer.model = lambda noise, **kwargs: noise
    import liveact_experiments.step0_stream as stream_module
    monkeypatch.setattr(stream_module, "configure_cache_stage", lambda *a, **kw: None)
    producer.thread = threading.Thread(target=producer._produce, daemon=True)
    producer.thread.start()
    try:
        shot = {0: (torch.full((1, 4, 1, 1), 7.), torch.full((1, 4, 1, 1), 8.))}
        identity = {0: (torch.full((1, 2, 1, 1), 21.), torch.full((1, 2, 1, 1), 22.))}
        producer.rebase_shot({"y": torch.ones(1), "clip_context": torch.ones(1)}, shot, identity)
        torch.testing.assert_close(producer.cache[0]["k"][:, :4], shot[0][0])
        torch.testing.assert_close(producer.cache[0]["v"][:, :4], shot[0][1])
        torch.testing.assert_close(producer.raw_model.blocks[0].self_attn._speed_ref_k, identity[0][0])
        assert producer.error is None
        prepared = producer.prepare_shot({"y": torch.ones(1, 5, 6, 1, 1),
                                          "clip_context": torch.ones(1)}, shot, identity,
                                          preserve_identity=True)
        assert set(prepared) == {"y", "shot"}
        fence = producer.rebase_shot_async(prepared, version="new")
        stage = SimpleNamespace(role="steady", compress_before=False,
                                cache_write_latents=SimpleNamespace(start=0, end=2),
                                cache_write_tokens=lambda _: SimpleNamespace(start=0, end=4))
        producer.submit(7, stage, torch.tensor([7.]), [], shot_version=0 if stale else "new")
        fence.result(timeout=2)
        if stale:
            with pytest.raises(RuntimeError, match="producer failed"):
                producer.take(7, "cpu", timeout=2)
            assert "stale shot version" in str(producer.error)
        else:
            prediction, _, _ = producer.take(7, "cpu", timeout=2)
            torch.testing.assert_close(prediction, torch.tensor([7.]))
            torch.testing.assert_close(producer.raw_model.blocks[0].self_attn._speed_ref_k, identity[0][0])
    finally:
        producer.stop.set()
        producer.thread.join(2)
    assert not producer.thread.is_alive()


@pytest.mark.parametrize("fail", [False, True])
def test_reference_capture_has_two_slot_scratch_and_restores_anchor_flags(monkeypatch, fail):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from shot_rebase import capture_reference_kv
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    attention = SimpleNamespace(_speed_anchor_enabled=True)
    class Model:
        blocks = [SimpleNamespace(self_attn=attention)]
        def __call__(self, *args, **kwargs):
            assert attention._speed_anchor_enabled is False
            if fail:
                raise RuntimeError("capture failed")
            for layer in kwargs["kv_cache"].values():
                layer["k"].fill_(float(kwargs["t"][0]))
                layer["v"].fill_(1.)
    def allocate(tokens, capacity_latents):
        assert tokens == 2 and capacity_latents == 2
        return {i: {0: {"k": torch.zeros(1,4,1,1), "v": torch.zeros(1,4,1,1)}} for i in range(2)}
    engine = SimpleNamespace(wan_i2v_model=Model(), frame_len=2, device="cpu", _allocate_kv_cache=allocate,
        vae=SimpleNamespace(encode=lambda _: torch.zeros(2,2,1,1)))
    static = {"cond_image": torch.zeros(1,3,1,2,2), "y": torch.zeros(1,6,2,1,1),
              "clip_context": None, "context": None}
    variant = SimpleNamespace(timesteps=[1000,900,0])
    if fail:
        with pytest.raises(RuntimeError, match="capture failed"):
            capture_reference_kv(engine, static, variant, 42)
    else:
        banks = capture_reference_kv(engine, static, variant, 42)
        assert banks[0][0][0][0,0,0,0] == 1000
        assert banks[1][0][0][0,0,0,0] == 900
    assert attention._speed_anchor_enabled is True


def test_repeated_moves_capture_the_original_identity_conditions(monkeypatch):
    import shot_rebase as module
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setenv("LIVEACT_SHOT_CLOTHING_TOKENS_MAX", "0")
    from types import SimpleNamespace
    original = torch.zeros(1,3,1,4,4)
    seen = []
    def capture(engine, static, *a, **kw):
        seen.append(static["cond_image"])
        return {0: {}}
    monkeypatch.setattr(module, "capture_reference_kv", capture)
    monkeypatch.setattr(module, "capture_reference_kv_steps", lambda *a, **kw: iter(capture(*a, **kw).items()))
    monkeypatch.setattr(module, "rotate_identity_banks", lambda engine, banks: banks)
    monkeypatch.setattr(module, "_detect_face", lambda _: ([0,0,2,2], None))
    monkeypatch.setattr(module, "slice_face_kv_banks", lambda bank, *a: bank)
    monkeypatch.setattr(module, "face_token_indices", lambda *a: None)
    monkeypatch.setattr(module, "original_face_clip_rgb", lambda rgb, *a: rgb)
    monkeypatch.setattr(module, "cond_image_from_rgb_u8", lambda *a: torch.ones_like(original))
    def new_static(engine, static, cond):
        return {**static, "cond_image": cond, "y": torch.ones(1), "reference_latent": torch.ones(1)}
    monkeypatch.setattr(module, "_shot_static_keep_clip", new_static)
    monkeypatch.setattr(module, "apply_reference_slots", lambda *a, **kw: {})
    monkeypatch.setattr(module, "IdentitySpeedAnchor", lambda *a: SimpleNamespace(configure=lambda *a: None))
    engine = SimpleNamespace(wan_i2v_model=SimpleNamespace(blocks=[SimpleNamespace(self_attn=None)]),
        clip=SimpleNamespace(visual=lambda _: torch.ones(1)), device="cpu", frame_len=1,
        width=4, height=4, patch_size=(1,1,1), vae_stride=(1,1,1), kv_cache={0: {}})
    static = {"cond_image": original, "clip_context": None}
    variant = SimpleNamespace(timesteps=[1000, 0], denoise_steps=1)
    prepared = module.prepare_native_shot(engine, static, variant, {}, None)
    assert static["cond_image"] is original and static["clip_context"] is None
    assert "_speed_anchor" not in vars(engine) and not engine.kv_cache[0]
    module.commit_native_shot(engine, static, prepared)
    assert static["cond_image"] is not original
    module.rebase_generated_frame(engine, static, variant, {}, None)
    assert len(seen) == 3 and seen[0] is original
    assert seen[1] is not original and seen[2] is not original


def test_native_identity_reuses_the_step_matched_rotated_service_bank(monkeypatch):
    import shot_rebase as module
    monkeypatch.setenv("LIVEACT_SHOT_CLOTHING_TOKENS_MAX", "0")
    from types import SimpleNamespace
    original_banks = {1000: {0: (torch.full((1,4,1,2),11.), torch.full((1,4,1,2),12.))},
                       900: {0: (torch.full((1,4,1,2),21.), torch.full((1,4,1,2),22.))}}
    engine = SimpleNamespace(_service_ref2=SimpleNamespace(banks=original_banks), width=4, height=4,
        frame_len=2, patch_size=(1,1,1), vae_stride=(1,1,1), device='cpu',
        clip=SimpleNamespace(visual=lambda _: 'original-face-clip'))
    def unexpected(*a, **kw):raise AssertionError('must reuse already rotated service bank')
    monkeypatch.setattr(module,'capture_reference_kv',unexpected)
    monkeypatch.setattr(module,'rotate_identity_banks',unexpected)
    monkeypatch.setattr(module,'_detect_face',lambda _:([0,0,2,2],None))
    monkeypatch.setattr(module,'face_token_indices',lambda *a: torch.tensor([0,1]))
    monkeypatch.setattr(module,'original_face_clip_rgb',lambda rgb,*a:rgb)
    static={};original={'cond_image':torch.zeros(1,3,1,4,4), 'clip_context':'original-full-clip'}
    banks,clip=module.identity_reference_banks(engine,static,original,SimpleNamespace(timesteps=[1000,900,0]),42)
    torch.testing.assert_close(banks[0][0][0],original_banks[1000][0][0])
    torch.testing.assert_close(banks[1][0][0],original_banks[900][0][0])
    assert clip=='original-face-clip'
    assert module.identity_reference_banks(engine,static,original,None,42)[0] is banks


def test_stopping_producer_settles_queued_reference_fences():
    import queue
    import threading
    from concurrent.futures import Future
    from liveact_experiments.step0_stream import StreamingStepZero
    producer = object.__new__(StreamingStepZero)
    producer.queue = queue.Queue()
    producer.stop = threading.Event()
    producer.result_lock = threading.Condition()
    producer.thread = threading.Thread(target=lambda: None)
    producer.thread.start()
    done = Future()
    producer.queue.put(('shot_rebase', {}, done, 'new'))
    producer.queue.put((3, None, None, None, True, 'new'))
    producer.close_run()
    assert producer.queue.empty()
    with pytest.raises(RuntimeError, match='producer stopped'):
        done.result(timeout=.1)


def test_restart_does_not_clear_cache_owned_by_a_live_producer():
    import queue
    import threading
    from types import SimpleNamespace
    from liveact_experiments.step0_stream import StreamingStepZero
    producer = object.__new__(StreamingStepZero)
    cache = producer.cache = {'sentinel': 'old'}
    producer.queue = queue.Queue()
    producer.stop = threading.Event()
    producer.result_lock = threading.Condition()
    producer.thread = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
    producer.graph = False
    with pytest.raises(RuntimeError, match='did not stop'):
        producer.start_run(4, None, None, None, [])
    assert producer.cache is cache
