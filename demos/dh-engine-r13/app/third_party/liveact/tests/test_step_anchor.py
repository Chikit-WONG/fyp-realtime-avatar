from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from step_anchor import StepAnchor


def test_reference_kv_is_injected_only_for_steady_stages():
    controller = StepAnchor.__new__(StepAnchor)
    controller.mode = "on"
    controller.reference_count = 2
    controller.step = 500.0
    controller.calls = 0
    controller.samples = []
    reference = torch.full((1, 4, 2), 7.0)
    controller.banks = {500.0: {3: (reference, reference + 1)}}
    key = torch.zeros((1, 6, 2))
    value = torch.ones((1, 6, 2))

    bootstrap = controller.attention_inputs(3, key, value, current_start=5, frame_tokens=2)
    assert bootstrap[0] is key
    assert bootstrap[1] is value

    steady_key, steady_value = controller.attention_inputs(
        3, key, value, current_start=6, frame_tokens=2
    )
    assert steady_key.shape[1] == 10
    assert steady_value.shape[1] == 10
    torch.testing.assert_close(steady_key[:, -4:], reference)
    torch.testing.assert_close(steady_value[:, -4:], reference + 1)


def test_compiled_reference_configuration_is_step_specific():
    controller = StepAnchor.__new__(StepAnchor)
    blocks = [SimpleNamespace(self_attn=SimpleNamespace()) for _ in range(2)]
    controller.model = SimpleNamespace(blocks=blocks)
    controller.banks = {
        900.0: {0: ("k00", "v00"), 1: ("k01", "v01")},
        500.0: {0: ("k10", "v10"), 1: ("k11", "v11")},
    }
    controller.calls = 0

    controller.configure(step_index=1, steady=True)

    assert blocks[0].self_attn._speed_ref_k == "k10"
    assert blocks[1].self_attn._speed_ref_v == "v11"
    assert all(block.self_attn._speed_anchor_enabled for block in blocks)
    assert controller.calls == 2
