from enum import Enum

import pytest

from liveact_experiments.attention_backends import (
    attention_type_name,
    select_xfuser_ring_attention_type,
)


class FakeAttnType(Enum):
    SAGE_AUTO = "sage_auto"
    SAGE_FP8_SM90 = "sage_fp8_sm90"
    TORCH_FLASH = "torch_flash"


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((9, 0), FakeAttnType.SAGE_FP8_SM90),
        ((12, 0), FakeAttnType.SAGE_AUTO),
        ((8, 9), FakeAttnType.SAGE_AUTO),
    ],
)
def test_selects_architecture_compatible_sage_backend(capability, expected):
    assert (
        select_xfuser_ring_attention_type(
            FakeAttnType,
            capability,
            sage_available=True,
        )
        is expected
    )


@pytest.mark.parametrize("capability", [None, (10, 0), (12, 1)])
def test_unknown_architecture_falls_back_to_ring_compatible_torch_flash(capability):
    assert (
        select_xfuser_ring_attention_type(
            FakeAttnType,
            capability,
            sage_available=True,
        )
        is FakeAttnType.TORCH_FLASH
    )


def test_missing_sage_falls_back_even_on_supported_gpu():
    selected = select_xfuser_ring_attention_type(
        FakeAttnType,
        (12, 0),
        sage_available=False,
    )
    assert selected is FakeAttnType.TORCH_FLASH
    assert attention_type_name(selected) == "torch_flash"


def test_missing_torch_flash_fallback_is_an_explicit_error():
    class IncompleteAttnType:
        pass

    with pytest.raises(RuntimeError, match="TORCH_FLASH"):
        select_xfuser_ring_attention_type(
            IncompleteAttnType,
            (10, 0),
            sage_available=False,
        )
