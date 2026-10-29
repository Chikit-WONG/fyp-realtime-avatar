import pytest
import torch

from liveact_experiments import sage_v_fusion


def test_disabled_path_uses_original(monkeypatch):
    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "0")
    value = torch.randn(1, 4, 2, 64)
    sentinel = object()

    def original(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(
        sage_v_fusion, "_ORIGINAL_CORE_PER_CHANNEL_FP8", original
    )
    assert sage_v_fusion.sage_per_channel_fp8(
        value, tensor_layout="NHD", scale_max=2.25, smooth_v=False
    ) is sentinel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("tokens", [63, 64, 1170, 2340])
def test_fused_v_preprocess_matches_sage(monkeypatch, dtype, layout, tokens):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sageattention.quant import per_channel_fp8 as reference

    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "1")
    shape = (1, tokens, 4, 128) if layout == "NHD" else (1, 4, tokens, 128)
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    value = torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
    expected, expected_scale, expected_mean = reference(
        value, tensor_layout=layout, scale_max=2.25, smooth_v=False
    )
    actual, actual_scale, actual_mean = sage_v_fusion.sage_per_channel_fp8(
        value, tensor_layout=layout, scale_max=2.25, smooth_v=False
    )
    torch.cuda.synchronize()

    assert expected_mean is actual_mean is None
    torch.testing.assert_close(actual_scale, expected_scale, rtol=0, atol=0)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_split_scale_path_matches_sage_byte_for_byte(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sageattention.quant import per_channel_fp8 as reference

    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "1")
    value = torch.randn(
        1, 7020, 4, 128, device="cuda", dtype=torch.bfloat16
    )
    expected, expected_scale, _ = reference(
        value, tensor_layout="NHD", scale_max=2.25, smooth_v=False
    )
    actual, actual_scale, _ = sage_v_fusion.sage_per_channel_fp8(
        value, tensor_layout="NHD", scale_max=2.25, smooth_v=False
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual_scale, expected_scale, rtol=0, atol=0)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_channel_matches_sage_byte_for_byte(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sageattention.quant import per_channel_fp8 as reference

    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "1")
    value = torch.zeros(
        1, 63, 4, 128, device="cuda", dtype=torch.bfloat16
    )
    expected, expected_scale, _ = reference(
        value, tensor_layout="NHD", scale_max=2.25, smooth_v=False
    )
    actual, actual_scale, _ = sage_v_fusion.sage_per_channel_fp8(
        value, tensor_layout="NHD", scale_max=2.25, smooth_v=False
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual_scale, expected_scale, rtol=0, atol=0)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_sage_attention_output_is_identical(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sageattention import sageattn

    q = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    expected = sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "1")
    try:
        assert sage_v_fusion.install_sage_v_fusion()
        actual = sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
        torch.cuda.synchronize()
    finally:
        sage_v_fusion.uninstall_sage_v_fusion()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_contract_falls_back_for_smoothing(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sageattention.quant import per_channel_fp8 as reference

    monkeypatch.setenv("LIVEACT_SAGE_V_FUSED", "1")
    value = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    expected = reference(
        value, tensor_layout="HND", scale_max=448.0, smooth_v=True
    )
    actual = sage_v_fusion.sage_per_channel_fp8(
        value, tensor_layout="HND", scale_max=448.0, smooth_v=True
    )
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
