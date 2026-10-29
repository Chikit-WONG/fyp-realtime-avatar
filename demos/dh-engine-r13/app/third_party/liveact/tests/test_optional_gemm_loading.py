"""Disabled fusion must not load libraries; enabled fusion loads before tracing."""
import pytest

torch = pytest.importorskip('torch')


def test_disabled_loaders_do_not_open_libraries(monkeypatch):
    from liveact_experiments import dev_zjh_gemm_trial as fusion
    monkeypatch.setenv('LIVEACT_FP4_ATTN_EPILOGUE', '0')
    monkeypatch.setenv('LIVEACT_FP4_CROSS_KV_WIDE', '0')
    def unexpected():
        raise AssertionError('disabled fusion loaded a library')
    monkeypatch.setattr(fusion, '_load', unexpected)
    assert fusion.load_gate_residual() is None
    assert fusion.load_pair() is None


def test_epilogue_can_be_selected_without_wide_projection(monkeypatch):
    import fp4_gemm
    from liveact_experiments import dev_zjh_gemm_trial as fusion
    events = []
    monkeypatch.setenv('LIVEACT_FP4_ATTN_EPILOGUE', '1')
    monkeypatch.setenv('LIVEACT_FP4_CROSS_KV_WIDE', '0')
    monkeypatch.setattr(fusion, '_load', lambda: events.append('load'))
    model = torch.nn.Module()
    assert fp4_gemm.enable_fp4_gemm(model) is model
    assert events == ['load']
    assert fusion.load_pair() is None
