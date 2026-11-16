"""FastBeamDecoder 必须与官方 beam search 输出完全一致。"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from server.asr.firered_decode import FastBeamDecoder  # noqa: E402


def _tiny_model(seed: int = 0):
    src_root = "third_party/FireRedASR"
    import sys

    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from fireredasr.models.fireredasr_aed import FireRedAsrAed

    args = SimpleNamespace(
        idim=80, odim=64, n_layers_enc=2, n_layers_dec=2, n_head=2,
        d_model=32, d_inner=64, residual_dropout=0.0, dropout_rate=0.0,
        kernel_size=5, pe_maxlen=64, sos_id=3, eos_id=4, pad_id=2,
    )
    torch.manual_seed(seed)
    return FireRedAsrAed(args).eval()


@pytest.mark.parametrize("beam", [1, 3])
def test_fast_beam_matches_reference(beam):
    model = _tiny_model()
    decoder = FastBeamDecoder(model.decoder)
    feats = torch.randn(2, 40, 80)
    lengths = torch.tensor([40, 28], dtype=torch.long)
    with torch.no_grad():
        enc_out, _, enc_mask = model.encoder(feats, lengths)
        ref = model.transcribe(
            feats, lengths, beam_size=beam, nbest=1, decode_max_len=0,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
        )
        fast = decoder.search(
            enc_out, enc_mask, beam_size=beam, nbest=1, decode_max_len=0,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
        )
    for n in range(2):
        assert fast[n][0]["yseq"].tolist() == ref[n][0]["yseq"].tolist()
