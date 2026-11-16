"""Non-compressing FP8 KV -> RoPE + REF2 attention input prototype."""
import torch
import os
_seen = set()
if not torch.__version__.startswith("2.8."):
    raise RuntimeError("Fused KV trial is validated only with torch 2.8")
import triton
import triton.language as tl


@triton.jit
def _kernel(PK, KS, PV, VS, CK, CV, RK, RV, FREQ, OK, OV,
            VALID: tl.constexpr, START: tl.constexpr, CURRENT: tl.constexpr,
            REFS: tl.constexpr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr,
            CKS: tl.constexpr, CKH: tl.constexpr, CVS: tl.constexpr, CVH: tl.constexpr,
            RKS: tl.constexpr, RKH: tl.constexpr, RVS: tl.constexpr, RVH: tl.constexpr,
            BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, head, pair = i // 2560, i // 64 % 40, i % 64
    live = i < (VALID + REFS) * 2560
    history = live & (token < VALID)
    current = history & (token >= START) & (token < START + CURRENT)
    old = history & ~current
    p = token * 5120 + head * 128 + pair * 2
    scale_k = tl.load(KS + token * 40 + head, old, 0).to(tl.float32)
    scale_v = tl.load(VS + token * 40 + head, old, 0).to(tl.float32)
    kr = tl.load(PK + p, old, 0.0).to(tl.float32) * scale_k
    ki = tl.load(PK + p + 1, old, 0.0).to(tl.float32) * scale_k
    vr = tl.load(PV + p, old, 0.0).to(tl.float32) * scale_v
    vi = tl.load(PV + p + 1, old, 0.0).to(tl.float32) * scale_v
    kr, ki = kr.to(tl.bfloat16).to(tl.float32), ki.to(tl.bfloat16).to(tl.float32)
    vr, vi = vr.to(tl.bfloat16), vi.to(tl.bfloat16)
    cp_k = (token - START) * CKS + head * CKH + pair * 2
    cp_v = (token - START) * CVS + head * CVH + pair * 2
    kr = tl.where(current, tl.load(CK + cp_k, current, 0).to(tl.float32), kr)
    ki = tl.where(current, tl.load(CK + cp_k + 1, current, 0).to(tl.float32), ki)
    vr = tl.where(current, tl.load(CV + cp_v, current, 0), vr)
    vi = tl.where(current, tl.load(CV + cp_v + 1, current, 0), vi)
    frame = token // (HEIGHT * WIDTH)
    y, x = token // WIDTH % HEIGHT, token % WIDTH
    row = tl.where(pair < 22, frame, tl.where(pair < 43, y, x))
    fp = row * 128 + pair * 2
    # Match the compiled Torch 2.8 graph: scale/frequency cast round trips are
    # elided, the dequantized K buffer rounds once, and RoPE fuses its first mul.
    cos = tl.load(FREQ + fp, history, 0).to(tl.float32)
    sin = tl.load(FREQ + fp + 1, history, 0).to(tl.float32)
    rr = tl.fma(kr, cos, -(ki * sin))
    ri = tl.fma(kr, sin, ki * cos)
    ref = live & ~history
    rp_k = (token - VALID) * RKS + head * RKH + pair * 2
    rp_v = (token - VALID) * RVS + head * RVH + pair * 2
    rr = tl.where(ref, tl.load(RK + rp_k, ref, 0).to(tl.float32), rr)
    ri = tl.where(ref, tl.load(RK + rp_k + 1, ref, 0).to(tl.float32), ri)
    vr = tl.where(ref, tl.load(RV + rp_v, ref, 0), vr)
    vi = tl.where(ref, tl.load(RV + rp_v + 1, ref, 0), vi)
    tl.store(OK + i * 2, rr, live)
    tl.store(OK + i * 2 + 1, ri, live)
    tl.store(OV + i * 2, vr, live)
    tl.store(OV + i * 2 + 1, vi, live)


def fused(pk, ks, pv, vs, ck, cv, rk, rv, freqs, valid, start, height, width):
    shape = (1, valid + rk.size(1), 40, 128)
    out_k = torch.empty(shape, device=ck.device, dtype=torch.bfloat16)
    out_v = torch.empty_like(out_k)
    _kernel[(triton.cdiv((valid + rk.size(1)) * 2560, 256),)](
        pk, ks, pv, vs, ck, cv, rk, rv, torch.view_as_real(freqs), out_k, out_v,
        valid, start, ck.size(1), rk.size(1), height, width,
        ck.stride(1), ck.stride(2), cv.stride(1), cv.stride(2),
        rk.stride(1), rk.stride(2), rv.stride(1), rv.stride(2), 256,
        num_warps=4, enable_fp_fusion=False)
    return out_k, out_v


@torch.library.custom_op('liveact_trial::fp8_kv_rope_ref', mutates_args=())
def attention_inputs(pk: torch.Tensor, ks: torch.Tensor, pv: torch.Tensor,
                     vs: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor,
                     rk: torch.Tensor, rv: torch.Tensor, freqs: torch.Tensor,
                     valid: int, start: int, height: int, width: int
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    if os.environ.get('LIVEACT_FUSED_KV_DEBUG', '0') == '1':
        key = (str(ck.device), valid, start, ck.size(1))
        if key not in _seen:
            _seen.add(key)
            print(f'[FusedKVInputs] device={ck.device} valid={valid} '
                  f'start={start} current={ck.size(1)} refs={rk.size(1)}', flush=True)
    return fused(pk, ks, pv, vs, ck, cv, rk, rv, freqs, valid, start,
                 height, width)


@attention_inputs.register_fake
def _fake(pk, ks, pv, vs, ck, cv, rk, rv, freqs, valid, start, height, width):
    shape = (1, valid + rk.size(1), 40, 128)
    return ck.new_empty(shape), cv.new_empty(shape)
