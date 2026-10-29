"""Small real-GPU numerical gates for the reversible LiveAct adapter.

Run under torchrun with the baseline LiveAct source already on PYTHONPATH.
Each of the two ranks checks its allocated Hopper GPU. No model checkpoint is
loaded, no allocation is requested, and no shared environment is changed.
The same pre-torch, per-rank node-local caches as run_renderer.py are configured.
Production 320x544/SP2 norms (2040 and 2720 tokens, 5120 channels, eps=1e-6)
run first on the fresh cache, twice per shape, before checkpoint loading.

Fixed gates, decided before measurement:
* BF16 attention/full audio layer: relative L2 <= 0.02, max abs <= 0.015625.
* cuDNN FP32 logsumexp: max abs <= 0.01, including a two-part KV merge check.
* BF16 5120-wide norms: relative L2 <= 0.005, max abs <= 0.0625.
All reference/results must be finite; attention and norm outputs must be BF16.
The norm gate allows BF16 rounding-boundary differences in FP32 reductions.
Passing is NOT full-video quality, streaming/cancellation, multi-rank xfuser
collective correctness, or performance acceptance. The actual demo A/B test
must still establish those properties with its unchanged model/configuration.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import traceback

from cudnn_backend import LiveActBackend, MODES, mode_features


ATTENTION_GATE = {"relative_l2": 0.02, "max_abs": 0.015625}
NORM_GATE = {"relative_l2": 0.005, "max_abs": 0.0625}
LSE_GATE = {"max_abs": 0.01}


def compare(torch, actual, reference, limits, *, require_bf16=False):
    if actual.shape != reference.shape:
        raise AssertionError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(reference.shape)}")
    finite = bool(torch.isfinite(actual).all().item() and torch.isfinite(reference).all().item())
    dtype_ok = not require_bf16 or actual.dtype == torch.bfloat16
    if finite:
        difference = actual.float() - reference.float()
        max_abs = float(difference.abs().max().item())
        relative_l2 = float((torch.linalg.vector_norm(difference)
                             / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)).item())
    else:
        # JSON uses null, not non-standard NaN/Infinity literals.
        max_abs, relative_l2 = None, None
    passed = finite and dtype_ok and all(
        {"max_abs": max_abs, "relative_l2": relative_l2}[name] <= threshold
        for name, threshold in limits.items())
    return {"passed": passed, "finite": finite, "dtype_ok": dtype_ok,
            "shape": list(actual.shape), "dtype": str(actual.dtype),
            "max_abs": max_abs, "relative_l2": relative_l2, "limits": limits}


def fp32_attention_reference(torch, q, k, v):
    # The FP32 oracle must not silently use TF32 when the demo enables it.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
        logsumexp = torch.logsumexp(scores, dim=-1)
        output = torch.matmul(torch.softmax(scores, dim=-1), v.float())
        return output, logsumexp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def run_checks(args, report):
    with_attention, with_norm = mode_features(args.mode)
    import torch
    import torch.nn.functional as F
    from yunchang.kernels import AttnType

    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("Use torchrun --nproc_per_node=2 inside the existing allocation")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    model = importlib.import_module("model_liveact.model_memory_sp")
    ring = importlib.import_module("xfuser.core.long_ctx_attention.ring.ring_flash_attn")
    if model.USE_SAGEATTN:
        raise RuntimeError("Set FYP_ATTENTION=sdpa exactly as in the baseline")
    generator = torch.Generator(device=device).manual_seed(20261015 + rank)

    def random(shape, scale=1.0):
        return (torch.randn(shape, generator=generator, device=device) * scale).to(torch.bfloat16)

    originals = {
        "selector": ring.select_flash_attn_impl,
        "cross": model.sdpa_attention,
        "audio": model.SingleStreamAttention.forward,
        "rms": model.WanRMSNorm.forward,
        "layer": model.WanLayerNorm.forward,
    }
    flags_before = {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark}
    cases = []
    # Non-multiple sequence lengths exercise actual unpadded score/LSE shapes.
    for seed_case in range(2):
        for name, batch, q_len, k_len in (
            ("self", 1, 129, 257), ("cross_image", 1, 170, 257),
            ("cross_text", 1, 170, 512), ("audio", 3, 170, 32),
        ):
            # Production Q/K/V are NHD-contiguous; the native helper transposes
            # them into strided BHLD views, rather than making contiguous copies.
            q = random((batch, q_len, 40, 128), 0.5 if seed_case else 1.0).transpose(1, 2)
            k = random((batch, k_len, 40, 128), 0.5 if seed_case else 1.0).transpose(1, 2)
            v = random((batch, k_len, 40, 128)).transpose(1, 2)
            reference, lse = fp32_attention_reference(torch, q, k, v)
            if name.startswith("cross"):
                baseline = model.sdpa_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                v.transpose(1, 2)).transpose(1, 2)
            else:
                baseline = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            cases.append({"name": f"{name}-{seed_case}", "kind": name, "q": q, "k": k,
                          "v": v, "reference": reference, "lse": lse, "baseline": baseline})

    # Invoke the real patched audio class, with smaller linear layers but the
    # same 128-wide attention heads and actual SP rank slicing (no collective).
    audio_layer = model.SingleStreamAttention(dim=512, encoder_hidden_states_dim=768,
        num_heads=4, qkv_bias=True, qk_norm=True, norm_layer=model.WanRMSNorm).to(
            device=device, dtype=torch.bfloat16).eval()
    audio_x = random((1, 2 * 4 * 4, 512))
    audio_condition = random((1, 4, 32, 768))
    audio_options = {"sp_size": 2, "sp_rank": rank, "shape": (4, 4, 4), "start_f": 0}
    baseline_audio_layer = audio_layer(audio_x, audio_condition, **audio_options)

    norm_cases = []
    for name, cls, affine in (("rms", model.WanRMSNorm, True),
                              ("layer_plain", model.WanLayerNorm, False),
                              ("layer_affine", model.WanLayerNorm, True)):
        layer = cls(5120) if name == "rms" else cls(5120, elementwise_affine=affine)
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()
        if layer.weight is not None:
            layer.weight.copy_((random((5120,), 0.1).float() + 1.0).to(torch.bfloat16))
        if getattr(layer, "bias", None) is not None:
            layer.bias.copy_(random((5120,), 0.1))
        for scenario, shift, scale in (("normal", 0.0, 1.0), ("shifted", 16.0, 0.5)):
            value = (random((2, 19, 5120), scale).float() + shift).to(torch.bfloat16)
            baseline = layer(value)
            x = value.float()
            if name == "rms":
                reference = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.eps))
                # Required intermediate rounding of actual WanRMSNorm.
                reference = reference.to(torch.bfloat16) * layer.weight
            else:
                reference = F.layer_norm(x, (5120,),
                    layer.weight.float() if layer.weight is not None else None,
                    layer.bias.float() if getattr(layer, "bias", None) is not None else None,
                    layer.eps).to(torch.bfloat16)
            norm_cases.append({"name": f"{name}-{scenario}", "layer": layer, "value": value,
                               "reference": reference, "baseline": baseline})

    report["before_install"] = {
        "attention": {case["name"]: compare(torch, case["baseline"], case["reference"],
                         ATTENTION_GATE, require_bf16=True) for case in cases},
        "norm": {case["name"]: compare(torch, case["baseline"], case["reference"],
                    NORM_GATE, require_bf16=True) for case in norm_cases},
        "audio_layer_called": True,
        "self_baseline": "torch SDPA; original xfuser selector identity saved for restore check",
    }
    backend = LiveActBackend(args.mode, args.vendor_root,
                            args.report_dir / f"adapter-gpu-check-rank-{rank}.json")
    try:
        with backend:
            selected = ring.select_flash_attn_impl(AttnType.TORCH_FLASH) if with_attention else None
            report["installed_paths"] = {
                "selector_changed": ring.select_flash_attn_impl is not originals["selector"],
                "cross_changed": model.sdpa_attention is not originals["cross"],
                "audio_class_changed": model.SingleStreamAttention.forward is not originals["audio"],
                "rms_changed": model.WanRMSNorm.forward is not originals["rms"],
                "layer_changed": model.WanLayerNorm.forward is not originals["layer"],
                "self_selector_is_cudnn_session": (getattr(selected, "__self__", None) is backend.attention)
                    if with_attention else False,
            }
            report["production_norm_cache_gate"] = {"applicable": with_norm}
            if with_norm:
                # Exact v8 production geometry: (320/16)*(544/16)=680 tokens
                # per latent frame; 6/8 latent frames split over two ranks.
                # Production WanModel eps=1e-6 also changes Triton specialization
                # versus WanRMSNorm's standalone default eps=1e-5.
                production_norm = {}
                report["production_norm_cache_gate"] = {
                    "applicable": True,
                    "size": [320, 544], "patch_size": [1, 2, 2],
                    "vae_stride": [4, 8, 8], "latent_blocks": [6, 8],
                    "world_size": 2, "local_tokens": [2040, 2720],
                    "channels": 5120, "eps": 1e-6,
                    "first_fused_norm_calls_in_fresh_rank_cache": True,
                    "cases": production_norm,
                }
                for name, cls, affine in (("rms", model.WanRMSNorm, True),
                                          ("layer_plain", model.WanLayerNorm, False),
                                          ("layer_affine", model.WanLayerNorm, True)):
                    layer = cls(5120, eps=1e-6) if name == "rms" else cls(
                        5120, eps=1e-6, elementwise_affine=affine)
                    layer = layer.to(device=device, dtype=torch.bfloat16).eval()
                    if layer.weight is not None:
                        layer.weight.copy_((random((5120,), 0.1).float() + 1.0).to(torch.bfloat16))
                    if getattr(layer, "bias", None) is not None:
                        layer.bias.copy_(random((5120,), 0.1))
                    original = originals["rms" if name == "rms" else "layer"]
                    for tokens in (2040, 2720):
                        value = random((1, tokens, 5120))
                        before = original(layer, value)
                        if name == "rms":
                            reference = (value.float() * torch.rsqrt(
                                value.float().square().mean(-1, keepdim=True) + layer.eps))
                            reference = reference.to(torch.bfloat16) * layer.weight
                        else:
                            reference = F.layer_norm(value.float(), (5120,),
                                layer.weight.float() if layer.weight is not None else None,
                                layer.bias.float() if getattr(layer, "bias", None) is not None else None,
                                layer.eps).to(torch.bfloat16)
                        key = f"{name}-{tokens}"
                        item = {"baseline_vs_fp32": compare(torch, before, reference, NORM_GATE,
                                                            require_bf16=True), "invocations": []}
                        production_norm[key] = item
                        first_output = None
                        for invocation in range(2):
                            actual = layer(value)
                            torch.cuda.synchronize(device)
                            evidence = {
                                "call": invocation + 1,
                                "cache_phase": ("cold_operator_compile" if tokens == 2040 else "new_grid_reuse")
                                    if invocation == 0 else "same_shape_cached_repeat",
                                "vs_fp32": compare(torch, actual, reference, NORM_GATE, require_bf16=True),
                                "vs_baseline": compare(torch, actual, before, NORM_GATE, require_bf16=True),
                            }
                            if first_output is None:
                                first_output = actual
                            else:
                                evidence["vs_first_call"] = compare(torch, actual, first_output,
                                    {"max_abs": 0.0, "relative_l2": 0.0}, require_bf16=True)
                            item["invocations"].append(evidence)
                            if not all(value["passed"] for value in evidence.values()
                                       if isinstance(value, dict) and "passed" in value):
                                raise AssertionError(f"Production norm numerical gate failed: {key}, call {invocation + 1}")
                        del value, before, reference, actual, first_output
                    del layer
                # Triton 3.4 writes one _norm.json per specialization. Checking the
                # actual fresh rank cache catches missing/invalid compilation metadata
                # immediately, instead of discovering it after checkpoint loading.
                cache_root = Path(os.environ["TRITON_CACHE_DIR"])
                cache_entries = []
                for cache_file in sorted(cache_root.rglob("_norm.json")):
                    parsed = json.loads(cache_file.read_text(encoding="utf-8"))
                    cache_entries.append({"relative_path": str(cache_file.relative_to(cache_root)),
                                          "bytes": cache_file.stat().st_size,
                                          "json_is_object": isinstance(parsed, dict)})
                cache_ok = len(cache_entries) >= 3 and all(
                    item["bytes"] > 0 and item["json_is_object"] for item in cache_entries)
                report["production_norm_cache_gate"]["compiled_norm_metadata"] = cache_entries
                report["production_norm_cache_gate"]["cache_metadata_passed"] = cache_ok
                if not cache_ok:
                    raise AssertionError("Fresh rank cache is missing valid compiled RMS/LayerNorm metadata")
            attention_results = {}
            for case in cases:
                q, k, v = case["q"], case["k"], case["v"]
                if not with_attention:
                    # Keep every attention symbol untouched in baseline/norm-only.
                    actual = (model.sdpa_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                  v.transpose(1, 2)).transpose(1, 2)
                              if case["kind"].startswith("cross") else
                              F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False))
                elif case["kind"] == "self":
                    actual_nhd, lse = selected(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                    actual = actual_nhd.transpose(1, 2)
                elif case["kind"].startswith("cross"):
                    actual = model.sdpa_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                   v.transpose(1, 2)).transpose(1, 2)
                else:
                    actual = model._hopper_cudnn_sdpa(q, k, v, attn_mask=None,
                                                     is_causal=False, dropout_p=0.0)
                result = {"vs_fp32": compare(torch, actual, case["reference"], ATTENTION_GATE, require_bf16=True),
                          "vs_baseline": compare(torch, actual, case["baseline"], ATTENTION_GATE, require_bf16=True)}
                if with_attention and case["kind"] == "self":
                    result["real_lse_vs_fp32"] = compare(torch, lse, case["lse"], LSE_GATE)
                    result["lse_is_fp32"] = lse.dtype == torch.float32
                    middle = k.shape[2] // 2
                    first, lse_first = selected(q.transpose(1, 2), k[:, :, :middle].transpose(1, 2),
                                               v[:, :, :middle].transpose(1, 2))
                    second, lse_second = selected(q.transpose(1, 2), k[:, :, middle:].transpose(1, 2),
                                                 v[:, :, middle:].transpose(1, 2))
                    merged_lse = torch.logaddexp(lse_first.float(), lse_second.float())
                    merged = (first.transpose(1, 2).float() * (lse_first - merged_lse).exp().unsqueeze(-1)
                              + second.transpose(1, 2).float() * (lse_second - merged_lse).exp().unsqueeze(-1))
                    result["two_partition_merge_vs_fp32"] = compare(torch, merged, case["reference"], ATTENTION_GATE)
                    result["merged_lse_vs_fp32"] = compare(torch, merged_lse, case["lse"], LSE_GATE)
                attention_results[case["name"]] = result
            actual_audio_layer = audio_layer(audio_x, audio_condition, **audio_options)
            report["during_install"] = {
                "attention": attention_results,
                "audio_layer_vs_baseline": compare(torch, actual_audio_layer, baseline_audio_layer,
                                                     ATTENTION_GATE, require_bf16=True),
                "norm": {case["name"]: {
                    "vs_fp32": compare(torch, case["layer"](case["value"]), case["reference"], NORM_GATE, require_bf16=True),
                    "vs_baseline": compare(torch, case["layer"](case["value"]), case["baseline"], NORM_GATE, require_bf16=True),
                } for case in norm_cases},
            }
            torch.cuda.synchronize(device)
            report["adapter_after_synchronize"] = backend.write_report()
    finally:
        # Capture restore evidence even if a CUDA error aborts later numerical
        # checks; the context manager has already restored all original symbols.
        report["restored_symbols"] = {
            "selector": ring.select_flash_attn_impl is originals["selector"],
            "cross": model.sdpa_attention is originals["cross"],
            "audio": model.SingleStreamAttention.forward is originals["audio"],
            "rms": model.WanRMSNorm.forward is originals["rms"],
            "layer": model.WanLayerNorm.forward is originals["layer"],
        }
        report["adapter_on_exit"] = backend.report()

    after_cross = {}
    for case in cases:
        if case["kind"].startswith("cross"):
            actual = model.sdpa_attention(case["q"].transpose(1, 2), case["k"].transpose(1, 2),
                                           case["v"].transpose(1, 2)).transpose(1, 2)
            after_cross[case["name"]] = compare(torch, actual, case["baseline"], ATTENTION_GATE, require_bf16=True)
    report["after_restore"] = {
        "cross": after_cross,
        "audio_layer_vs_before": compare(torch, audio_layer(audio_x, audio_condition, **audio_options),
                                           baseline_audio_layer, ATTENTION_GATE, require_bf16=True),
        "norm": {case["name"]: compare(torch, case["layer"](case["value"]), case["baseline"],
                    NORM_GATE, require_bf16=True) for case in norm_cases},
    }
    flags_after = {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                   "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                   "cudnn_benchmark": torch.backends.cudnn.benchmark}
    report["global_flags_restored"] = flags_before == flags_after
    adapter_report = report["adapter_after_synchronize"]
    calls = adapter_report["attention"]["calls"] if with_attention else {}
    norm_calls = adapter_report["norm"]["calls"] if with_norm else {}
    successes = adapter_report["successful_kernel_calls"]
    report["actual_call_count_checks"] = {
        "attention": (all(calls[name] > 0 for name in
            ("self_attention", "cross_attention", "audio_attention"))
            and successes["attention"] > 0) if with_attention else
            adapter_report["attention"] is None and successes["attention"] == 0,
        "norm": (all(norm_calls[name] > 0 for name in ("rms", "layer"))
            and successes["norm"] > 0) if with_norm else
            adapter_report["norm"] is None and successes["norm"] == 0,
    }
    report["positive_actual_call_counts"] = all(report["actual_call_count_checks"].values())
    expected_paths = {
        "selector_changed": with_attention, "cross_changed": with_attention,
        "audio_class_changed": with_attention, "rms_changed": with_norm,
        "layer_changed": with_norm, "self_selector_is_cudnn_session": with_attention,
    }
    report["expected_installed_paths"] = expected_paths
    report["independent_factor_isolation_passed"] = report["installed_paths"] == expected_paths

    def all_numerical_gates(value):
        if isinstance(value, dict):
            return (value.get("passed", True) and value.get("lse_is_fp32", True)
                    and all(all_numerical_gates(item) for item in value.values()))
        if isinstance(value, list):
            return all(all_numerical_gates(item) for item in value)
        return True
    accepted = all(all_numerical_gates(report[phase]) for phase in (
        "before_install", "production_norm_cache_gate", "during_install", "after_restore"))
    accepted = accepted and report["independent_factor_isolation_passed"] and all(report["restored_symbols"].values())
    accepted = accepted and report["global_flags_restored"] and report["positive_actual_call_counts"]
    accepted = accepted and (not with_norm or report["production_norm_cache_gate"]["cache_metadata_passed"])
    report["numerical_gate_passed"] = accepted
    report["device"] = torch.cuda.get_device_name(rank)
    if not accepted:
        raise AssertionError("One or more predeclared GPU numerical/lifecycle gates failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="cudnn_norm")
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    rank = os.environ.get("LOCAL_RANK", "unknown")
    report = {"rank": rank, "mode": args.mode, "status": "running", "numerical_gate_passed": False,
              "full_video_quality_accepted": False, "real_time_accepted": False,
              "distributed_collective_integration_accepted": False,
              "thresholds": {"attention": ATTENTION_GATE, "norm": NORM_GATE, "lse": LSE_GATE}}
    path = args.report_dir / f"gpu-numerical-rank-{rank}.json"
    try:
        # Match run_renderer.py: configure before even the first torch/Triton
        # import, and load only the pure-stdlib helper by its file path.
        cache_source = args.vendor_root / "scripts/hopper_runtime_cache.py"
        spec = importlib.util.spec_from_file_location("_fyp_check_runtime_cache", cache_source)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load per-rank runtime cache configuration")
        cache_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cache_module)
        report["runtime_cache"] = cache_module.configure_rank_cache(args.report_dir)
        import torch
        with torch.no_grad():
            run_checks(args, report)
        report["status"] = "passed"
        print(f"Rank {rank}: GPU kernel numerical gates passed; full-video A/B still required", flush=True)
        code = 0
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
        code = 1
    _write_json(path, report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
