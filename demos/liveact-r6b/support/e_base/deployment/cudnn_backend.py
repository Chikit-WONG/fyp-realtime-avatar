"""Opt-in, reversible cuDNN adapter for the existing LiveAct v8 renderer.

Only two helper files are loaded from the pinned comparison repository.  Its
model, generator, PCM frontend, FP8 setup and VAE scheduler are NOT imported.
The current renderer remains responsible for its model, precision, FP8 GEMM/KV,
pose conditions, streaming, distributed cancellation and generation settings.

Usage in each torchrun rank, with the existing LiveAct source on sys.path:
    with LiveActBackend(mode, vendor_root, report_path) as backend:
        runpy.run_path(existing_demo_path, run_name="__main__")

CUDA correctness and actual video quality still require the GPU A/B test.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import textwrap
import time
from types import SimpleNamespace
from typing import Any


MODES = ("baseline", "cudnn", "norm", "cudnn_norm")
_OWNER_SYMBOL = "_fyp_cudnn_adapter_owner"
_AUDIO_SYMBOLS = ("_hopper_cudnn_sdpa", "_hopper_cudnn_audio_forward")


def _method_tree(source: str, class_name: str | None = None, name: str | None = None) -> str:
    tree = ast.parse(textwrap.dedent(source))
    if class_name is not None:
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(classes) != 1:
            raise ValueError(f"Expected one {class_name} class in vendor source")
        methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(methods) != 1:
            raise ValueError(f"Expected one {class_name}.{name} method")
        node = methods[0]
    else:
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError("Expected a single unwrapped model method")
        node = tree.body[0]
    # Ignore docstrings/comments, which do not change the numerical contract.
    node.body = [child for child in node.body if not (
        isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant)
        and isinstance(child.value.value, str))]
    return ast.dump(node, include_attributes=False)


def _load_file(path: Path, label: str) -> Any:
    # Do not add vendor to sys.path: that would shadow v8's model_liveact package.
    spec = importlib.util.spec_from_file_location(f"_fyp_cudnn_{label}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load comparison helper: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mode_features(mode: str) -> tuple[bool, bool]:
    """Return independent attention/norm factors; reject implicit fallbacks."""
    if mode not in MODES:
        raise ValueError(f"Unknown comparison backend {mode!r}; expected {MODES}")
    return mode in ("cudnn", "cudnn_norm"), mode in ("norm", "cudnn_norm")


def _load_bindings(vendor_root: Path, *, with_attention: bool, with_norm: bool) -> Any:
    import torch

    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise ValueError("The v8 comparison requires two existing renderer ranks")
    rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if rank not in (0, 1) or torch.cuda.device_count() != 2:
        raise ValueError("Expose the same two renderer GPUs as the baseline")
    if torch.cuda.get_device_capability(rank) != (9, 0):
        raise ValueError("This cuDNN candidate is restricted to Hopper H100/H200")
    schema = None
    if with_attention:
        if not torch.backends.cudnn.is_available():
            raise RuntimeError("PyTorch has no available cuDNN backend")
        operator = torch.ops.aten._scaled_dot_product_cudnn_attention.default
        schema = str(operator._schema)
        if not all(token in schema for token in ("compute_log_sumexp", "dropout_p", "is_causal", "scale")):
            raise RuntimeError("Private cuDNN attention operator schema changed; review required")

    model = importlib.import_module("model_liveact.model_memory_sp")
    if model.USE_SAGEATTN:
        raise ValueError("Keep the baseline FYP_ATTENTION=sdpa selection before installing")
    if hasattr(model, _OWNER_SYMBOL):
        raise RuntimeError("Another comparison adapter already owns this model module")
    ring = None
    if with_attention:
        ring = importlib.import_module("xfuser.core.long_ctx_attention.ring.ring_flash_attn")
        selector_signature = inspect.signature(ring.select_flash_attn_impl)
        if not all(key in selector_signature.parameters for key in ("stage", "attn_processor")):
            raise RuntimeError("xfuser attention selector signature changed; review required")
        self_source = inspect.getsource(model.WanSelfAttention.forward)
        if not any(isinstance(node, ast.Attribute) and node.attr == "TORCH_FLASH"
                   for node in ast.walk(ast.parse(textwrap.dedent(self_source)))):
            raise RuntimeError("Existing SP self-attention does not select TORCH_FLASH")

    source_dir = vendor_root / "model_liveact"
    vendor_model = (source_dir / "model_memory_sp.py").read_text(encoding="utf-8")
    guarded = [("SingleStreamAttention", "forward")] if with_attention else []
    if with_norm:
        guarded += [("WanRMSNorm", "forward"), ("WanRMSNorm", "_norm"), ("WanLayerNorm", "forward")]
    for class_name, method_name in guarded:
        existing = inspect.getsource(getattr(getattr(model, class_name), method_name))
        if _method_tree(existing) != _method_tree(vendor_model, class_name, method_name):
            raise RuntimeError(f"{class_name}.{method_name} differs from guarded helper contract")

    files = {"attention": source_dir / "native_cudnn_attention.py"} if with_attention else {}
    if with_norm:
        files["norm"] = source_dir / "hopper_norm_fused.py"
    helpers = {name: _load_file(path, name) for name, path in files.items()}
    return SimpleNamespace(
        model=model, ring=ring, attention_module=helpers.get("attention"),
        norm_module=helpers.get("norm"),
        metadata={
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu_name": torch.cuda.get_device_name(rank), "local_rank": rank,
            "operator_schema": schema,
            "helper_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
            "guarded_model_methods": [f"{cls}.{method}" for cls, method in guarded],
        },
    )


class LiveActBackend:
    """Process-local patches with transactional install and explicit audit counts.

    Install before constructing/starting the renderer and close only after its
    workers have stopped. Patches apply to the v8 model classes in this process;
    they must not be toggled underneath an active generation thread.
    """

    def __init__(self, mode: str, vendor_root: str | Path,
                 report_path: str | Path | None = None, *, report_interval: float = 5.0):
        self.with_attention, self.with_norm = mode_features(mode)
        self.mode = mode
        self.vendor_root = Path(vendor_root).resolve()
        self.report_path = Path(report_path) if report_path is not None else None
        self.report_interval = max(1.0, float(report_interval))
        self._last_report = 0.0
        self.state = "created"
        self.error: str | None = None
        self.bindings = None
        self.attention = None
        self.norm = None
        self._snapshots: list[tuple[Any, str, bool, Any]] = []
        self.successful_kernels = {"attention": 0, "norm": 0}
        self.metadata: dict[str, Any] = {}

    def _remember(self, owner: Any, name: str) -> None:
        self._snapshots.append((owner, name, name in vars(owner), vars(owner).get(name)))

    def _restore(self) -> None:
        # Upstream install() sets its installed flag only at the end. Restore
        # from our snapshot even if it raises halfway through modifying audio.
        for owner, name, existed, previous in reversed(self._snapshots):
            if existed:
                setattr(owner, name, previous)
            else:
                vars(owner).pop(name, None)
        self._snapshots.clear()
        if self.attention is not None:
            self.attention.installed = False

    def _kernel_completed(self, kind: str) -> None:
        self.successful_kernels[kind] += 1
        now = time.monotonic()
        if self.report_path is not None and now - self._last_report >= self.report_interval:
            self.write_report()

    def install(self) -> "LiveActBackend":
        if self.state != "created":
            raise RuntimeError("A comparison adapter instance can only be installed once")
        self.state = "installing"
        try:
            if self.mode != "baseline":
                binding = _load_bindings(self.vendor_root, with_attention=self.with_attention,
                                         with_norm=self.with_norm)
                self.bindings = binding
                self.metadata = binding.metadata
                model = binding.model
                self._remember(model, _OWNER_SYMBOL)
                setattr(model, _OWNER_SYMBOL, self)
                if self.with_attention:
                    self._remember(binding.ring, "select_flash_attn_impl")
                    self._remember(model, "sdpa_attention")
                    self._remember(model.SingleStreamAttention, "forward")
                    for name in _AUDIO_SYMBOLS:
                        self._remember(model, name)
                if self.with_norm:
                    self._remember(model.WanRMSNorm, "forward")
                    self._remember(model.WanLayerNorm, "forward")
                    self._remember(binding.norm_module, "fused_norm")

                if self.with_attention:
                    self.attention = binding.attention_module.NativeCudnnSession(model)
                    native = self.attention.native
                    def counted_native(*args, **kwargs):
                        result = native(*args, **kwargs)
                        self._kernel_completed("attention")
                        return result
                    self.attention.native = counted_native
                    self.attention.install()
                if self.with_norm:
                    fused = binding.norm_module.fused_norm
                    def counted_norm(*args, **kwargs):
                        result = fused(*args, **kwargs)
                        self._kernel_completed("norm")
                        return result
                    binding.norm_module.fused_norm = counted_norm
                    self.norm = binding.norm_module.NormSession(model)
                    self.norm.install()
            self.state = "active"
            self.write_report()
            return self
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = "install_failed"
            self._restore()
            self.write_report()
            raise

    def report(self) -> dict[str, Any]:
        return copy.deepcopy({
            "mode": self.mode, "state": self.state, "error": self.error,
            "rank": os.environ.get("RANK"),
            "enabled_optimizations": (["native_cudnn_bf16_attention"] if self.with_attention else [])
                + (["fused_bf16_norm_fp32_reduction"] if self.with_norm else []),
            "factor_flags": {"attention": self.with_attention, "norm": self.with_norm},
            "successful_kernel_calls": self.successful_kernels,
            "attention": self.attention.report() if self.attention is not None else None,
            "norm": self.norm.report() if self.norm is not None else None,
            "runtime": self.metadata,
            "vae_overlap_enabled": False,
            "fp8_gemm_and_kv_configuration_changed": False,
            "model_weights_steps_dimensions_changed": False,
            "streaming_pose_and_cancellation_changed": False,
            "torch_global_backend_flags_changed": False,
            "norm_reduction_order_may_differ": self.with_norm,
            "gpu_numerical_validation_accepted": False,
            "video_quality_accepted": False,
            "real_time_accepted": False,
        })

    def write_report(self) -> dict[str, Any]:
        data = self.report()
        if self.report_path is not None:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.report_path.with_name(self.report_path.name + f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temp, self.report_path)
        self._last_report = time.monotonic()
        return data

    def close(self) -> None:
        if self.state == "closed":
            return
        self._restore()
        self.state = "closed"
        self.write_report()

    def __enter__(self) -> "LiveActBackend":
        return self.install()

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc is not None:
            self.error = f"{type(exc).__name__}: {exc}"
        self.close()
        return False
