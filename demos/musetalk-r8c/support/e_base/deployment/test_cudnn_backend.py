"""CPU-only lifecycle/guard tests; these do not validate CUDA or video output."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cudnn_backend as adapter


def make_binding(*, attention_fails=False, norm_fails=False):
    class Audio:
        def forward(self, value):
            return value
    class RMS:
        def forward(self, value):
            return value
    class Layer:
        def forward(self, value):
            return value
    model = SimpleNamespace(SingleStreamAttention=Audio, WanRMSNorm=RMS,
                            WanLayerNorm=Layer, sdpa_attention=lambda value: value)
    ring = SimpleNamespace(select_flash_attn_impl=lambda *args, **kwargs: "original")
    norm_module = SimpleNamespace(fused_norm=lambda value: value)

    class AttentionSession:
        def __init__(self, module):
            self.model = module
            self.calls = 0
            self.installed = False
        def native(self, value):
            return value
        def install(self):
            self.model._hopper_cudnn_sdpa = self.native
            self.model._hopper_cudnn_audio_forward = lambda self, value: value
            self.model.SingleStreamAttention.forward = self.model._hopper_cudnn_audio_forward
            if attention_fails:
                raise ValueError("attention install deliberately failed halfway")
            self.model.sdpa_attention = self.native
            ring.select_flash_attn_impl = lambda *args, **kwargs: self.native
            self.installed = True
        def report(self):
            return {"calls": {"test": self.calls}}

    class NormSession:
        def __init__(self, module):
            self.model = module
        def install(self):
            self.model.WanRMSNorm.forward = lambda instance, value: norm_module.fused_norm(value)
            if norm_fails:
                raise ValueError("norm install deliberately failed halfway")
            self.model.WanLayerNorm.forward = lambda instance, value: norm_module.fused_norm(value)
        def report(self):
            return {"calls": {"rms": 0, "layer": 0}, "fallbacks": {"rms": 0, "layer": 0}}
    norm_module.NormSession = NormSession
    return SimpleNamespace(model=model, ring=ring,
        attention_module=SimpleNamespace(NativeCudnnSession=AttentionSession),
        norm_module=norm_module, metadata={"test_runtime": True})


def originals(binding):
    return (binding.model.sdpa_attention, binding.ring.select_flash_attn_impl,
            binding.model.SingleStreamAttention.forward, binding.model.WanRMSNorm.forward,
            binding.model.WanLayerNorm.forward, binding.norm_module.fused_norm)


class BackendLifecycleTests(unittest.TestCase):
    def test_baseline_never_loads_gpu_or_vendor(self):
        with patch.object(adapter, "_load_bindings", side_effect=AssertionError("unexpected load")):
            with adapter.LiveActBackend("baseline", "unused") as backend:
                self.assertEqual(backend.report()["enabled_optimizations"], [])
                self.assertEqual(backend.report()["successful_kernel_calls"], {"attention": 0, "norm": 0})
            self.assertEqual(backend.state, "closed")

    def test_four_factor_combinations_patch_only_requested_symbols(self):
        for mode, attention_on, norm_on in (("baseline", False, False),
                ("cudnn", True, False), ("norm", False, True), ("cudnn_norm", True, True)):
            with self.subTest(mode=mode):
                binding = make_binding()
                before = originals(binding)
                with patch.object(adapter, "_load_bindings", return_value=binding) as load:
                    with adapter.LiveActBackend(mode, "unused") as backend:
                        after = originals(binding)
                        self.assertEqual([old is not new for old, new in zip(before, after)],
                                         [attention_on] * 3 + [norm_on] * 3)
                        self.assertEqual(hasattr(binding.model, "_hopper_cudnn_sdpa"), attention_on)
                        self.assertEqual(hasattr(binding.model, "_hopper_cudnn_audio_forward"), attention_on)
                        self.assertEqual(binding.model.sdpa_attention("attention"), "attention")
                        self.assertEqual(binding.model.WanRMSNorm().forward("norm"), "norm")
                        report = backend.report()
                        self.assertEqual(report["factor_flags"], {"attention": attention_on, "norm": norm_on})
                        self.assertEqual(report["successful_kernel_calls"],
                                         {"attention": int(attention_on), "norm": int(norm_on)})
                        self.assertEqual(report["attention"] is not None, attention_on)
                        self.assertEqual(report["norm"] is not None, norm_on)
                        if mode == "baseline":
                            load.assert_not_called()
                        else:
                            load.assert_called_once_with(backend.vendor_root,
                                with_attention=attention_on, with_norm=norm_on)
                    self.assertEqual(originals(binding), before)
                    self.assertFalse(hasattr(binding.model, adapter._OWNER_SYMBOL))

    def test_norm_only_install_failure_leaves_attention_untouched(self):
        binding = make_binding(norm_fails=True)
        before = originals(binding)
        # If norm-only attempts to install attention, fail before norm itself.
        binding.attention_module = None
        binding.ring = None
        with patch.object(adapter, "_load_bindings", return_value=binding):
            backend = adapter.LiveActBackend("norm", "unused")
            with self.assertRaisesRegex(ValueError, "norm install deliberately failed"):
                backend.install()
            self.assertIs(binding.model.sdpa_attention, before[0])
            self.assertIs(binding.model.SingleStreamAttention.forward, before[2])
            self.assertIs(binding.model.WanRMSNorm.forward, before[3])
            self.assertIs(binding.model.WanLayerNorm.forward, before[4])
            self.assertIs(binding.norm_module.fused_norm, before[5])
            self.assertFalse(hasattr(binding.model, "_hopper_cudnn_sdpa"))
            self.assertFalse(hasattr(binding.model, adapter._OWNER_SYMBOL))
            self.assertEqual(backend.report()["successful_kernel_calls"], {"attention": 0, "norm": 0})

    def test_norm_only_loader_does_not_access_attention_operator_or_helper(self):
        binding = make_binding()
        binding.model.USE_SAGEATTN = False
        binding.model.WanRMSNorm._norm = lambda self, value: value
        # Deliberately no torch.ops, cuDNN.is_available or attention selector:
        # norm-only must not load or depend on the attention adapter at all.
        torch_stub = SimpleNamespace(__version__="test", version=SimpleNamespace(cuda="test"),
            cuda=SimpleNamespace(device_count=lambda: 2, get_device_capability=lambda rank: (9, 0),
                                 get_device_name=lambda rank: "H100 test"),
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 0)))
        root = Path(__file__).resolve().parents[1] / "vendor/SoulX-LiveAct_CuDNN"
        def import_model(name):
            self.assertEqual(name, "model_liveact.model_memory_sp")
            return binding.model
        def load_norm(path, label):
            self.assertEqual(label, "norm")
            self.assertEqual(path.name, "hopper_norm_fused.py")
            return binding.norm_module
        with patch.dict(sys.modules, {"torch": torch_stub}), \
             patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_RANK": "0"}), \
             patch.object(adapter.importlib, "import_module", side_effect=import_model), \
             patch.object(adapter, "_load_file", side_effect=load_norm), \
             patch.object(adapter, "_method_tree", return_value="checked-contract"):
            loaded = adapter._load_bindings(root, with_attention=False, with_norm=True)
        self.assertIsNone(loaded.ring)
        self.assertIsNone(loaded.attention_module)
        self.assertEqual(set(loaded.metadata["helper_sha256"]), {"norm"})
        self.assertIsNone(loaded.metadata["operator_schema"])
        self.assertEqual(loaded.metadata["guarded_model_methods"],
                         ["WanRMSNorm.forward", "WanRMSNorm._norm", "WanLayerNorm.forward"])

    def test_normal_exit_restores_patches_and_reports_successful_invocations(self):
        binding = make_binding()
        before = originals(binding)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            self.assertEqual(Path(directory).resolve().parent, Path(__file__).resolve().parent)
            report_path = Path(directory) / "rank0.json"
            with patch.object(adapter, "_load_bindings", return_value=binding):
                with adapter.LiveActBackend("cudnn_norm", "unused", report_path) as backend:
                    self.assertEqual(binding.model.sdpa_attention("sample"), "sample")
                    self.assertEqual(binding.model.WanRMSNorm().forward("norm sample"), "norm sample")
                    self.assertEqual(backend.report()["successful_kernel_calls"], {"attention": 1, "norm": 1})
                    copied = backend.report()
                    copied["successful_kernel_calls"]["attention"] = 999
                    self.assertEqual(backend.report()["successful_kernel_calls"]["attention"], 1)
                self.assertEqual(originals(binding), before)
                self.assertFalse(hasattr(binding.model, adapter._OWNER_SYMBOL))
                self.assertFalse(hasattr(binding.model, "_hopper_cudnn_sdpa"))
                saved = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["state"], "closed")
                self.assertFalse(saved["vae_overlap_enabled"])
                self.assertFalse(saved["video_quality_accepted"])
                self.assertFalse(saved["fp8_gemm_and_kv_configuration_changed"])

    def test_body_exception_restores_patches(self):
        binding = make_binding()
        before = originals(binding)
        with patch.object(adapter, "_load_bindings", return_value=binding):
            backend = adapter.LiveActBackend("cudnn_norm", "unused")
            with self.assertRaisesRegex(RuntimeError, "generation failure"):
                with backend:
                    raise RuntimeError("generation failure")
            self.assertEqual(originals(binding), before)
            self.assertIn("generation failure", backend.report()["error"])

    def test_partial_attention_install_is_transactional(self):
        binding = make_binding(attention_fails=True)
        binding.model._hopper_cudnn_sdpa = "preexisting helper"
        before = originals(binding)
        with patch.object(adapter, "_load_bindings", return_value=binding):
            backend = adapter.LiveActBackend("cudnn_norm", "unused")
            with self.assertRaisesRegex(ValueError, "halfway"):
                backend.install()
            self.assertEqual(originals(binding), before)
            self.assertEqual(binding.model._hopper_cudnn_sdpa, "preexisting helper")
            self.assertFalse(hasattr(binding.model, "_hopper_cudnn_audio_forward"))
            self.assertFalse(hasattr(binding.model, adapter._OWNER_SYMBOL))
            self.assertEqual(backend.state, "install_failed")

    def test_partial_norm_install_restores_attention_too(self):
        binding = make_binding(norm_fails=True)
        before = originals(binding)
        with patch.object(adapter, "_load_bindings", return_value=binding):
            backend = adapter.LiveActBackend("cudnn_norm", "unused")
            with self.assertRaisesRegex(ValueError, "halfway"):
                backend.install()
            self.assertEqual(originals(binding), before)
            self.assertFalse(hasattr(binding.model, adapter._OWNER_SYMBOL))

    def test_invalid_or_reused_session_is_rejected(self):
        with self.assertRaises(ValueError):
            adapter.LiveActBackend("automatic_fallback", "unused")
        backend = adapter.LiveActBackend("baseline", "unused")
        backend.install()
        with self.assertRaises(RuntimeError):
            backend.install()
        backend.close()
        backend.close()
        with self.assertRaises(RuntimeError):
            backend.install()

    def test_current_v8_methods_match_helper_contract(self):
        root = Path(__file__).resolve().parents[1]
        current_path = root / "source/LiveAct/model_liveact/model_memory_sp.py"
        if not current_path.exists():
            current_path = root / "reference/model_liveact/model_memory_sp.py"
        current = current_path.read_text(encoding="utf-8")
        vendor = (root / "vendor/SoulX-LiveAct_CuDNN/model_liveact/model_memory_sp.py").read_text(encoding="utf-8")
        for cls, method in (("SingleStreamAttention", "forward"), ("WanRMSNorm", "forward"),
                            ("WanRMSNorm", "_norm"), ("WanLayerNorm", "forward")):
            self.assertEqual(adapter._method_tree(current, cls, method),
                             adapter._method_tree(vendor, cls, method), (cls, method))


if __name__ == "__main__":
    unittest.main()
