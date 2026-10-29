"""Guarded source transforms for isolated dev-zjh integration trials."""
import ast


def fix_value_compression(source):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WanSelfAttention')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'v_compress')
    lines = source.splitlines(True)
    original = ''.join(lines[method.lineno - 1:method.end_lineno])
    if original.count('self.memory_proj_k') != 3 or 'self.memory_proj_v' in original:
        raise ValueError('expected the original NHD and fallback V compression paths')
    fixed = original.replace('self.memory_proj_k', 'self.memory_proj_v')
    lines[method.lineno - 1:method.end_lineno] = [fixed]
    return ''.join(lines)


def add_sage_v_hook(source):
    old = 'import torch\n'
    if source.count(old) != 1:
        raise ValueError('model torch import changed')
    new = old + '''if os.environ.get("LIVEACT_SAGE_V_FUSED", "0") == "1":
    from liveact_experiments.sage_v_fusion import install_sage_v_fusion
    if not install_sage_v_fusion():
        raise RuntimeError("Sage V fusion was requested but not installed")
    print("[SageVFusion] installed before model compilation", flush=True)
'''
    return source.replace(old, new)


def _class_method(source, cls_name, method_name):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    return ''.join(source.splitlines(True)[node.lineno - 1:node.end_lineno]) + '\n'


def add_epilogue(model, fp4, upstream_fp4):
    old = 'class FP4QKV(nn.Module):'
    if fp4.count(old) != 1:
        raise ValueError('FP4QKV declaration changed')
    method = _class_method(upstream_fp4, 'FP4Linear', 'forward_gate_residual')
    fp4 = fp4.replace(old, method + '\n\n' + old)
    fp4 = fp4.replace('import torch.nn as nn\n', 'import torch.nn as nn\nfrom liveact_experiments.dev_zjh_gemm_trial import load_gate_residual as _load_nvfp4_gate_residual_kernel\n')
    old = '            roi_plan=None):\n        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim'
    new = '            roi_plan=None, output_residual=None, output_gate=None):\n        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim'
    if model.count(old) != 1:
        raise ValueError('self attention signature changed')
    model = model.replace(old,new)
    old = '''        # output
        x = x.flatten(2)
        x = self.o(x)
        return x, None
'''
    new = '''        # output
        x = x.flatten(2)
        fused_residual = False
        if output_residual is not None and output_gate is not None and isinstance(self.o, FP4Linear):
            fused_x = self.o.forward_gate_residual(x, output_gate, output_residual)
            if fused_x is not None:
                x = fused_x
                fused_residual = True
        if not fused_residual:
            x = self.o(x)
        if output_residual is not None:
            return x, None, fused_residual
        return x, None
'''
    if model.count(old) != 1:
        raise ValueError('self attention output changed')
    model = model.replace(old,new)
    old = '''        y, x_ref_attn_map = self.self_attn(
            attn_input, seq_lens, grid_sizes,
            freqs, kv_cache=kv_cache, start_idx=start_idx, end_idx=end_idx,
            update_cache=update_cache, roi_plan=roi_plan)
        # with amp.autocast(dtype=torch.float32):
        x = x + y * e[2]
'''
    new = '''        y, x_ref_attn_map, fused_attn_residual = self.self_attn(
            attn_input, seq_lens, grid_sizes,
            freqs, kv_cache=kv_cache, start_idx=start_idx, end_idx=end_idx,
            update_cache=update_cache, roi_plan=roi_plan,
            output_residual=x, output_gate=e[2])
        # with amp.autocast(dtype=torch.float32):
        x = y if fused_attn_residual else x + y * e[2]
'''
    if model.count(old) != 1:
        raise ValueError('block self attention call changed')
    return model.replace(old,new),fp4


def add_cross_kv(model, fp4, upstream_fp4):
    tree = ast.parse(upstream_fp4)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FP4ProjectionPair')
    text = ''.join(upstream_fp4.splitlines(True)[node.lineno - 1:node.end_lineno])+'\n'
    # Preserve the existing narrow buffers for the streaming step0 model-copy
    # contract. The wide buffers are independent concatenations, never views.
    method = _class_method(upstream_fp4, 'FP4ProjectionPair', '_release_narrow_packed_buffers').rstrip('\n')
    replacement = '    def _release_narrow_packed_buffers(self) -> None:\n        pass'
    if text.count(method) != 1:
        raise ValueError('pair buffer release changed')
    text = text.replace(method,replacement)
    old = 'def enable_fp4_gemm(\n'
    if fp4.count(old) != 1:
        raise ValueError('FP4 enable declaration changed')
    fp4 = fp4.replace(old,text+'\n\n'+old)
    fp4 = fp4.replace('import torch.nn as nn\n','import torch.nn as nn\nfrom liveact_experiments.dev_zjh_gemm_trial import load_pair as _load_nvfp4_per_col_alpha_kernel\n')
    old = '    return model\n'
    if fp4.count(old) != 1:
        raise ValueError('FP4 enable return changed')
    new = '''    if _load_nvfp4_per_col_alpha_kernel() is not None:
        for _, module in list(model.named_modules()):
            if type(module).__name__ == "WanI2VCrossAttention":
                module._fp4_kv = FP4ProjectionPair(module.k, module.v)
                module._fp4_kv_img = FP4ProjectionPair(module.k_img, module.v_img)
    return model
'''
    fp4 = fp4.replace(old,new)
    old = '''        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
'''
    new = '''        if hasattr(self, "_fp4_kv"):
            k, v = self._fp4_kv(context)
            k_img, v_img = self._fp4_kv_img(context_img)
            k = self.norm_k(k).view(b, -1, n, d)
            v = v.view(b, -1, n, d)
            k_img = self.norm_k_img(k_img).view(b, -1, n, d)
            v_img = v_img.view(b, -1, n, d)
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)
            k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
            v_img = self.v_img(context_img).view(b, -1, n, d)
'''
    if model.count(old) != 1:
        raise ValueError('cross attention projection changed')
    return model.replace(old,new),fp4


def refresh_step0_pairs(source):
    old = '            self.raw_model = model\n'
    if source.count(old) != 1:
        raise ValueError('step0 model finalization changed')
    new = '''            # Refresh wide projections after source-model packed weights have
            # been copied. Narrow projections retain their existing paths.
            for module in model.modules():
                refresh = getattr(module, "_refresh_wide_cache_if_ready", None)
                if refresh is not None:
                    refresh()
            self.raw_model = model
'''
    return source.replace(old,new)
