"""Check actual V compression methods against checkpoint V weights, not K weights."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


def method(path, namespace):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WanSelfAttention')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'v_compress')
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['v_compress']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--convkv', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('convkv_check', args.convkv)
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    weight_map = json.loads((args.checkpoint / 'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    results = []
    pairs = []
    for block in range(40):
        weights = []
        for kind in ('k', 'v'):
            key = f'blocks.{block}.self_attn.memory_proj_{kind}.weight'
            with safe_open(str(args.checkpoint / weight_map[key]), framework='pt', device='cpu') as data:
                weights.append(data.get_tensor(key))
        pairs.append(dict(block=block, equal=torch.equal(*weights),
                          max_abs=float((weights[0].float()-weights[1].float()).abs().max())))
        if block not in (0, 13, 26, 39):
            continue
        modules = []
        for weight in weights:
            mod = torch.nn.Conv1d(5120, 5120, 5, stride=5, groups=5120, bias=False).cuda().bfloat16()
            mod.weight.data.copy_(weight.cuda())
            modules.append(mod)
        obj = SimpleNamespace(memory_proj_k=modules[0], memory_proj_v=modules[1])
        for tokens in (16380, 17550):
            value = torch.randn(1, tokens, 40, 128, device='cuda', dtype=torch.bfloat16)
            reference = modules[1](value.view(1, tokens, 5120).transpose(1, 2)).view(1,40,128,tokens//5).permute(0,3,1,2)
            for nhd in (False, True):
                namespace = dict(_CONVKV_NHD=nhd, _convkv_supported=conv.supported, _convkv_nhd=conv.compress)
                with torch.inference_mode():
                    actual = method(args.candidate, dict(namespace))(obj, value)
                    old = method(args.baseline, dict(namespace))(obj, value)
                row = dict(block=block, tokens=tokens, nhd=nhd,
                           candidate_mismatch=int(torch.count_nonzero(actual != reference)),
                           candidate_max_abs=float((actual-reference).abs().max()),
                           old_mismatch=int(torch.count_nonzero(old != reference)),
                           old_max_abs=float((old-reference).abs().max()))
                results.append(row)
                print(json.dumps(row), flush=True)
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    args.output.write_text(json.dumps(dict(weight_pairs=pairs, checks=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
