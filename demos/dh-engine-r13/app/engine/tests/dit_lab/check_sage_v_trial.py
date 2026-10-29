"""Check Sage V bytes/scales/attention on deployed long-context shapes."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys

import torch


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph, result


def elapsed(graph, repeats=30):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repeats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.runtime))
    from liveact_experiments import sage_v_fusion as fused
    from sageattention import sageattn
    from sageattention.quant import per_channel_fp8 as reference
    os.environ['LIVEACT_SAGE_V_FUSED'] = '1'
    torch.manual_seed(42)
    torch.set_num_threads(4)
    reports = []
    with torch.inference_mode():
        for dtype in (torch.float16, torch.bfloat16):
            for layout in ('NHD', 'HND'):
                for tokens in (9360, 11700, 14040, 16380, 18720, 19890):
                    shape = (1,tokens+4,40,128) if layout == 'NHD' else (1,40,tokens+4,128)
                    storage = torch.randn(shape, device='cuda', dtype=dtype)
                    value = storage[:,2:-2] if layout == 'NHD' else storage[:,:,2:-2]
                    kw = dict(tensor_layout=layout, scale_max=2.25, smooth_v=False)
                    expected, scale, _ = reference(value, **kw)
                    actual, actual_scale, _ = fused.sage_per_channel_fp8(value, **kw)
                    assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
                    assert torch.equal(scale.view(torch.uint8), actual_scale.view(torch.uint8))
                    row = dict(dtype=str(dtype), layout=layout, tokens=tokens, exact=True)
                    if dtype == torch.bfloat16 and layout == 'NHD':
                        a, ao = capture(lambda: reference(value, **kw))
                        b, bo = capture(lambda: fused.sage_per_channel_fp8(value, **kw))
                        pairs = []
                        for i in range(7):
                            if i % 2:
                                bt, at = elapsed(b), elapsed(a)
                            else:
                                at, bt = elapsed(a), elapsed(b)
                            pairs.append([at, bt])
                        row.update(baseline_ms=statistics.median(x[0] for x in pairs),
                                   fused_ms=statistics.median(x[1] for x in pairs), samples_ms=pairs)
                        del a,b,ao,bo
                    reports.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k!='samples_ms'}), flush=True)
                    del expected,scale,actual,actual_scale,storage,value
        for qn,kn in ((1170,9360),(2340,14040),(4680,18720),(4680,19890)):
            q=torch.randn(1,qn,40,128,device='cuda',dtype=torch.bfloat16)
            k=torch.randn(1,kn,40,128,device='cuda',dtype=torch.bfloat16)
            v=torch.randn_like(k)
            expected=sageattn(q,k,v,tensor_layout='NHD',is_causal=False)
            try:
                fused.install_sage_v_fusion()
                actual=sageattn(q,k,v,tensor_layout='NHD',is_causal=False)
                assert torch.equal(actual,expected)
            finally:
                fused.uninstall_sage_v_fusion()
            reports.append(dict(query=qn,key=kn,full_attention_exact=True))
            print(json.dumps(reports[-1]),flush=True)
    args.output.write_text(json.dumps(reports,indent=2)+'\n')


if __name__ == '__main__':
    main()
