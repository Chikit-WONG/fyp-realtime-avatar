"""Check that compilation inputs cover runtime burst cache coordinates."""
import argparse
import ast
from dataclasses import replace
from pathlib import Path
import random
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, required=True)
parser.add_argument('--schedule', default='1,2,4')
args = parser.parse_args()
sys.path.insert(0, str(args.source_root))
from liveact_experiments.chunk_plan import HalfOpenRange
from liveact_experiments.flex_plan import RuntimeFlexChunkPlan, resolve_chunk_plan

# Read only the pure planning function; this check requires neither torch nor CUDA.
tree = ast.parse((args.source_root / 'liveact_experiments/dit_warmup.py').read_text())
tree.body = [item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == 'runtime_shapes']
namespace = dict(replace=replace, HalfOpenRange=HalfOpenRange)
exec(compile(tree, '<runtime_shapes>', 'exec'), namespace)
plan = resolve_chunk_plan(args.schedule)

def key(stage):
    return (stage.role, stage.cache_write_latents.start, stage.latent_count,
            stage.compress_before,
            stage.cache_valid_before_latents if stage.compress_before else None)

covered = {key(stage) for stage in namespace['runtime_shapes'](plan)}
rng = random.Random(42)
seen = set()
for _ in range(100):
    runtime = RuntimeFlexChunkPlan(plan)
    for index in range(200):
        if rng.random() < .7:
            runtime.request_burst(rng.choice(((1, 2), (1, 4), (2, 2), (2, 4))))
        stage = runtime.stage(index)
        seen.add(key(stage))
        assert key(stage) in covered, f'missing shape: {key(stage)}'
print({'runtime_stages_checked': 20000, 'observed_shapes': len(seen),
       'warmup_shapes': len(covered), 'missing': 0})
