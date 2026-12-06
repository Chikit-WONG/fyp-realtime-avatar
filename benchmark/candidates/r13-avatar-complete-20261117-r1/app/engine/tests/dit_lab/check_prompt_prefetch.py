"""Check stage-latched prompt windows without loading a model or CUDA."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.source_root))
from liveact_experiments.stream_prompt_hold import StreamPromptHold
from liveact_experiments.prompt_prefetch import prepare

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'prompt.json'
    hold = StreamPromptHold()
    hold.set_spec('idle')
    path.write_text(json.dumps(dict(prompt='wave', stages=2, after='idle', skip=1)))
    os.utime(path, (100, 100))
    context = ['encoded:idle']
    original = dict(hold.__dict__)
    ready = prepare(hold, str(path), 0, context, lambda text: 'encoded:' + text, 'idle')
    assert hold.__dict__ == original, 'prefetch mutated the live control state'
    assert ready['context'] is context, 'skipped stage changed its prompt'
    assert ready['hold'].skip_left == 0
    observed = [ready['context'][0]]
    for _ in range(3):
        ready = prepare(ready['hold'], str(path), ready['mtime'], ready['context'],
                        lambda text: 'encoded:' + text, ready['label'])
        observed.append(ready['context'][0])
    assert observed == ['encoded:idle', 'encoded:wave', 'encoded:wave', 'encoded:idle']

    path.write_text(json.dumps(dict(prompt='wave', stages=2, after='idle')))
    os.utime(path, (101, 101))
    frozen = prepare(ready['hold'], str(path), ready['mtime'], ready['context'],
                     lambda text: 'encoded:' + text, ready['label'])
    path.write_text('new prompt')
    os.utime(path, (102, 102))
    assert frozen['context'] == ['encoded:wave'], 'late update changed an in-flight stage'
    following = prepare(frozen['hold'], str(path), frozen['mtime'], frozen['context'],
                        lambda text: 'encoded:' + text, frozen['label'])
    assert following['context'] == ['encoded:new prompt']
    assert following['mtime'] == 102
    path.unlink()
    missing = prepare(frozen['hold'], str(path), frozen['mtime'], frozen['context'],
                      lambda text: 'encoded:' + text, frozen['label'])
    assert missing['hold'].__dict__ == frozen['hold'].__dict__
print('skip, finite window, auto-revert, snapshot isolation and late-update checks passed')
