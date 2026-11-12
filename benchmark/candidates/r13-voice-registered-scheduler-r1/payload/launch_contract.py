"""Validate the launcher actually selected by Slurm before GPU admission."""
import ast
import re
from pathlib import Path


def validate(text,root):
    root=str(root)
    assert '\r' not in text,'launcher must use LF'
    roots=re.findall(r'^R=(.+)$',text,re.M)
    assert roots==[root], 'launcher root does not match package: '+repr(roots)
    for line in ['#!/bin/bash','set -euo pipefail','umask 077','module load apptainer/1.4.5',
                 'cd "$R"','exec python3 -I -B "$R/payload/window_controller.py"',
                 '#SBATCH --gres=gpu:3','#SBATCH --time=02:00:00','#SBATCH --no-requeue',
                 '#SBATCH --signal=B:TERM@60','#SBATCH --exclude=ACD1-12,ACD1-13,ACD1-59,ACD1-56']:
        assert line in text.splitlines(), 'missing exact launcher line: '+line
    assert '[ "$(readlink -f "$R")" = "$R" ] && [ ! -L "$R" ] || exit 2' in text
    assert text.count('window_controller.py')==1
    return dict(root=root,entry=root+'/payload/window_controller.py',gpu_count=3,hard_seconds=7200)


def preallocation_guard(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Window')
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    assert ast.dump(init.body[0],include_attributes=False)==ast.dump(ast.parse("self.job=os.environ['SLURM_JOB_ID']").body[0],include_attributes=False)
    return True
