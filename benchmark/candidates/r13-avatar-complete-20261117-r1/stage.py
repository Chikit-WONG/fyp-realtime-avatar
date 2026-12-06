"""Transport accessor only; this file has no upload or submission entrypoint."""
from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
def transport():
 spec=importlib.util.spec_from_file_location('transport',HERE.parent/'dh-engine-upstream-20261025-r1/remote_transport.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
