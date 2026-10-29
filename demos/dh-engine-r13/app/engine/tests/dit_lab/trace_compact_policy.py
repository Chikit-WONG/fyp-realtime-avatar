"""Explicit test-only prompt override before the traced gateway imports app."""
import hashlib
from pathlib import Path
import runpy
import sys

sys.path.insert(0, '/app')
from engine import host_prompt

policy = Path('/app/engine/_host_policy_compact.txt').read_text()
if not policy.strip():
    raise ValueError('empty experimental host policy')
host_prompt.HOST_POLICY = policy
print('Experimental host policy sha256=' + hashlib.sha256(policy.encode()).hexdigest(), flush=True)
namespace = runpy.run_path('/app/engine/_trace_idle_feed_base.py', run_name='compact_policy_base')
from engine._trace_model_intent import install
install(namespace['engine'].app.Session, namespace['av_trace'].event)
namespace['uvicorn'].run(namespace['engine'].app.app, host='127.0.0.1', port=18081, log_level='info')
