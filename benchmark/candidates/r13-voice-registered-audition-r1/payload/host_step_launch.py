"""Independent observation-only scope helper; never infers missing identities.

Slurm 23.11.11 formats NodeList as names and Nodes as a count:
https://raw.githubusercontent.com/SchedMD/slurm/slurm-23-11-11-1/src/api/job_step_info.c
This fixes future capture only. It cannot validate past unscoped records.
"""
import hashlib
import re
import socket
import subprocess

_IDENTITY_KEYS = ('StepId', 'NodeList', 'Nodes', 'State')
_NODE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}')
_TOKEN = re.compile(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=([^\s]*)')


def _same_node(left, right):
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if not _NODE.fullmatch(left) or not _NODE.fullmatch(right):
        return False
    a, b = left.lower(), right.lower()
    if a == b:
        return True
    # A short name may match its FQDN; two different FQDNs never match.
    return ('.' not in a or '.' not in b) and a.split('.')[0] == b.split('.')[0]


def capture(environ, query=subprocess.run, hostname=socket.gethostname):
    proof = dict(job=None, node=None, slurm_step=None, scope_verified=False,
                 source=None, query_exit=None, reason=None, schema='host-step-scope-v2')
    env = {}
    try:
        job = environ.get('SLURM_JOB_ID')
        node = environ.get('SLURMD_NODENAME')
        step = environ.get('SLURM_STEP_ID')
        if not isinstance(job, str) or not re.fullmatch(r'[1-9][0-9]{0,9}', job) or int(job) > 4294967294:
            proof['reason'] = 'missing_or_invalid_job'
            return env, proof
        proof['job'] = job
        env['SLURM_JOB_ID'] = job
        if not _same_node(node, hostname()):
            proof['reason'] = 'missing_or_conflicting_node'
            return env, proof
        proof['node'] = node
        env['SLURMD_NODENAME'] = node
        if isinstance(step, str) and re.fullmatch(r'(?:[0-9]{1,10}|batch|extern)', step):
            if step.isdecimal() and int(step) > 4294967294:
                proof['reason'] = 'invalid_step_environment'
                return env, proof
            proof.update(slurm_step=step, scope_verified=True, source='actual_controller_environment')
            env['SLURM_STEP_ID'] = step
            return env, proof
        if step is not None:
            proof['reason'] = 'invalid_step_environment'
            return env, proof
        cmd = ['scontrol', 'show', 'step', job + '.batch', '--oneliner']
        result = query(cmd, capture_output=True, text=True, timeout=8)
        proof['query_exit'] = result.returncode
        if result.returncode != 0:
            proof['reason'] = 'batch_query_failed'
            return env, proof
        raw = result.stdout
        if not isinstance(raw, str) or len(raw) > 65536 or '\x00' in raw:
            proof['reason'] = 'batch_query_invalid_output'
            return env, proof
        proof['query_stdout_sha256'] = hashlib.sha256(raw.encode('utf-8')).hexdigest()
        lines = [line for line in raw.splitlines() if line.strip()]
        if len(lines) != 1:
            proof['reason'] = 'batch_query_not_one_record'
            return env, proof
        values = {key: [] for key in _IDENTITY_KEYS}
        for key, value in _TOKEN.findall(lines[0]):
            if key in values:
                values[key].append(value)
        proof['identity_field_counts'] = {key: len(value) for key, value in values.items()}
        if any(len(value) != 1 for value in values.values()):
            proof['reason'] = 'batch_query_missing_or_duplicate_identity'
            return env, proof
        fields = {key: value[0] for key, value in values.items()}
        if any(len(value) > 200 for value in fields.values()):
            proof['reason'] = 'batch_query_oversize_identity'
            return env, proof
        proof['scheduler_fields'] = fields
        if (fields['StepId'] != job + '.batch' or fields['Nodes'] != '1'
                or not _same_node(fields['NodeList'], node)
                or not _same_node(fields['NodeList'], hostname())
                or fields['State'] != 'RUNNING'):
            proof['reason'] = 'batch_query_identity_conflict'
            return env, proof
        env['SLURM_STEP_ID'] = 'batch'
        proof.update(slurm_step='batch', scope_verified=True, source='actual_scontrol_batch_step')
    except Exception as exc:
        # Diagnostics cannot break startup. Preserve only identities already checked.
        env.pop('SLURM_STEP_ID', None)
        proof.update(slurm_step=None, scope_verified=False, source=None,
                     reason='scope_capture_' + type(exc).__name__)
    return env, proof
