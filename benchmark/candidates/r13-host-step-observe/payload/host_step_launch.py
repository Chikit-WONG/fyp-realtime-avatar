"""Observation scope only; failure never changes launch, routing or output."""
import re, socket, subprocess

def capture(environ, query=subprocess.run, hostname=socket.gethostname):
    job=environ.get('SLURM_JOB_ID'); node=environ.get('SLURMD_NODENAME'); step=environ.get('SLURM_STEP_ID')
    proof=dict(job=None,node=None,slurm_step=None,scope_verified=False,source=None,query_exit=None,reason=None)
    if not isinstance(job,str) or not re.fullmatch(r'[1-9][0-9]*',job):
        proof['reason']='missing_or_invalid_job';return {},proof
    proof['job']=job
    if not isinstance(node,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,160}',node) or node.split('.')[0].lower()!=hostname().split('.')[0].lower():
        proof['reason']='missing_or_conflicting_node';return {'SLURM_JOB_ID':job},proof
    proof['node']=node; env=dict(SLURM_JOB_ID=job,SLURMD_NODENAME=node)
    if isinstance(step,str) and re.fullmatch(r'(?:[0-9]+|batch|extern)',step):
        proof.update(slurm_step=step,scope_verified=True,source='actual_controller_environment');env['SLURM_STEP_ID']=step;return env,proof
    if step is not None:
        proof['reason']='invalid_step_environment';return env,proof
    try:
        cmd=['scontrol','show','step',job+'.batch','--oneliner']
        result=query(cmd,capture_output=True,text=True,timeout=8)
        proof['query_exit']=result.returncode
        if result.returncode!=0:proof['reason']='batch_query_failed';return env,proof
        fields=dict(re.findall(r'(\w+)=([^ ]+)',result.stdout.strip()))
        # Retain only non-secret scheduler identity fields, not an environment dump.
        proof['scheduler_fields']={k:fields.get(k) for k in ('StepId','Nodes')}
        if fields.get('StepId')!=job+'.batch' or fields.get('Nodes','').split('.')[0].lower()!=node.split('.')[0].lower():
            proof['reason']='batch_query_identity_conflict';return env,proof
        env['SLURM_STEP_ID']='batch';proof.update(slurm_step='batch',scope_verified=True,source='actual_scontrol_batch_step')
    except Exception as exc:proof['reason']='batch_query_'+type(exc).__name__
    return env,proof
