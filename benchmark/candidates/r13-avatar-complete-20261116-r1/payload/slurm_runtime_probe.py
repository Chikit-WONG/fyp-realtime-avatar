"""Fail closed on actual job/node/batch identity before any synthesis service starts."""
from __future__ import annotations
import json,os,socket,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import host_step_launch
import slurm_access
import slurm_identity
def main():
    binding=c.read(c.ROOT/'payload/job-binding.json');c.validate_binding(binding)
    for name,key in [('SLURM_JOB_ID','job'),('DH_RESERVATION','reservation'),('DH_PAYLOAD_SHA256','payload_sha256'),('DH_QUALIFICATION_SHA256','qualification_sha256')]:
        c.need(os.environ.get(name)==binding[key],'scheduler probe environment mismatch '+name)
    c.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','scheduler probe is CPU only')
    frozen=c.sources(c.ROOT,[__file__,c.__file__,host_step_launch.__file__,slurm_access.__file__,slurm_identity.__file__])
    c.qualification(c.ROOT,frozen,binding);c.external_sources(c.ROOT)
    state=c.ROOT/'state'/binding['job']
    observation=slurm_identity.collect()
    c.save(state/'scheduler-nss-identity.json',dict(observation=observation,normal_lookup_only=True,epoch=time.time()))
    slurm_identity.validate(observation)
    # The wrapper uses normal Slurm/Munge authentication and supports read-only queries only.
    cmd=['scontrol','show','job',binding['job'],'--oneliner']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
    state=c.ROOT/'state'/binding['job']
    (state/'scheduler-job-query.stdout').write_bytes(result.stdout.encode('utf8'))
    (state/'scheduler-job-query.stderr').write_bytes(result.stderr.encode('utf8'))
    c.need(result.returncode==0,'actual scheduler job query failed')
    fields=c.validate_job(result.stdout,binding,socket.gethostname(),True)
    slurm_identity.validate_scheduler_fields(fields)
    env=dict(os.environ);step=env.pop('SLURM_STEP_ID',None)
    c.need(step in (None,'batch'),'not the bound batch step')
    _,scope=host_step_launch.capture(env)
    c.need(scope.get('scope_verified') is True and scope.get('source')=='actual_scontrol_batch_step' and scope.get('slurm_step')=='batch','actual scheduler batch scope failed')
    proof=dict(passed=True,binding=binding,nss_identity=observation,fields=fields,scope=scope,query_command=cmd,query_exit=result.returncode,CUDA_initialized=False,model_loaded=False,epoch=time.time())
    c.save(state/'scheduler-access-runtime.json',proof)
    print(json.dumps(proof))
if __name__=='__main__':main()
