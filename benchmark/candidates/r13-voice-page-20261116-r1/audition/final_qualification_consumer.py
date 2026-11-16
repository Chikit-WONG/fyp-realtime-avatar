"""Consume the actual final qualification in actual gateway.main and entry.run.

CPU only. Source/evidence verification, actual JSON, authorization and ffmpeg are
real; scheduler, ready GPU/budget admission, HTTP serving and trial are fixtures.
No actual payload binding is created and no qualification source is patched.
"""
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,os,socket,sys,time
ROOT=Path('/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261116-r3')
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('R13_CPU_NO_REAL_SLURM')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(ROOT/'payload'));sys.path.insert(0,'/app')
import torch
import reference_contract as c,registered_gateway as gateway,registered_entry as entry,host_step_launch
import dual_reference_adapter as a
assert not torch.cuda.is_initialized() and c.ROOT==ROOT and not (ROOT/'payload/job-binding.json').exists()
frozen=c.sources(ROOT);q=c.qualification(ROOT,frozen);external=c.external_sources(ROOT)
qsha=c.sha(ROOT/'cpu-validation-complete.json');snapshot=c.sha(ROOT/'voice-source-manifest.json')
job='999936';binding=dict(job=job,reservation='r-'+'6'*32,payload_sha256=frozen['payload_sha256'],qualification_sha256=qsha)
state=ROOT/'state'/job;state.mkdir(exist_ok=False)
for name in ('assets','voice-cache'):(state/name).mkdir()
c.save(state/'EXPLICIT_CPU_FIXTURE.json',dict(real_Slurm_job=False,real_GPU=False,real_reservation=False,actual_model=False))
(state/'voxcpm-proxy.log').write_bytes(b'CPU final-document consumer fixture; no model or HTTP\n')
c.save(state/'tts-configuration.json',dict(EXPLICIT_CPU_CONFIGURATION_FIXTURE=True))
node=socket.gethostname().split('.')[0]
ready=dict(binding=binding,node=node,step='batch',service_ready=True,owned_gpu_admission=True,private_cache_verified=True,budget_reserved=True,deadline_epoch=time.time()+240,
 assets='state/'+job+'/assets',voice_cache='state/'+job+'/voice-cache',proxy_log='state/'+job+'/voxcpm-proxy.log',tts_configuration_path='state/'+job+'/tts-configuration.json',tts_configuration_sha256=c.sha(state/'tts-configuration.json'),gateway_url='http://127.0.0.1:18507',omni_url='http://127.0.0.1:18506',builtin_speaker='spk_bcec238c7c9543fe',EXPLICIT_CPU_READY_FIXTURE=True)
c.save(state/'registered-ready.json',ready)
env=dict(SLURM_JOB_ID=job,SLURMD_NODENAME=node,SLURM_STEP_ID='batch',DH_RESERVATION=binding['reservation'],DH_PAYLOAD_SHA256=binding['payload_sha256'],DH_QUALIFICATION_SHA256=qsha,DH_INTERNAL_API_KEY='CPU-final-consumer-only')
fields=dict(JobId=job,JobName=c.JOB_NAME,Account='ckwong627',Partition='acd_u',Requeue='0',Restarts='0',NumNodes='1',NumCPUs='12',MinMemoryNode='240G',WorkDir=str(ROOT),Command=str(ROOT/'payload/reference.sbatch'),TimeLimit='01:00:00',Comment=binding['reservation']+':'+binding['payload_sha256'],UserId='ckwong627(13355)',GroupId='formal(10034)',ExcNodeList='ACD1-[12-13,56,59]',ReqTRES='cpu=12,mem=240G,node=1,billing=12,gres/gpu=1',AllocTRES='cpu=12,mem=240G,node=1,billing=12,gres/gpu=1',JobState='RUNNING',NodeList=node,StartTime=datetime.fromtimestamp(time.time()-1).isoformat())
job_raw=' '.join(k+'='+v for k,v in fields.items())+'\n';step_raw='StepId='+job+'.batch NodeList='+node+' Nodes=1 State=RUNNING\n'
events=[];original_read=c.read
import subprocess
original_check_output=subprocess.check_output;capture=host_step_launch.capture
def read(path):
    if Path(path)==ROOT/'payload/job-binding.json':events.append('explicit_binding_read');return dict(binding)
    return original_read(path)
def job_query(args,*values,**kwargs):
    if args and args[0]=='scontrol':
        assert args==['scontrol','show','job',job,'--oneliner'];events.append('explicit_job_reply');return job_raw
    return original_check_output(args,*values,**kwargs)
def step_query(args,**kwargs):
    assert args==['scontrol','show','step',job+'.batch','--oneliner'];events.append('explicit_batch_reply');return SimpleNamespace(returncode=0,stdout=step_raw,stderr='')
def actual_capture(environ):return capture(environ,query=step_query)
class Trial:
    def __init__(self,**kwargs):
        assert kwargs['binding']==binding and kwargs['synthetic_fixture'] is False
        assert set(kwargs['converted'])==set(a.REFS)
        for ref in a.REFS:a.validate_conversion(ref,kwargs['originals'][ref],kwargs['converted'][ref],kwargs['conversion_proofs'][ref])
        events.append('trial_fixture_constructed_after_actual_full_conversion')
    def run(self,plan,builtin):
        a.validate_plan(plan,binding);assert builtin=='spk_bcec238c7c9543fe'
        assert len(plan['registrations'])==2 and len(plan['previews'])==15 and plan['no_retry']
        events.append('two_plus_fifteen_plan_consumed_without_HTTP')
        return dict(passed=True,registrations=plan['registrations'],previews=plan['previews'],EXPLICIT_CPU_TRIAL=True)
    def close(self):events.append('trial_fixture_closed')
with ExitStack() as stack:
    for item in (patch.dict(os.environ,env),patch.object(c,'read',read),patch.object(subprocess,'check_output',job_query),patch.object(host_step_launch,'capture',actual_capture),patch.object(entry.client,'RegisteredTrial',Trial)):
        stack.enter_context(item)
    with patch.object(gateway.uvicorn,'run') as serve:
        gateway.main();serve.assert_called_once_with(gateway.app,host='127.0.0.1',port=18507,access_log=False)
    result=entry.run();assert result['passed']
assert events.count('trial_fixture_closed')==1
with entry.ownership.phase_lock(state/'registered-entry.lock'):pass
assert c.sources(ROOT)==frozen and c.sha(ROOT/'cpu-validation-complete.json')==qsha
assert c.sha(ROOT/'voice-source-manifest.json')==snapshot and c.external_sources(ROOT)==external
assert not (ROOT/'payload/job-binding.json').exists() and not torch.cuda.is_initialized()
proof=dict(passed=True,payload_sha256=frozen['payload_sha256'],qualification_sha256=qsha,source_manifest_sha256=snapshot,
 actual_gateway_main=True,actual_registered_entry_run=True,actual_final_qualification_document=True,actual_sources_and_evidence_SHA_checks=True,actual_external_sources=len(external),real_full_ffmpeg_conversion=True,
 scheduler_replies_are_fixtures=True,ready_GPU_and_budget_are_fixtures=True,uvicorn_and_trial_transport_are_fixtures=True,
 qualification_functions_patched=False,actual_HTTP=0,actual_registrations=0,actual_previews=0,actual_GPU=0,models_loaded=False,CUDA_initialized=False,
 actual_binding_created=False,fixture_job=job,fixture_plan_registrations=2,fixture_plan_previews=15,phase_lock_released=True,events=events,
 source_SHA={name:c.sha(ROOT/'payload'/name) for name in ('registered_gateway.py','registered_entry.py','dual_reference_adapter.py','reference_contract.py')},
 script_sha256=c.sha(__file__),epoch=time.time())
c.save(state/'final-qualification-consumer.json',proof);print(json.dumps(proof))
