"""Run only the six predeclared reference requests after controller admission."""
from __future__ import annotations
import os
from pathlib import Path
import socket
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import audition_entry_guard as ownership
import reference_client as rc
import audition_runtime as a

def validate_ready(root,binding,ready,environ,now=None):
    c.validate_binding(binding)
    expected={'SLURM_JOB_ID':binding['job'],'DH_RESERVATION':binding['reservation'],
              'DH_PAYLOAD_SHA256':binding['payload_sha256'],'DH_QUALIFICATION_SHA256':binding['qualification_sha256']}
    c.need(all(environ.get(k)==v for k,v in expected.items()),'entry environment binding conflict')
    c.need(ready.get('binding')==binding and ready.get('phase')=='references','wrong ready binding/phase')
    s=ready.get('scope',{})
    c.need(s.get('scope_verified') is True and s.get('job')==binding['job'] and s.get('slurm_step')=='batch'
        and s.get('source')=='actual_scontrol_batch_step','missing actual batch query proof')
    c.need(s.get('scheduler_fields')=={'StepId':binding['job']+'.batch','NodeList':s.get('node'),'Nodes':'1','State':'RUNNING'},'step fields conflict')
    c.need(environ.get('SLURMD_NODENAME')==s.get('node') and environ.get('SLURM_STEP_ID')=='batch','entry scope conflict')
    c.need(ready.get('service_ready') is True and ready.get('owned_gpu_admission') is True,'missing live service/GPU admission')
    c.need(ready.get('omni_url')=='http://127.0.0.1:'+str(c.PORT),'unexpected endpoint')
    base='state/'+binding['job']+'/'
    c.need(ready.get('output')==base+'references' and ready.get('configuration')==base+'tts-configuration.json','foreign mutable path')
    c.need(c.sha(Path(root)/ready['configuration'])==ready.get('configuration_sha256'),'TTS configuration changed')
    left=ready.get('deadline_epoch',0)-(time.time() if now is None else now)
    c.need(0<left<=c.SOFT_SECONDS,'entry deadline invalid')
    c.need(ready.get('gpu_uuid')==environ.get('CUDA_VISIBLE_DEVICES'),'service and entry device binding conflict')
    return ready

def main():
    root=c.ROOT;binding=c.read(root/'payload/job-binding.json')
    frozen=c.sources(root,[__file__,c.__file__,ownership.__file__,rc.__file__,a.__file__]);c.qualification(root,frozen,binding)
    state=root/'state'/binding['job'];ready=c.read(state/'reference-ready.json')
    validate_ready(root,binding,ready,os.environ)
    c.need(socket.gethostname().split('.')[0].casefold()==ready['scope']['node'].split('.')[0].casefold(),'entry host differs')
    with ownership.phase_lock(state/'audition.lock'):
        c.need(c.read(state/'reference-ready.json')==ready and c.read(root/'payload/job-binding.json')==binding,'phase changed during lock acquisition')
        c.sources(root,[__file__]);c.qualification(root,frozen,binding)
        validate_ready(root,binding,ready,os.environ)
        client=rc.ReferenceClient(root/ready['output'],ready['omni_url'],ready['configuration_sha256'],binding,ready['deadline_epoch'],synthetic_fixture=False)
        try:result=client.references()
        finally:client.close()
    if not ownership.phase_succeeded('references',result):raise SystemExit(2)
if __name__=='__main__':main()
