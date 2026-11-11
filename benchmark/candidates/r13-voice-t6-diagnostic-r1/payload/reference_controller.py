"""One owned H100, 16 predeclared T6 utterances, bounded shutdown. No avatar/registration."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import host_step_launch
import gpu_admission
import tts_link

def shared():
    sp=importlib.util.spec_from_file_location('reference_shared_readonly',c.OLD/'ops-r7/runtime_controller.py')
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def service_environment(b,state,mask):
    env=b.default_env('voxcpm-omni')
    c.need(env.get('VOXCPM_STEPS')=='10' and env.get('VOXCPM_CFG')=='2.0','unexpected reference synthesis parameters')
    env.update(CUDA_VISIBLE_DEVICES=mask,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='/app',PATH=b.runtime_path('voxcpm-omni'),
        LD_LIBRARY_PATH=str(c.OLD/'multimedia/root/usr/lib/x86_64-linux-gnu')+':/usr/local/cuda/lib64:/.singularity.d/libs',
        VOXCPM_OMNI_VENV=str(c.OLD/'conda/voxcpm-omni'),VOXCPM_OMNI_PORT=str(c.PORT),VOXCPM_OMNI_HOST='127.0.0.1',
        VOXCPM_OMNI_CACHE='/runtime-cache/voxcpm-omni',VOXCPM_OMNI_SPEAKER_DIR='/runtime-cache/voxcpm-omni/speakers')
    env=tts_link.configure('voxcpm-omni',env,c.ROOT)
    c.need(env.get('VOXCPM_OMNI_GPU_MEMORY_UTILIZATION')=='0.30' and env.get('VOXCPM_OMNI_MAX_NUM_SEQS')=='1','original service configuration differs')
    return env

def command(b,state,env,gpu=False):
    binds=[f'{c.ROOT}:{c.ROOT}',f'{c.ROOT}/payload:{c.ROOT}/payload:ro',f'{c.OLD}:{c.OLD}:ro',
        f'{c.APP.parent.parent}:{c.APP.parent.parent}:ro',f'{c.APP}:/app:ro',f'{c.OLD}/models:/data/models:ro',
        f'{b.OLD_MODELS}:{b.OLD_MODELS}:ro',f'{state}/model-cache:/data/models/.cache',f'{state}/cache:/cache',
        f'{state}/runtime-cache:/runtime-cache',f'{state}:/state',f'{c.OLD}/runtime/engine-alias:/opt/engine:ro',
        '/data/apps/cuda/12.8:/usr/local/cuda:ro','/data/apps/cuda/13.0:/usr/local/cuda-13.0:ro']
    binds+=tts_link.toolkit_bind('voxcpm-omni',c.ROOT)
    args=[b.APPT,'exec','--cleanenv','--home',str(state/'home')+':/home/ckwong627','--pwd','/app']
    if gpu:args+=['--nv']
    for bind in binds:args+=['--bind',bind]
    host={k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))}
    for k,v in env.items():host['APPTAINERENV_'+k]=str(v)
    host['APPTAINER_CACHEDIR']=str(state/'cache/apptainer')
    return args+[b.SIF],host

def run_logged(args,state,name,env=None,timeout=90):
    p=subprocess.run(args,env=env,capture_output=True,timeout=timeout)
    (state/(name+'.stdout')).write_bytes(p.stdout);(state/(name+'.stderr')).write_bytes(p.stderr)
    c.save(state/(name+'.receipt.json'),dict(command=args,exit=p.returncode,epoch=time.time()))
    c.need(p.returncode==0,name+' failed; see original stdout/stderr')
    return p.stdout.decode('utf8')

def identity(b,state):
    inherited=os.environ.get('CUDA_VISIBLE_DEVICES','')
    def probe(mask,name):
        env=service_environment(b,state,mask);env['DH_EXPECTED_DEVICE_COUNT']='1'
        args,host=command(b,state,env,True)
        raw=run_logged(args+[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(c.ROOT/'payload/cuda_probe.py')],state,name,host,45)
        devices=json.loads(raw);c.need(len(devices)==1,'one CUDA device required');return devices
    devices=probe(inherited,'cuda-inherited');gpu_admission.record_devices(state,devices)
    d=devices[0]
    raw=run_logged(['nvidia-smi','--id='+d['uuid'],'--query-gpu=uuid,name,memory.used,memory.total,mig.mode.current,pci.bus_id,driver_version,index','--format=csv,noheader,nounits'],state,'nvml',timeout=15)
    row=c.gpu_row(d,raw,inherited);gpu_admission.require_idle(d['uuid'],state,'bootstrap')
    c.need(probe(row['nvml']['index'],'cuda-numeric')==devices,'numeric reenumeration differs')
    c.need(probe(d['uuid'],'cuda-uuid')==devices,'UUID reenumeration differs')
    c.need(os.environ.get('CUDA_VISIBLE_DEVICES')==inherited,'inherited CUDA mask changed')
    proof=dict(passed=True,job=os.environ['SLURM_JOB_ID'],inherited_mask=inherited,devices=[row],cuda_context_created=False)
    c.save(state/'gpu-identity.json',proof);return d['uuid']

def group_members(pgids):
    raw=subprocess.check_output(['ps','-eo','pid=,ppid=,pgid=,sid=,args='],text=True,timeout=10)
    out=[]
    for line in raw.splitlines():
        v=line.strip().split(None,4)
        if len(v)==5 and int(v[2]) in pgids:out.append(dict(pid=int(v[0]),ppid=int(v[1]),pgid=int(v[2]),sid=int(v[3]),command=v[4]))
    return out

def cleanup(children,state):
    groups={p.pid for _,p in children}
    before=group_members(groups);c.save(state/'processes-before-cleanup.json',before)
    for group in groups:
        if any(x['pgid']==group for x in before):
            try:os.killpg(group,signal.SIGTERM)
            except ProcessLookupError:pass
    until=time.monotonic()+20
    while group_members(groups) and time.monotonic()<until:
        for _,p in children:p.poll()
        time.sleep(.2)
    for group in {r['pgid'] for r in group_members(groups)}:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    direct=[]
    for name,p in children:
        direct.append(dict(role=name,pid=p.pid,exit=p.wait(timeout=8)))
    until=time.monotonic()+8
    remaining=group_members(groups)
    while remaining and time.monotonic()<until:time.sleep(.2);remaining=group_members(groups)
    proof=dict(all_reaped=not remaining,children=direct,remaining_owned_processes=remaining,epoch=time.time())
    c.save(state/'processes-reaped.json',proof);c.need(proof['all_reaped'],'owned processes remain')
    return proof

def main():
    # Fail before any GPU query or service starts outside the newly bound job.
    c.need(bool(os.environ.get('SLURM_JOB_ID')),'Slurm allocation required')
    binding=c.read(c.ROOT/'payload/job-binding.json');c.validate_binding(binding)
    for name,key in [('SLURM_JOB_ID','job'),('DH_RESERVATION','reservation'),('DH_PAYLOAD_SHA256','payload_sha256'),('DH_QUALIFICATION_SHA256','qualification_sha256')]:
        c.need(os.environ.get(name)==binding[key],'job environment mismatch '+name)
    frozen=c.sources(c.ROOT,[__file__,c.__file__,host_step_launch.__file__,gpu_admission.__file__,tts_link.__file__])
    c.qualification(c.ROOT,frozen,binding);c.external_sources(c.ROOT)
    raw=subprocess.check_output(['scontrol','show','job',binding['job'],'--oneliner'],text=True,timeout=15)
    fields=c.validate_job(raw,binding,socket.gethostname(),True)
    from datetime import datetime
    deadline=datetime.fromisoformat(fields['StartTime']).timestamp()+c.SOFT_SECONDS
    scope_env=dict(os.environ);actual_step=scope_env.pop('SLURM_STEP_ID',None)
    c.need(actual_step in (None,'batch'),'not the bound batch step')
    effective,scope=host_step_launch.capture(scope_env)
    c.need(scope.get('scope_verified') is True and scope.get('slurm_step')=='batch' and scope.get('source')=='actual_scontrol_batch_step','unverified actual batch scope')
    state=c.ROOT/'state'/binding['job'];state.mkdir(exist_ok=False)
    for name in ('cache','runtime-cache','model-cache','home'):(state/name).mkdir()
    c.save(state/'job-launch.json',dict(binding=binding,job_fields=fields,job_query_raw=raw,scope=scope,epoch=time.time()))
    b=shared();models=b.model_check();c.need(models==95,'model admission failed')
    c.save(state/'models.json',dict(verified_files=models,gpu_used=False))
    children=[];logs=[];ended='failed';error=None;stopping=False
    def stop(sig,frame):
        nonlocal stopping;stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def alive():
        c.need(not stopping and time.time()<deadline,'deadline or stop requested')
        c.need(not (state/'stop').exists(),'owned stop requested')
    def launch(name,args,env):
        log=(state/(name+'.log')).open('xb');logs.append(log)
        p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((name,p));c.save(state/(name+'-launch.json'),dict(command=args,pid=p.pid,epoch=time.time(),binding=binding));return p
    try:
        mask=identity(b,state);alive()
        env=service_environment(b,state,mask);env.update(effective)
        env.update(DH_RESERVATION=binding['reservation'],DH_PAYLOAD_SHA256=binding['payload_sha256'],DH_QUALIFICATION_SHA256=binding['qualification_sha256'])
        # CPU linker probe inside the exact production mounts; no model is loaded.
        probe_env=dict(env,CUDA_VISIBLE_DEVICES='');args,host=command(b,state,probe_env,True)
        run_logged(args+[str(c.OLD/'conda/voxcpm-omni/bin/python'),'-B',str(c.ROOT/'payload/tts_link_probe.py')],state,'tts-link-check',host,120)
        link=c.read(state/'tts-link-runtime.json');c.need(link['passed'] and not link['cuda_initialized'],'TTS input qualification failed')
        configuration=dict(environment=env,entrypoint='/app/deploy/entrypoints/voxcpm-omni.sh',
            sampling_artifact=link['artifact'],sampling_sha256=link['artifact_sha256'],external_sources=c.read(c.ROOT/'payload/reference-external-sources.json'),
            new_job_cache=str(state/'runtime-cache'),model_parameters_modified=False)
        c.save(state/'tts-configuration.json',configuration)
        with socket.socket() as held:
            held.bind(('127.0.0.1',c.PORT));held.listen(1)
            args,host=command(b,state,env,True)
        service=launch('voxcpm-omni',args+['/bin/bash','/app/deploy/entrypoints/voxcpm-omni.sh'],host)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        last_health=None
        while True:
            alive();c.need(service.poll() is None,'voice service exited before readiness')
            try:
                with opener.open('http://127.0.0.1:'+str(c.PORT)+'/v1/models',timeout=3) as r:
                    body=r.read(65537);c.need(len(body)<=65536 and r.status==200,'invalid models response');data=json.loads(body)
                    if any(x.get('id')=='voxcpm2' for x in data.get('data',[])):last_health=dict(status=r.status,body=data,epoch=time.time());break
            except Exception:pass
            time.sleep(2)
        c.save(state/'service-ready.json',dict(binding=binding,health=last_health,scope=scope,pid=service.pid,gpu_uuid=mask))
        ready=dict(binding=binding,phase='references',scope=scope,service_ready=True,owned_gpu_admission=True,gpu_uuid=mask,
            omni_url='http://127.0.0.1:'+str(c.PORT),deadline_epoch=deadline,output='state/'+binding['job']+'/references',
            configuration='state/'+binding['job']+'/tts-configuration.json',configuration_sha256=c.sha(state/'tts-configuration.json'))
        c.save(state/'reference-ready.json',ready)
        client_env=dict(env,PATH=b.runtime_path('engine'))
        args,host=command(b,state,client_env,False)
        client=launch('reference-client',args+[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(c.ROOT/'payload/reference_entry.py')],host)
        while client.poll() is None:
            alive();c.need(service.poll() is None,'voice service exited during references');time.sleep(.5)
        c.need(client.returncode==0,'one or more references failed; preserve all attempts')
        ended='reference_generation_complete_awaiting_listening'
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        try:cleanup(children,state)
        finally:
            for log in logs:log.close()
            c.save(state/'controller-end-reason.json',dict(reason=ended,error=error,epoch=time.time(),binding=binding,
                naturalness_improved=None,registration_performed=False,public_voice_catalog_changed=False))
if __name__=='__main__':main()
