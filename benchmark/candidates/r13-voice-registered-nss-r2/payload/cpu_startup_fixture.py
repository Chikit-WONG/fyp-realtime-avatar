"""Explicit CPU-only scheduler/source/qualification fixtures for REAL entry functions.

Never use in GPU execution. No Slurm allocation is made or borrowed. Production
entry source is imported unchanged; fake RUNNING metadata is only a parser input.
"""
from contextlib import ExitStack,contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib,json,os,socket,subprocess,time

def sha(raw):return hashlib.sha256(raw).hexdigest()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')

@contextmanager
def startup_context(candidate,root,job='999922',mode='good'):
    assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert os.environ.get('R13_CPU_NO_REAL_SLURM')=='1'
    import reference_contract as c,host_step_launch
    root=Path(root);candidate=Path(candidate)
    assert root.is_relative_to(candidate/'state') and root.resolve()==root
    root.mkdir(parents=True,exist_ok=False);(root/'payload').mkdir()
    q=dict(passed=True,gpu_used=False,phase='registered_auditions',payload_sha256='2'*64,
        whole_module_compile=True,actual_module_imports=True,CPU_HTTP_WebRTC=True,entry=True,
        source_models=True,allocator=True,TTS_libraries=True,VAD=True,independent_final_audit=True,
        EXPLICIT_CPU_FIXTURE_NOT_DEPLOYMENT_QUALIFICATION=True)
    qraw=(json.dumps(q,sort_keys=True)+'\n').encode();(root/'cpu-validation-complete.json').write_bytes(qraw)
    binding=dict(job=job,reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256=sha(qraw))
    dump(root/'payload/job-binding.json',binding)
    for name in ('trial-authorization.json','user-message-source.json','originals/S1.wav','originals/R5.wav'):
        target=root/'payload'/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((candidate/'payload'/name).read_bytes())
    state=root/'state'/job;state.mkdir(parents=True)
    for name in ('assets','voice-cache'):(state/name).mkdir()
    (state/'voxcpm-proxy.log').write_bytes(b'explicit CPU fixture; no HTTP or model in this entry unit\n')
    config=dict(explicit_CPU_fixture=True);dump(state/'tts-configuration.json',config)
    node=socket.gethostname().split('.')[0]
    ready=dict(binding=binding,node=node,step='batch',service_ready=True,owned_gpu_admission=True,
        private_cache_verified=True,budget_reserved=True,deadline_epoch=time.time()+180,
        assets='state/'+job+'/assets',voice_cache='state/'+job+'/voice-cache',proxy_log='state/'+job+'/voxcpm-proxy.log',
        tts_configuration_path='state/'+job+'/tts-configuration.json',tts_configuration_sha256=sha((state/'tts-configuration.json').read_bytes()),
        gateway_url='http://127.0.0.1:18507',omni_url='http://127.0.0.1:18506',builtin_speaker='spk_bcec238c7c9543fe',
        EXPLICIT_CPU_READY_FIXTURE=True)
    if mode=='expired_ready':ready['deadline_epoch']=time.time()-1
    if mode=='wrong_ready_binding':ready['binding']=dict(binding,job='999923')
    dump(state/'registered-ready.json',ready)
    if mode=='changed_configuration':(state/'tts-configuration.json').write_text('{}',encoding='utf8')
    if mode=='bad_qualification_hash':(root/'cpu-validation-complete.json').write_bytes(qraw+b' ')
    ffmpeg=(c.OLD/'conda/media-tools-v2/bin/ffmpeg').resolve(strict=True)
    dump(root/'payload/reference-external-sources.json',[dict(resolved=str(ffmpeg),sha256=sha(ffmpeg.read_bytes()))])
    env=dict(SLURM_JOB_ID=job,SLURMD_NODENAME=node,SLURM_STEP_ID='batch',DH_RESERVATION=binding['reservation'],
        DH_PAYLOAD_SHA256=binding['payload_sha256'],DH_QUALIFICATION_SHA256=binding['qualification_sha256'])
    if mode=='foreign_environment':env['DH_PAYLOAD_SHA256']='9'*64
    if mode=='wrong_step':env['SLURM_STEP_ID']='extern'
    start=datetime.fromtimestamp(time.time()-(4000 if mode=='expired_job' else 1)).isoformat()
    fields=dict(JobId=job,JobName=c.JOB_NAME,Account='ckwong627',Partition='acd_u',Requeue='0',Restarts='0',
        NumNodes='1',NumCPUs='12',MinMemoryNode='240G',WorkDir=root.as_posix(),Command=(root/'payload/reference.sbatch').as_posix(),
        TimeLimit='01:00:00',Comment=binding['reservation']+':'+binding['payload_sha256'],UserId='ckwong627(13355)',GroupId='formal(10034)',
        ExcNodeList='ACD1-[12-13,56,59]',ReqTRES='cpu=12,mem=240G,node=1,billing=12,gres/gpu=1',
        AllocTRES='cpu=12,mem=240G,node=1,billing=12,gres/gpu=1',JobState='RUNNING',NodeList=node,StartTime=start)
    if mode=='foreign_node':fields['NodeList']='ACD1-explicit-foreign'
    if mode=='pending_job':fields['JobState']='PENDING'
    job_raw=' '.join(k+'='+v for k,v in fields.items())+'\n'
    step_raw='StepId='+job+'.batch NodeList='+node+' Nodes=1 State=RUNNING\n'
    if mode=='wrong_batch':step_raw=step_raw.replace('Nodes=1','Nodes=2')
    events=[];original_check_output=subprocess.check_output;original_run=subprocess.run
    def job_query(args,*a,**kw):
        if args and args[0]=='scontrol':
            assert args==['scontrol','show','job',job,'--oneliner'],args
            events.append(dict(kind='job_query_fixture',command=args,stdout=job_raw))
            if mode=='missing_scontrol':raise FileNotFoundError('explicit missing executable fixture')
            return job_raw
        return original_check_output(args,*a,**kw)
    def step_query(args,**kw):
        assert args==['scontrol','show','step',job+'.batch','--oneliner'],args
        events.append(dict(kind='batch_query_fixture',command=args,stdout=step_raw))
        return SimpleNamespace(returncode=0,stdout=step_raw,stderr='')
    capture=host_step_launch.capture
    def actual_capture(environ):return capture(environ,query=step_query)
    def source_gate(path,executing=()):
        assert Path(path)==root and executing
        events.append(dict(kind='source_gate_fixture',executing=list(map(str,executing))))
        return dict(payload_sha256=binding['payload_sha256'])
    def qualification_gate(*args):
        events.append(dict(kind='qualification_gate_fixture'))
        if mode=='qualification_failure':raise ValueError('explicit incomplete qualification fixture')
        return q
    evidence=dict(explicit_fixture=True,scheduler_GPU_admission_budget_source_and_qualification_fixtures=True,
        real_Slurm_queries=0,real_GPU=0,job_is_fixture=job,mode=mode,events=events,binding=binding)
    with ExitStack() as stack:
        for item in (patch.object(c,'ROOT',root),patch.dict(os.environ,env),patch.object(c,'sources',source_gate),
            patch.object(c,'qualification',qualification_gate),patch.object(c,'external_sources',return_value=[]),
            patch.object(subprocess,'check_output',job_query),patch.object(host_step_launch,'capture',actual_capture)):
            stack.enter_context(item)
        try:yield dict(root=root,state=state,binding=binding,ready=ready,ffmpeg=ffmpeg,events=events,evidence=evidence,job_raw=job_raw,step_raw=step_raw)
        finally:dump(root/'explicit-fixture-evidence.json',evidence)