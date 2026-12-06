"""Exercise the new full source composition in clean CPU-only containers."""
from pathlib import Path
import hashlib, importlib.util, json, subprocess, time

F=Path(__file__).resolve().parent;P=F.parent.parent
N=F.parent/'r13-avatar-voice-interactive-20261116-r1'
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
R3='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261116-r3'
PAGE='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()

def main():
    d=F/'validation/composed-cpu-r1';d.mkdir(exist_ok=False)
    manifest=json.loads((F/'source-composition.json').read_bytes())['files']
    cfg=json.loads((F/'runtime-features.json').read_bytes())
    tools={}
    for folder,remote in [('pytest','pytest'),('pytest_asyncio','pytest_asyncio')]:
        root=N/'validation-tooling'/folder
        if root.is_dir():
            for f in root.rglob('*'):
                if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.pyc','.exe'):
                    tools[remote+'/'+f.relative_to(root).as_posix()]=sha(f.read_bytes())
    assert len(tools)>150
    program='ROOT='+repr(ROOT)+'\nR3='+repr(R3)+'\nPAGE='+repr(PAGE)+'\nEXPECTED='+repr(manifest)+'\nCFG='+repr(cfg)+'\nTOOLS='+repr(tools)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);base=r/'state/composed-cpu-r1';base.mkdir(exist_ok=False)
for n,row in EXPECTED.items():
    raw=(r/n).read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],n
compiled=0
for n in EXPECTED:
    if n.endswith('.py'):compile((r/n).read_bytes(),str(r/n),'exec',dont_inherit=True);compiled+=1
for n,digest in TOOLS.items():assert hashlib.sha256((Path(PAGE)/'tools'/n).read_bytes()).hexdigest()==digest,n
sys.path.insert(0,R3+'/payload');import reference_controller as ctrl,reference_contract as c
b=ctrl.shared();records=[]
gateway_paths=['/app/engine/tests/test_gateway.py','/app/engine/tests/test_image_voice_session.py','/app/engine/tests/test_avatar_ready.py']
worker_names=['producer_profile','host_allocator','prompt_state','decode_diagnostics','boundary_probe','boundary_analysis','boundary_binding','post_backend_cases','host_step_probe','host_step_binding','gesture_history','coalesced_undo','resident_undo','restart_latency','owned_action','cadence','frame_budget','history_span','host_pool','segmented_host','pageable_history','restart_prime']
# Match the original qualification's source predicates; these two optional
# experimental APIs are absent from the byte-exact AY runtime.
worker_source=(r/'app/third_party/liveact/liveact_experiments/playback_rewind.py').read_text()
optional_predicates={'restart_latency':'restore_owned_pair', 'pageable_history':'host_pin_memory=True'}
selection={name: needle in worker_source for name,needle in optional_predicates.items()}
worker_names=[name for name in worker_names if name not in selection or selection[name]]
assert selection=={'restart_latency':False,'pageable_history':False}
(base/'test-selection.json').write_text(json.dumps(dict(optional=selection, selected=worker_names),indent=2)+'\n')
worker_paths=['/opt/liveact/tests/test_playback_rewind.py','/opt/liveact/tests/test_chunk_schedule_api.py','/opt/liveact/tests/test_rewind_audio_wait.py']+[R3+'/payload/test_'+n+'.py' for n in worker_names]
for role,paths in [('engine',gateway_paths),('liveact',worker_paths)]:
    state=base/role;state.mkdir()
    for n in ('cache','runtime-cache','model-cache','home','assets','images','voices'):(state/n).mkdir()
    env=b.default_env(role);env.update(CFG['gateway' if role=='engine' else 'worker'])
    env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONPATH='/app:/opt/liveact',PATH=b.runtime_path(role),LD_LIBRARY_PATH=str(c.OLD/'multimedia/root/usr/lib/x86_64-linux-gnu')+':/usr/local/cuda/lib64:/.singularity.d/libs',ASR_IMPL='mock',LLM_IMPL='mock',TTS_IMPL='mock',VAD_IMPL='energy',SMART_TURN_IMPL='none',TEXT_EOT_IMPL='heuristic',LIVEACT_ENABLED='false',LIVEACT_PERSISTENT='false',LIVEACT_VARIANT='V',TTS_PREWARM_OPENERS='false',DH_PLATFORM_ASSETS='/state/assets',DH_PUBLIC_IMAGES_DIR='/state/images',DH_PUBLIC_VOICES_DIR='/state/voices',DH_STUN_URL='',DH_INTERNAL_API_KEY='CPU-test-key-only',DH_PLATFORM_BASE_URL='',DH_PLATFORM_API_KEY='',DH_AGENT_API_KEY='',DH_CPU_REVISION='AY',EXTRA_LANGS='',TTS_SPK_ID='demo_spk',VOXCPM_SPEAKER_ID='demo_spk',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    args,host=ctrl.command(b,state,env,False)
    for i,arg in enumerate(args):
        if arg==str(c.ROOT)+':'+str(c.ROOT):args[i]=arg+':ro'
        if arg==str(c.APP)+':/app:ro':args[i]=str(r/'app')+':/app:ro'
    args[-1:-1]=['--bind',str(r/'app/third_party/liveact')+':/opt/liveact:ro','--bind',PAGE+'/tools/pytest:/cpu-pytest:ro','--bind',PAGE+'/tools/pytest_asyncio:/cpu-asyncio:ro']
    assert '--nv' not in args and sum(a.endswith(':/app:ro') for a in args)==1
    testargs=['-q','-p','no:cacheprovider','--override-ini','addopts=']
    if role=='engine':testargs+=['-p','pytest_asyncio.plugin','-o','asyncio_default_fixture_loop_scope=function','-k','not test_network_topology_files_agree and not test_compose_matches_gpu2_serving_flags and not test_runtime_info_and_samples_require_auth']
    testargs+=paths
    code="import sys;sys.path[:0]=['/cpu-pytest','/cpu-asyncio','/app','/app/engine/tests','/opt/liveact',"+repr(R3+'/payload')+"];import torch;assert not torch.cuda.is_initialized();"
    if role=='engine':code+='import engine.app;'
    else:code+='import liveact_experiments.web_api,liveact_experiments.playback_rewind,liveact_experiments.step0_stream;'
    code+='import pytest;result=pytest.main('+repr(testargs)+");assert not torch.cuda.is_initialized();print('COMPOSED_CPU_CUDA_UNINITIALIZED');raise SystemExit(result)"
    command=args+[str(c.OLD/'conda'/role/'bin/python'),'-I','-B','-c',code]
    p=subprocess.Popen(command,env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timed_out=False
    try:out,err=p.communicate(timeout=540)
    except subprocess.TimeoutExpired:
        timed_out=True;os.killpg(p.pid,signal.SIGTERM)
        try:out,err=p.communicate(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=10)
    (state/'stdout.raw').write_bytes(out);(state/'stderr.raw').write_bytes(err)
    remaining=ctrl.group_members({p.pid});assert not remaining
    record=dict(role=role,exit=p.returncode,timed_out=timed_out,remaining_owned=remaining,command=command,stdout=out.decode(errors='replace'),stderr=err.decode(errors='replace'),epoch=time.time())
    (state/'receipt.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
result=dict(passed=all(x['exit']==0 and not x['timed_out'] for x in records),compiled_python_modules=compiled,records=records,CUDA_initialized=False,models_loaded=False,source_files=len(EXPECTED),excluded_gateway_tests={'test_network_topology_files_agree':'Private GPU2 files outside this archive; no GPU2 mutation','test_compose_matches_gpu2_serving_flags':'Private GPU2 deployment outside this scope','test_runtime_info_and_samples_require_auth':'Historical16Hindi sample WAV files absent from Git snapshot; earlier raw failure retained, not claimed passed'},epoch=time.time())
(base/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
'''
    compile(program,'remote-program.py','exec')
    (d/'remote-program.py').write_bytes(program.encode())
    (d/'intent.json').write_bytes((json.dumps(dict(source_manifest_sha256=sha((F/'source-composition.json').read_bytes()),runtime_features_sha256=sha((F/'runtime-features.json').read_bytes()),CPU_only=True,epoch=time.time()),indent=2)+'\n').encode())
    spec=importlib.util.spec_from_file_location('cpu_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    run=subprocess.run([*m.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=1180)
    (d/'ssh.stdout.raw').write_bytes(run.stdout);(d/'ssh.stderr.raw').write_bytes(run.stderr)
    assert run.returncode==0,run.stderr.decode(errors='replace')[-2000:]
    result=json.loads(run.stdout)
    for row in result['records']:
        (d/(row['role']+'.stdout.raw')).write_bytes(row['stdout'].encode());(d/(row['role']+'.stderr.raw')).write_bytes(row['stderr'].encode())
    (d/'receipt.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(dict(passed=result['passed'],compiled=result['compiled_python_modules'],records=[{k:v for k,v in r.items() if k in ('role','exit','timed_out','remaining_owned')} for r in result['records']])))
    raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__':main()
