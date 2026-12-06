"""New full composition: exact current app, strict three-device identity, unchanged parameters."""
import csv,hashlib,importlib.util,io,json,os,re,signal,socket,subprocess,time
from pathlib import Path
import reference_contract as c
S=c.ROOT;OLD=c.OLD;APP=c.APP;OPS=S/'payload';ARM='full'
R=Path('/data/user/ckwong627/workdir/fyp-dh-engine-live041-fp8-20261026-r1')
s=importlib.util.spec_from_file_location('shared_readonly',OLD/'ops-r7/runtime_controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
import network_ports as net
PORTS={'engine':18580,'liveact':18510,'llm':18501,'voxcpm-tts':18505,'voxcpm-omni':18506,'turn':18578}
RELAY_MIN,RELAY_MAX=30210,30229
UUID=re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):c.save(p,d)
def source_check():return c.sources(S)['payload_sha256']

def base_command(role,job,env,gpu=True):
    from tts_link import toolkit_bind
    import slurm_access
    state=S/'state'/job/ARM
    binds=[f'{S}:{S}',f'{S}/payload:{S}/payload:ro',f'{S}/inputs:{S}/inputs:ro',
        f'{R}:{R}:ro',f'{OLD}:{OLD}:ro',f'{APP}:/app:ro',f'{OLD}/models:/data/models:ro',
        f'{b.OLD_MODELS}:{b.OLD_MODELS}:ro',f'{state}/model-cache:/data/models/.cache',
        f'{state}/cache:/cache',f'{state}/voice-cache:/cache/chatterbox-voices',
        f'{state}/runtime-cache:/runtime-cache',f'{state}:/state',
        f'{state}/avatar_settings.json:/app/avatar_settings.json',f'{state}/uploads:/app/uploads',
        f'{OLD}/runtime/engine-alias:/opt/engine:ro',f'{APP}/third_party/liveact:/opt/liveact:ro',
        '/data/apps/cuda/12.8:/usr/local/cuda:ro','/data/apps/cuda/13.0:/usr/local/cuda-13.0:ro']
    if role in ('liveact','voxcpm-omni'):
        import compile_cache
        binds.extend(compile_cache.binds(state,role))
    binds.extend(toolkit_bind(role,S))
    for rel in ('uploads','hls_output','generated_videos'):
        binds.append(f'{state}/worker-{rel}:/opt/liveact/{rel}')
    cmd=[b.APPT,'exec','--cleanenv','--home',str(state/'home')+':/home/ckwong627','--pwd','/app']
    if gpu:cmd+=['--nv']
    for bind in binds:cmd+=['--bind',bind]
    host={k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))}
    for k,v in env.items():host['APPTAINERENV_'+k]=str(v)
    host['APPTAINER_CACHEDIR']=str(state/'cache/apptainer')
    return slurm_access.augment(cmd+[b.SIF],host,S) if env.get('DH_SCHEDULER_ACCESS')=='1' else (cmd+[b.SIF],host)
def init_state(state):
 assert state.resolve().parent.parent==S/'state' and state.name==ARM and not state.is_symlink();state.mkdir()
 for name in ['uploads','worker-uploads','worker-hls_output','worker-generated_videos','runs','gallery','home','cache','model-cache','runtime-cache','voice-cache','assets','public-images','public-voices']:(state/name).mkdir()
 # All containers share /cache. Prepare the nested bind target before launching
 # any of them, so Apptainer mount setup cannot race to create it.
 (state/'cache/chatterbox-voices').mkdir()
 import compile_cache
 compile_cache.prepare(state)
 m=b.bootstrap_check();boot=OLD/'runtime-bootstrap-r7';dest=state/'runs/_avatars/cache'/m['avatar_id'];dest.mkdir(parents=True)
 for row in m['cache_files']:
  src=boot/'avatars'/m['avatar_id']/row['name'];assert sha(src)==row['sha256'];(dest/row['name']).write_bytes(src.read_bytes())
 (state/'avatar_settings.json').write_bytes((boot/'avatar_settings.json').read_bytes())
def identity(job,state,owned_task):
 original=os.environ['CUDA_VISIBLE_DEVICES'];ids=original.split(',');assert len(ids)==3 and len(set(ids))==3 and all(x.isdecimal() or UUID.fullmatch(x) for x in ids)
 probe_number=0
 def probe(mask,n):
  nonlocal probe_number
  probe_number+=1;name='gpu-identity-'+str(probe_number)
  cmd,env=base_command('engine',job,{'CUDA_VISIBLE_DEVICES':mask,'DH_EXPECTED_DEVICE_COUNT':str(n),'PYTHONDONTWRITEBYTECODE':'1'})
  owned_task(name,cmd+[str(OLD/'conda/engine/bin/python'),'-I','-B',str(OPS/'cuda_probe.py')],env,45,separate_stderr=True)
  return json.loads((state.parent/(name+'.log')).read_bytes())
 devices=probe(original,3);assert len(devices)==3 and len({d['uuid'] for d in devices})==3
 import gpu_admission
 gpu_admission.record_devices(state,devices)
 rows=[]
 for d in devices:
  assert UUID.fullmatch(d['uuid']) and d['compute_capability']==[9,0] and re.search(r'\bH100\b',d['name']) and 75*1024**3<=d['total_bytes']<=82*1024**3
  raw=subprocess.check_output(['nvidia-smi','--id='+d['uuid'],'--query-gpu=uuid,name,memory.used,memory.total,mig.mode.current,pci.bus_id,driver_version,index','--format=csv,noheader,nounits'],text=True,timeout=15)
  v=list(csv.reader(io.StringIO(raw)));assert len(v)==1 and len(v[0])==8
  uid,name,used,total,mig,pci,driver,index=[x.strip() for x in v[0]]
  assert uid.lower()==d['uuid'].lower() and 'H100' in name and '80GB' in name and float(used)<=2000 and 75*1024<=float(total)<=82*1024 and mig=='Disabled'
  assert pci.lower().lstrip('0')==d['pci'].lower().lstrip('0') and int(driver.split('.')[0])>=610 and index.isdecimal()
  gpu_admission.require_idle(uid,state,"bootstrap")
  rows.append(dict(d,nvml={'index':index,'driver':driver,'mig':mig,'used_mib':used}))
 indices=[d['nvml']['index'] for d in rows];assert len(set(indices))==3 and os.environ['CUDA_VISIBLE_DEVICES']==original
 assert probe(','.join(indices),3)==devices
 assert probe(','.join(indices[:2]),2)==devices[:2]
 assert probe(indices[2],1)==[dict(devices[2],ordinal=0)]
 proof={'passed':True,'job_id':job,'original_mask':original,'devices':rows,'ordered_indices':indices,'renderer_mask_verified':True,'backend_mask_verified':True};save(state/'gpu-identity.json',proof);return indices
def env_for(role,ordered,private,user,credential):
 e=b.default_env('engine' if role=='turn' else role)
 e.update(CUDA_VISIBLE_DEVICES=','.join(ordered[:2]) if role=='liveact' else ordered[2],PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONPATH='/app',PATH=b.runtime_path('engine' if role=='turn' else role),LD_LIBRARY_PATH=str(OLD/'multimedia/root/usr/lib/x86_64-linux-gnu')+':/usr/local/cuda/lib64:/.singularity.d/libs')
 e.update(DH_LLM_PYTHON=str(OLD/'conda/llm/bin/python'),DH_ENGINE_PYTHON=str(OLD/'conda/engine/bin/python'),VOXCPM_OMNI_VENV=str(OLD/'conda/voxcpm-omni'),LLM_PORT=str(PORTS['llm']),DH_ENGINE_PORT=str(PORTS['engine']),VOXCPM_PORT=str(PORTS['voxcpm-tts']),VOXCPM_OMNI_PORT=str(PORTS['voxcpm-omni']),VOXCPM_OMNI_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-omni']),LLM_BASE_URL='http://127.0.0.1:'+str(PORTS['llm'])+'/v1',TTS_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-tts']),HI_TTS_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-tts']),LIVEACT_BASE_URL='http://127.0.0.1:'+str(PORTS['liveact']),DH_WARMUP_URL='http://127.0.0.1:'+str(PORTS['llm'])+'/v1/chat/completions',DH_INTERNAL_IP=private,DH_PUBLIC_IP='',DH_STUN_URL='',DH_TURN_URL=f"turn:{private}:{PORTS['turn']}?transport=tcp",DH_TURN_USERNAME=user,DH_TURN_CREDENTIAL=credential,DH_TURN_LISTEN_PORT=str(PORTS['turn']),DH_TURN_RELAY_MIN_PORT=str(RELAY_MIN),DH_TURN_RELAY_MAX_PORT=str(RELAY_MAX),DH_ICE_TRANSPORT_POLICY='relay',DH_PLATFORM_BASE_URL='',DH_PLATFORM_API_KEY='',DH_INTERNAL_API_KEY='',DH_AGENT_API_KEY='')
 cfg=json.loads((S/'runtime-features.json').read_text());e.update(cfg['worker' if role=='liveact' else 'gateway'] if role in ['liveact','engine'] else {})
 if role=='liveact':e['LIVEACT_VAE_STARTUP_TIMEOUT_SEC']='1800'
 from tts_link import configure
 e.update(VOXCPM_VOICES_DIR='/state/voice-cache',DH_PLATFORM_ASSETS='/state/assets',
        DH_PUBLIC_IMAGES_DIR='/state/public-images',DH_PUBLIC_VOICES_DIR='/state/public-voices',
        VOXCPM_OMNI_CACHE='/runtime-cache/voxcpm-omni',VOXCPM_OMNI_SPEAKER_DIR='/runtime-cache/voxcpm-omni/speakers',
        DH_TTS_EMOTION_EMPTY_RETRIES='0',DH_TTS_GUARD='1',DH_TTS_TRIM_LEADING_MS='0')
 e.update(TTS_SPK_ID='spk_bcec238c7c9543fe',VOXCPM_SPEAKER_ID='spk_bcec238c7c9543fe',
     TTS_SAMPLE_RATE='24000',VOXCPM_BACKEND='omni',VOXCPM_OMNI_HOST='127.0.0.1',
     DH_AVATAR_READY_TIMEOUT_SECONDS='900')
 return configure(role,e,S)

_last_memory_sample=0.
def record_memory(state):
 global _last_memory_sample
 if time.monotonic()-_last_memory_sample<5:return
 _last_memory_sample=time.monotonic()
 rows=[]
 for line in Path('/proc/self/cgroup').read_text().splitlines():
  _,controllers,path=line.split(':',2)
  if ('job_'+os.environ['SLURM_JOB_ID']) not in path:continue
  candidates=[]
  if not controllers:candidates=[Path('/sys/fs/cgroup')/path.lstrip('/')/'memory.current']
  elif 'memory' in controllers.split(','):candidates=[Path('/sys/fs/cgroup/memory')/path.lstrip('/')/'memory.usage_in_bytes']
  for candidate in candidates:
   if candidate.is_file():rows.append(dict(path=str(candidate),bytes=int(candidate.read_text())))
 with (state/'memory-samples.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=time.time(),cgroups=rows))+'\n')
 if rows:assert max(r['bytes'] for r in rows)<224*1024**3,'job memory reached 224GiB guard within 256GiB allocation'
