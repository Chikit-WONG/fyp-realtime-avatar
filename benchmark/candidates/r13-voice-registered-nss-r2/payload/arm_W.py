"""Independent complete HPC3 candidate. No writes to prior deployments.

Three H100s: main DiT; FP8 step0+VAE; ASR/LLM/TTS. Defaults remain
the captured live0.41 application, with explicit Hopper and connectivity config.
"""
import argparse,csv,hashlib,importlib.util,io,ipaddress,json,os,re,secrets,signal,socket,subprocess,time
from datetime import datetime
from pathlib import Path
R=Path('/data/user/ckwong627/workdir/fyp-dh-engine-live041-fp8-20261026-r1');OLD=Path('/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1');S=Path('/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2');ARM='W';OPS=S/'payload';APP=R/'full-runtime/app'
s=importlib.util.spec_from_file_location('shared_readonly',OLD/'ops-r7/runtime_controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
PORTS={'engine':18580,'liveact':18510,'llm':18501,'voxcpm-tts':18505,'voxcpm-omni':18506,'turn':18578}
RELAY_MIN,RELAY_MAX=30210,30229
sp=importlib.util.spec_from_file_location('network_ports',OPS/'network_ports.py');net=importlib.util.module_from_spec(sp);sp.loader.exec_module(net)
class StageFinished(Exception):pass
UUID=re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def source_check():
 assert R.resolve()==R and not R.is_symlink()
 layout=json.loads((R/'full-runtime/layout-receipt.json').read_text())
 for row in layout['files']:
  p=APP/row['path'];assert p.resolve().is_relative_to(APP) and sha(p)==row['sha256'],row['path']
 assert sha(APP/'engine/listen_style.py')=='a1363abccdf8badfd0fd32cc49ff44997d3bd1edbd620742f301f249a9b4fdea'
 assert sha(APP/'engine/avatar_actions.py')=='1f0580a6d07e02112f4bac3a50899980237fa4e501cf5bf5c5459fc4193d2cfd'
 cpu=json.loads((R/'full-runtime/cpu-review/receipt-verified.json').read_text());assert cpu['gateway_source_provenance_verified'] and cpu['gateway_regression_exit']==0 and cpu['all_model_files_gate_exit']==0
 tiny=json.loads((OPS/'tiny-check-764448.json').read_text());assert tiny['upstream_rewind_test_exit']==0 and tiny['packed_buffers_identical_on_two_real_h100']==4 and tiny['maximum_cross_device_output_difference']==0
 rows=json.loads((OPS/'payload-manifest.json').read_text())
 for row in rows:assert sha(R/row['path'])==row['sha256'],row['path']
 return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def base_command(role,job,env,gpu=True):
 state=S/'state'/job/ARM
 binds=[f'{S}:{S}',f'{R}:{R}:ro',f'{OLD}:{OLD}:ro',f'{APP}:/app:ro',f'{OLD}/models:/data/models:ro',f'{b.OLD_MODELS}:{b.OLD_MODELS}:ro',f'{S}/private-model-cache:/data/models/.cache',f'{S}/private-cache:/cache',f'{S}/private-voice-cache:/cache/chatterbox-voices',f'{S}/private-runtime-cache:/runtime-cache',f'{state}:/state',f'{state}/avatar_settings.json:/app/avatar_settings.json',f'{state}/uploads:/app/uploads',f'{OLD}/runtime/engine-alias:/opt/engine:ro',f'{APP}/third_party/liveact:/opt/liveact:ro','/data/apps/cuda/12.8:/usr/local/cuda:ro','/data/apps/cuda/13.0:/usr/local/cuda-13.0:ro']
 if role=='engine':binds.append(f'{OPS}/listen_style.py:/app/engine/listen_style.py:ro')
 if role=='engine':binds.append(f'{OPS}/media-T.py:/app/engine/media.py:ro')
 if role=='liveact':binds.append(f'{OPS}/model_memory.py:/opt/liveact/model_liveact/model_memory.py:ro')
 if role=='engine':binds.append(f'{OPS}/gateway-rewind-V.py:/app/engine/playback_rewind.py:ro')
 if role in ('engine','liveact'):
  for src,dest in [('worker-rewind-V.py','liveact_experiments/playback_rewind.py'),('worker-api-V.py','liveact_experiments/web_api.py'),('worker-demo-V.py','demo.py')]:
   binds.append(f'{OPS}/{src}:/opt/liveact/{dest}:ro')
 for rel in ['uploads','hls_output','generated_videos']:binds.append(f'{state}/worker-{rel}:/opt/liveact/{rel}')
 if role=='engine':
  for f in (OPS/'voice-candidate/app').rglob('*'):
   if f.is_file():binds.append(str(f)+':/app/'+f.relative_to(OPS/'voice-candidate/app').as_posix()+':ro')
 if role=='liveact':binds.append(str(OPS/'fast_sr.py')+':/opt/liveact/fast_sr.py:ro')
 cmd=[b.APPT,'exec','--cleanenv','--home',str(S/'private-home')+':/home/ckwong627','--pwd','/app']
 if gpu:cmd+=['--nv']
 for bind in binds:cmd+=['--bind',bind]
 host={k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))}
 for k,v in env.items():host['APPTAINERENV_'+k]=str(v)
 host['APPTAINER_CACHEDIR']=str(S/'private-cache/apptainer');return cmd+[b.SIF],host
def init_state(state):
 assert state.resolve().parent.parent==S/'state' and state.name==ARM and not state.is_symlink();state.mkdir()
 for name in ['uploads','worker-uploads','worker-hls_output','worker-generated_videos','runs','gallery']:(state/name).mkdir()
 m=b.bootstrap_check();boot=OLD/'runtime-bootstrap-r7';dest=state/'runs/_avatars/cache'/m['avatar_id'];dest.mkdir(parents=True)
 for row in m['cache_files']:
  src=boot/'avatars'/m['avatar_id']/row['name'];assert sha(src)==row['sha256'];(dest/row['name']).write_bytes(src.read_bytes())
 (state/'avatar_settings.json').write_bytes((boot/'avatar_settings.json').read_bytes())
def identity(job,state):
 original=os.environ['CUDA_VISIBLE_DEVICES'];ids=original.split(',');assert len(ids)==3 and len(set(ids))==3 and all(x.isdecimal() or UUID.fullmatch(x) for x in ids)
 def probe(mask,n):
  cmd,env=base_command('engine',job,{'CUDA_VISIBLE_DEVICES':mask,'DH_EXPECTED_DEVICE_COUNT':str(n),'PYTHONDONTWRITEBYTECODE':'1'})
  p=subprocess.run(cmd+[str(OLD/'conda/engine/bin/python'),'-I','-B',str(OPS/'cuda_probe.py')],env=env,capture_output=True,text=True,timeout=45)
  assert p.returncode==0,(p.returncode,p.stdout[-1500:],p.stderr[-1500:]);return json.loads(p.stdout)
 devices=probe(original,3);assert len(devices)==3 and len({d['uuid'] for d in devices})==3
 rows=[]
 for d in devices:
  assert UUID.fullmatch(d['uuid']) and d['compute_capability']==[9,0] and re.search(r'\bH100\b',d['name']) and 75*1024**3<=d['total_bytes']<=82*1024**3
  raw=subprocess.check_output(['nvidia-smi','--id='+d['uuid'],'--query-gpu=uuid,name,memory.used,memory.total,mig.mode.current,pci.bus_id,driver_version,index','--format=csv,noheader,nounits'],text=True,timeout=15)
  v=list(csv.reader(io.StringIO(raw)));assert len(v)==1 and len(v[0])==8
  uid,name,used,total,mig,pci,driver,index=[x.strip() for x in v[0]]
  assert uid.lower()==d['uuid'].lower() and 'H100' in name and '80GB' in name and float(used)<=2000 and 75*1024<=float(total)<=82*1024 and mig=='Disabled'
  assert pci.lower().lstrip('0')==d['pci'].lower().lstrip('0') and int(driver.split('.')[0])>=610 and index.isdecimal()
  assert not subprocess.check_output(['nvidia-smi','--id='+uid,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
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
 cfg=json.loads((OPS/'feature-W.json').read_text());e.update(cfg['worker' if role=='liveact' else 'gateway'] if role in ['liveact','engine'] else {})
 if role=='liveact':e['LIVEACT_VAE_STARTUP_TIMEOUT_SEC']='1800'
 return e
def gpu_preflight(job,state,ordered):
 e=env_for('liveact',ordered,'127.0.0.1','unused','unused');e['PYTHONPATH']='/opt/liveact'
 cmd,host=base_command('liveact',job,e)
 log=(state/'host-history-gpu-preflight.log').open('xb')
 proc=subprocess.Popen(cmd+[str(OLD/'conda/liveact/bin/python'),'-B',str(OPS/'host_history_gpu_preflight.py')],env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  proc.wait(timeout=180)
  assert proc.returncode==0,'bounded host history GPU preflight failed'
 finally:
  if proc.poll() is None:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=8)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5)
  log.close()
  save(state/'host-history-preflight-reaped.json',dict(pid=proc.pid,exit=proc.returncode,reaped=proc.poll() is not None))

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

def main():
 global RELAY_MIN,RELAY_MAX
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args();digest=source_check();count=b.model_check()
 if a.check_only:
  network_check=net.selfcheck();assert network_check['passed']
  lease=net.PortLease();PORTS.update(lease.ports);RELAY_MIN,RELAY_MAX=lease.relay_min,lease.relay_max
  cpu_network=lease.public();lease.close()
  state=S/'state/cpu-check'/ARM;state.parent.mkdir(parents=True,exist_ok=True)
  if not state.exists():init_state(state)
  env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONPATH':'/app','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','LD_LIBRARY_PATH':str(OLD/'multimedia/root/usr/lib/x86_64-linux-gnu')}
  env.update(env_for('engine',['0','1','2'],'127.0.0.1','cpu-unused','cpu-unused'));env['CUDA_VISIBLE_DEVICES']='';assert env['DH_TURN_URL']==f"turn:127.0.0.1:{PORTS['turn']}?transport=tcp" and env['DH_ENGINE_PORT']==str(PORTS['engine']) and env['VOXCPM_PORT']==str(PORTS['voxcpm-tts']);env['DH_CPU_WORKER_ENV_JSON']=json.dumps(env_for('liveact',['0','1','2'],'127.0.0.1','cpu-unused','cpu-unused'))
  cmd,host=base_command('engine','cpu-check',env,gpu=False)
  code='from pathlib import Path;import engine.app;assert Path(engine.app.__file__).resolve()==Path("/app/engine/app.py");print("FULL_GATEWAY_CPU_IMPORT_OK");exec(compile(Path("/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2/payload/gateway_worker_contract.py").read_text(),"gateway_worker_contract.py","exec"))'
  check_key="DH_LISTEN_HOST_ACTIONS"
  assert env[check_key]=="1" and env["FYP_R13_ARM"]==ARM and env["DH_LIVEACT_PLAYBACK_PACING"]=="1"
  code+=";exec(compile(Path("+repr(str(OPS/'transition-contract.py'))+").read_text(),'transition-contract.py','exec'))"
  check=subprocess.run(cmd+[str(OLD/'conda/engine/bin/python'),'-B','-c',code],env=host,capture_output=True,text=True,timeout=360)
  (OPS/'cpu-import.log').write_text(check.stdout+'\n'+check.stderr);assert check.returncode==0 and 'FULL_GATEWAY_CPU_IMPORT_OK' in check.stdout and 'FYP_TRANSITION_CONTRACT_OK' in check.stdout,check.stdout[-800:]+check.stderr[-2000:]
  from types import SimpleNamespace
  policy_path=APP/'third_party/liveact/liveact_experiments/optimization_policy.py'
  spec=importlib.util.spec_from_file_location('actual_worker_policy',policy_path);policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
  actual_env=env_for('liveact',['0','1','2'],'127.0.0.1','cpu-unused','cpu-unused')
  args=SimpleNamespace(optimization_profile='manual',stream_step0_device='cuda:1',chunk_schedule=(1,2,4),no_compile=False,gemm_precision='fp8',fp8_kv_cache=True,block_offload=False,pipeline_step0_device='',pipeline_vae_device='cuda:1',cuda_graph_dit=False,dit_warm_all_phases=None,extra_reference_latents=None)
  policy.configure(args,actual_env);policy.validate_worker(args,actual_env,1,0,{0:(9,0),1:(9,0)})
  assert all(actual_env[key]=='backend:native' for key in ['PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'])
  assert actual_env['LIVEACT_SR_SCALE']=='1'
  assert actual_env['LIVEACT_ATTENTION_BACKEND']=='sdpa'
  probe_env=dict(actual_env,CUDA_VISIBLE_DEVICES='')
  probe_cmd,probe_host=base_command('liveact','cpu-check',probe_env,gpu=False)
  probe_code='import sys,hashlib;sys.path.insert(0,"/opt/liveact");import torch;import model_liveact.model_memory as m;assert m._ATTENTION_BACKEND=="sdpa" and not m.USE_SAGEATTN;assert not torch.cuda.is_initialized();print("SDPA_WORKER_IMPORT_OK");print(hashlib.sha256(open(m.__file__,"rb").read()).hexdigest())'
  probe=subprocess.run(probe_cmd+[str(OLD/'conda/liveact/bin/python'),'-I','-B','-c',probe_code],env=probe_host,capture_output=True,text=True,timeout=360)
  (OPS/'cpu-worker-overlay.log').write_text(probe.stdout+'\n'+probe.stderr)
  assert probe.returncode==0 and 'SDPA_WORKER_IMPORT_OK' in probe.stdout and sha(OPS/'model_memory.py') in probe.stdout,probe.stderr[-2000:]
  history_cmd,history_host=base_command('liveact','cpu-check',dict(probe_env,PYTHONPATH='/opt/liveact'),gpu=False)
  history_tests=[str(OPS/'test_gesture_history.py'),'/opt/liveact/tests/test_chunk_schedule_api.py','/opt/liveact/tests/test_playback_rewind.py','/opt/liveact/tests/test_rewind_audio_wait.py']
  history_check=subprocess.run(history_cmd+[str(OLD/'conda/liveact/bin/python'),'-B','-m','pytest','-q','-p','no:cacheprovider',*history_tests],env=history_host,capture_output=True,text=True,timeout=240)
  (OPS/'cpu-history-tests.log').write_text(history_check.stdout+'\n'+history_check.stderr)
  assert history_check.returncode==0,history_check.stdout[-4000:]+history_check.stderr[-2000:]
  print(json.dumps({'passed':True,'payload_sha256':digest,'required_model_files':count,'gpu_used':False,'full_gateway_cpu_import':True,'composed_worker_environment_policy_validated':True,'gateway_worker_contract':True,'authorized_voice_refs_verified':True,'sdpa_worker_overlay_import_verified':True,'isolated_ports_cpu_verified':True,'cpu_network':cpu_network}));return
 job=os.environ['SLURM_JOB_ID'];reservation=os.environ['DH_RESERVATION'];assert re.fullmatch(r'[1-9][0-9]*',job) and re.fullmatch(r'r-[0-9a-f]{32}',reservation)
 assert os.environ['DH_PAYLOAD_SHA256']==digest and json.loads((OPS/'job-binding.json').read_text())=={'job':job,'reservation':reservation,'payload_sha256':digest}
 raw=subprocess.check_output(['scontrol','show','job',job,'--oneliner'],text=True,timeout=15);f=dict(re.findall(r'(\w+)=([^ ]+)',raw))
 expected={'JobId':job,'JobState':'RUNNING','JobName':'fyp-r13-restart-latency','Account':'ckwong627','Partition':'acd_u','NumCPUs':'24','NumNodes':'1','MinMemoryNode':'256G','Requeue':'0','Restarts':'0','WorkDir':str(S),'Command':str(OPS/'interactive.sbatch'),'Comment':reservation+':'+digest,'TimeLimit':'04:00:00'}
 assert all(f.get(k)==v for k,v in expected.items()),f
 assert f['UserId'].split('(')[0]=='ckwong627' and 'gres/gpu=3' in f['AllocTRES'].split(',') and f['NodeList'].lower()==socket.gethostname().split('.')[0].lower()
 start=datetime.fromisoformat(f['StartTime']).timestamp();deadline=start+14340;assert 0<=time.time()-start<14340
 state=S/'state'/job/ARM;init_state(state);children=[];logs=[];shutting=False;network=None
 def stop_handler(sig,frame):
  nonlocal shutting
  shutting=True
 signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
 def alive(exempt=()):
  record_memory(state)
  if (state/'finish.json').exists():
   done=json.loads((state/'finish.json').read_text());assert done['job']==job and done['arm']==ARM and done['acceptance_evidence_sha256'];raise StageFinished('Verified browser evidence saved; arm finished')
  assert not shutting and time.time()<deadline and not (state/'stop').exists(),'Deadline or operator stop'
  for n,c in children:
   if n not in exempt:assert c.poll() is None,(n,'exited',c.returncode)
  gateway_log=state/'engine.log'
  if gateway_log.exists():
   with gateway_log.open('rb') as stream:
    stream.seek(max(0,gateway_log.stat().st_size-32000));tail=stream.read().decode(errors='replace')
   for fatal in ['LiveAct avatar preparation failed','LiveAct parked run failed to start','no reference at /cache/chatterbox-voices/','FireRed text EOT unavailable']:
    assert fatal not in tail,'Gateway startup dependency failed: '+fatal
 def launch(name,body=None,gpu=True,extra=None):
  role='engine' if name=='turn' else name;e=env_for(role,ordered,private,user,credential);e.update(extra or {})
  if name=='turn':e['LD_LIBRARY_PATH']=str(OLD/'turn/root/usr/lib/x86_64-linux-gnu')
  cmd,host=base_command(role,job,e,gpu=gpu)
  if body is None:body=json.loads((OLD/'upstream-default-services.json').read_text())[role]['entrypoint']
  log=(state/(name+'.log')).open('xb');logs.append(log);network.release(name);child=subprocess.Popen(cmd+body,env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children.append((name,child));return child
 def wait_http(port,path,seconds,predicate=lambda x:True):
  import urllib.request
  until=min(deadline,time.time()+seconds)
  while time.time()<until:
   alive()
   try:
    with urllib.request.urlopen('http://127.0.0.1:'+str(port)+path,timeout=3) as f2:data=json.load(f2)
    if predicate(data):return data
   except (OSError,ValueError):pass
   time.sleep(1)
  raise TimeoutError((port,path,'readiness deadline'))
 try:
  ordered=identity(job,state)
  gpu_preflight(job,state,ordered)
  network=net.PortLease();PORTS.update(network.ports);RELAY_MIN,RELAY_MAX=network.relay_min,network.relay_max
  save(state/'network-plan.json',dict(network.public(),job=job))
  private=socket.gethostbyname(socket.gethostname());assert ipaddress.ip_address(private).is_private and not ipaddress.ip_address(private).is_loopback
  user='dh-'+secrets.token_hex(8);credential=secrets.token_urlsafe(24);turn=state/'turn.conf'
  turn.write_text('\n'.join(['listening-ip='+private,'relay-ip='+private,'listening-port='+str(PORTS['turn']),'relay-threads=1','min-port='+str(RELAY_MIN),'max-port='+str(RELAY_MAX),'realm=dh041-hpc3','lt-cred-mech','user='+user+':'+credential,'no-cli','no-tls','no-dtls','no-tcp-relay','allowed-peer-ip='+private,'denied-peer-ip=0.0.0.0-255.255.255.255','no-multicast-peers','no-software-attribute','log-file='+str(state/'turn-server.log'),'pidfile='+str(state/'turn-server.pid')])+'\n');turn.chmod(0o600)
  launch('turn',[str(OLD/'turn/root/usr/bin/turnserver'),'-c',str(turn)],False)
  worker=[str(OLD/'conda/liveact/bin/python'),'-u','demo.py','--ckpt_dir','/data/models/liveact/LiveAct','--wav2vec_dir','/data/models/liveact/chinese-wav2vec2-base','--mask_model_dir','/data/models/liveact/BiRefNet_lite-matting','--size','352*608','--host','0.0.0.0','--port',str(PORTS['liveact']),'--seed','42','--fp8_kv_cache','--chunk-schedule','1,2,4','--mask_device','cuda:0','--vae_mode','flash_vae','--gemm_precision','fp8','--compile_mode','default','--artifact_root','/state/runs','--gallery_root','/state/gallery','--optimization-profile','manual','--stream-step0-device','cuda:1','--pipeline_vae_device','cuda:1']
  import shlex
  launch('liveact',['/bin/bash','-c','cd /opt/liveact && exec '+shlex.join(worker)])
  launch('llm');wait_http(PORTS['llm'],'/v1/models',1200,lambda x:any(d.get('id')=='gemma-4-26B-A4B-it' for d in x.get('data',[])))
  warm=launch('warmup',gpu=False);until=min(deadline,time.time()+650)
  while warm.poll() is None:alive(('warmup',));assert time.time()<until;time.sleep(.5)
  assert warm.returncode==0;children.remove(('warmup',warm))
  launch('voxcpm-omni');wait_http(PORTS['voxcpm-omni'],'/v1/models',900)
  launch('voxcpm-tts');wait_http(PORTS['voxcpm-tts'],'/info',180)
  wait_http(PORTS['liveact'],'/api/health',2400,lambda x:x.get('status')=='ok' and x.get('engine_resolution')==[352,608] and x.get('engine_world_size')==1)
  launch('engine');health=wait_http(PORTS['engine'],'/healthz',1200)
  text=(state/'engine.log').read_text(errors='replace')
  for problem in ['FireRed text EOT unavailable','built-in voice spk_bcec238c7c9543fe registration failed','parked LiveAct warmup timed out','startup avatar prepare failed']:assert problem not in text,problem
  save(state/'service-ready.json',{'job':job,'arm':ARM,'output_resolution':[352,608],'ports':PORTS,'private_ip':private,'ready_epoch':time.time(),'deadline_epoch':deadline,'health':health,'quality_and_voice_acceptance_pending':True,'is_gpu2_exact_fp4_reproduction':False})
  while True:alive();time.sleep(.5)
 except StageFinished as exc:
  save(state/'controller-end-reason.json',{'type':'StageFinished','message':str(exc),'epoch':time.time()})
 except BaseException as exc:
  save(state/'controller-end-reason.json',{'type':type(exc).__name__,'message':str(exc),'epoch':time.time()});raise
 finally:
  if network is not None:network.close()
  for _,child in children:
   if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
  for _,child in children:
   try:child.wait(timeout=8)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
  for log in logs:log.close()
  save(state/'processes-reaped.json',{'all_reaped':all(p.poll() is not None for _,p in children),'children':{n:{'pid':p.pid,'exit':p.returncode} for n,p in children},'epoch':time.time()})
if __name__=='__main__':main()
