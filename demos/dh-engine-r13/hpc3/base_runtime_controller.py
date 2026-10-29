"""HPC adapter for the pinned upstream complete stack; no model/session logic.

Runs original entrypoints and default model parameters in genuine Conda prefixes.
--check-only performs no GPU calls and starts no service.
"""
from __future__ import annotations
import argparse,csv,ctypes,hashlib,io,ipaddress,json,os,re,secrets,signal,socket,subprocess,time,uuid
from datetime import datetime
from pathlib import Path

ROOT=Path('/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1')
SIF='/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922/containers/python312-bookworm-dev.sif'
APPT='/data/apps/apptainer/1.4.5/bin/apptainer'
OLD_MODELS='/data/user/ckwong627/workdir/fyp-liveact-20260923/models'
PORTS={'engine':18580,'liveact':18510,'llm':18501,'voxcpm-tts':18505,'voxcpm-omni':18506,'turn':18578}
UUID=re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')

def bootstrap_check():
 a=json.loads((ROOT/'bootstrap-r7-cpu-acceptance.json').read_text())
 assert a['passed'] and a['eot_real_cpu_inference_passed'] and a['reference_voice_checks_passed']==2 and a['original_avatar_pixels_identical'] and not a['gpu_used']
 assert not a['source_or_model_parameters_modified'] and not a['old_demos_changed']
 assert a['native_tools_prefix']==str(ROOT/'conda/media-tools-v2')
 for row in a['native_tools_files']:
  p=Path(row['path']);assert p.is_relative_to(ROOT/'conda/media-tools-v2') and p.stat().st_size==row['size'] and sha(p)==row['sha256']
 boot=ROOT/'runtime-bootstrap-r7';m=json.loads((boot/'manifest.json').read_text());assert m['avatar_id']==a['avatar_id'] and m['source_unchanged'] and m['pixel_identity_proof']['original_reference_pixels_identical']
 assert len(m['cache_files'])==5 and {x['name'] for x in m['cache_files']}=={'original.png','auto.png','edited.png','overlay.jpg','metadata.json'}
 for row in m['cache_files']:
  p=boot/'avatars'/m['avatar_id']/row['name'];assert not p.is_symlink() and p.stat().st_size==row['size'] and sha(p)==row['sha256']
 template=boot/'avatar_settings.json';assert sha(template)==m['avatar_settings_sha256']
 assert json.loads(template.read_text())=={'avatar_id':m['avatar_id'],'mask_revision':0}
 assert sha(ROOT/'runtime/app/engine/assets/avatar.jpeg')==m['pixel_identity_proof']['reference_file_sha256']
 return m

def initialize_avatar_state(state):
 assert state.resolve().parent==(ROOT/'state').resolve() and re.fullmatch('[1-9][0-9]*',state.name) and not state.is_symlink()
 m=bootstrap_check();boot=ROOT/'runtime-bootstrap-r7';dest=state/'runs/_avatars/cache'/m['avatar_id'];assert not dest.exists();dest.mkdir(parents=True)
 for row in m['cache_files']:
  p=dest/row['name'];p.write_bytes((boot/'avatars'/m['avatar_id']/row['name']).read_bytes());assert sha(p)==row['sha256']
 target=state/'avatar_settings.json';assert not target.exists();target.write_bytes((boot/'avatar_settings.json').read_bytes())

def source_check():
 assert ROOT.resolve()==ROOT and not ROOT.is_symlink()
 layout=json.loads((ROOT/'runtime-layout-receipt.json').read_text())
 assert layout['all_copied_source_bytes_verified']
 for row in layout['files']:
  p=ROOT/'runtime/app'/row['path']
  # The original tracked avatar settings are bound to a separate mutable state file.
  raw=p.readlink().as_posix().encode() if p.is_symlink() else p.read_bytes()
  assert hashlib.sha256(raw).hexdigest()==row['sha256'],row['path']
 for name in ['llm','engine','voxcpm','liveact']:
  p=ROOT/('runtime-'+name+'-check.exit')
  if name=='engine':assert (ROOT/'runtime-engine-install.exit').read_text().strip()=='0'
  elif name=='llm':assert p.read_text().strip()=='0'
  elif name=='liveact':
   assert json.loads((ROOT/'runtime-environment-acceptance.json').read_text())['exit']==0
   accepted=json.loads((ROOT/'runtime-liveact-acceptance.json').read_text());assert accepted['dependency_check_exit']==0 and accepted['decoded_frames']>100
  else:assert p.read_text().strip()=='0',name
 assert json.loads((ROOT/'omni-import-confirmation.json').read_text())['exit']==0
 tools=json.loads((ROOT/'ninja-path-cpu-check.json').read_text());assert tools['exit']==0 and tools['sampling_shared_object_exists'] and not tools['gpu_used']
 for rel in ['llm','engine','voxcpm-omni','liveact']:
  assert (ROOT/'conda'/rel/'bin/python').is_file()
 browser=json.loads((ROOT/'browser-control-r2-gate.json').read_text());assert browser['passed'] and browser['extension_only'] and browser['recordings_saved_and_decoded']>=2 and browser['reconnection_verified'] and not browser['native_window_api_used'] and not browser['gpu_used']
 bootstrap_check()
 return {'source_files':len(layout['files']),'source_unchanged':True,'prior_demos_modified':False}

def model_check():
 ready=json.loads((ROOT/'model-readiness.json').read_text());assert ready['all_required_final_files_ready'] and not ready['missing']
 for row in ready['files']:
  p=ROOT/row['relative'];st=p.stat()
  assert str(p.resolve())==row['resolved'] and st.st_size==row['size'] and st.st_mtime_ns==row['mtime_ns'],row['relative']
 supplement=json.loads((ROOT/'model-code-supplement.json').read_text())
 assert supplement['revision']=='32279effe8c19989596f05d353d1447f51d9e915' and len(supplement['files'])==1
 for row in supplement['files']:
  p=Path(row['path']);assert p==ROOT/'models/VoxCPM2/tokenization_voxcpm2.py' and p.resolve()==p and not p.is_symlink()
  st=p.stat();assert st.st_size==row['size'] and st.st_mtime_ns==row['mtime_ns'] and sha(p)==row['sha256']
 accepted=json.loads((ROOT/'model-code-cpu-acceptance.json').read_text());assert accepted['all_passed'] and not accepted['gpu_used'] and not accepted['original_source_changed']
 eot=json.loads((ROOT/'eot-tokenizer-supplement.json').read_text());assert eot['revision']=='1a53b2145cdac39f247a8d55922630635aadfaef' and len(eot['files'])==5
 for row in eot['files']:
  p=ROOT/row['relative'];assert p.is_relative_to(ROOT/'models/FireRedChat-turn-detector/tokenizer') and p.resolve()==p and not p.is_symlink()
  st=p.stat();assert st.st_size==row['size'] and st.st_mtime_ns==row['mtime_ns'] and sha(p)==row['sha256']
 return len(ready['files'])+len(supplement['files'])+len(eot['files'])

def default_env(role):
 values=json.loads((ROOT/'upstream-default-services.json').read_text())[role].get('environment',{})
 def expand(value):
  s=str(value)
  for _ in range(8):
   new=re.sub(r'\$\{([A-Z0-9_]+)(?::-([^{}]*)|:\?([^{}]*))?\}',lambda m:m[2] if m[2] is not None else '',s)
   if new==s:break
   s=new
  assert '${' not in s,(role,s)
  return s
 return {k:expand(v) for k,v in values.items()}

def runtime_path(role):
 prefix={'engine':'engine','warmup':'engine','llm':'llm','liveact':'liveact','voxcpm-omni':'voxcpm-omni','voxcpm-tts':'voxcpm-omni'}[role]
 return str(ROOT/'conda'/prefix/'bin')+':'+str(ROOT/'conda/media-tools-v2/bin')+':/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin'

def base_command(role,job,env,gpu=True):
 state=ROOT/'state'/job;app=ROOT/'runtime/app'
 binds=[f'{ROOT}:{ROOT}',f'{app}:/app:ro',f'{ROOT}/models:/data/models:ro',f'{OLD_MODELS}:{OLD_MODELS}:ro',f'{ROOT}/models/.cache:/data/models/.cache',f'{ROOT}/cache:/cache',f'{ROOT}/runtime-cache:/runtime-cache',f'{state}:/state',f'{state}/avatar_settings.json:/app/avatar_settings.json',f'{state}/uploads:/app/uploads',f'{ROOT}/runtime/engine-alias:/opt/engine:ro',f'{app}/third_party/liveact:/opt/liveact:ro']
 for rel in ['uploads','hls_output','generated_videos']:binds.append(f'{state}/worker-{rel}:/opt/liveact/{rel}')
 for name in ['llm','engine','voxcpm-omni','liveact']:binds.append(f'{ROOT}/conda/{name}:{ROOT}/conda/{name}:ro')
 binds += ['/data/apps/cuda/12.8:/usr/local/cuda:ro','/data/apps/cuda/13.0:/usr/local/cuda-13.0:ro']
 cmd=[APPT,'exec','--cleanenv','--home',f'{ROOT}/home:/home/ckwong627','--pwd','/app']
 if gpu:cmd+=['--nv']
 for bind in binds:cmd+=['--bind',bind]
 host={k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))}
 for k,v in env.items():host['APPTAINERENV_'+k]=str(v)
 host.update(APPTAINER_CACHEDIR=str(ROOT/'cache/apptainer'),PYTHONDONTWRITEBYTECODE='1')
 return cmd+[SIF],host

def command_output(args,timeout=15):
 p=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
 assert p.returncode==0,p.stderr[-1000:]
 return p.stdout

def job_binding(job,reservation,payload):
 text=command_output(['scontrol','show','job',job,'--oneliner'])
 fields=dict(re.findall(r'(\w+)=([^ ]+)',text))
 expected={'JobId':job,'JobState':'RUNNING','JobName':'fyp-dh-upstream-r7','Account':'ckwong627','Partition':'acd_u','NumCPUs':'24','Requeue':'0','Restarts':'0','WorkDir':str(ROOT),'Command':str(ROOT/'ops-r7/interactive.sbatch'),'Comment':reservation+':'+payload}
 for k,v in expected.items():assert fields.get(k)==v,(k,fields.get(k))
 assert fields.get('UserId','').split('(')[0]=='ckwong627'
 assert 'gres/gpu=2' in fields.get('AllocTRES','').split(',')
 assert fields['TimeLimit']=='01:00:00'
 assert fields['NodeList'].casefold()==socket.gethostname().split('.')[0].casefold()
 assert fields.get('NumNodes')=='1' and fields.get('MinMemoryNode')=='256G'
 start=datetime.fromisoformat(fields['StartTime']).timestamp()
 assert 0<=time.time()-start<3540
 return start,fields

def validated_numeric_indices(rows):
 indices=[x['nvml']['index'] for x in rows]
 assert len(indices)==2 and all(re.fullmatch(r'[0-9]+',x) for x in indices)
 assert len(set(indices))==2
 return indices

def verify_reenumeration(expected,translated,single):
 assert translated==expected,'Numeric CUDA mask selected different devices or order'
 assert single==[dict(expected[1],ordinal=0)],'Single-GPU service mask selected a different device'

def identity(job,state):
 """Keep inherited Slurm mask; ask CUDA for UUIDs, cross-check each through NVML."""
 original=os.environ.get('CUDA_VISIBLE_DEVICES','')
 ids=original.split(',');assert len(ids)==2 and len(set(ids))==2
 assert all(re.fullmatch(r'\d+',x) or UUID.fullmatch(x) for x in ids)
 cmd,env=base_command('engine',job,{'CUDA_VISIBLE_DEVICES':original,'PYTHONDONTWRITEBYTECODE':'1'})
 p=subprocess.run(cmd+[str(ROOT/'conda/engine/bin/python'),'-I','-B',str(ROOT/'ops-r7/cuda_probe.py')],env=env,capture_output=True,text=True,timeout=60)
 assert p.returncode==0,p.stderr[-2000:]
 devices=json.loads(p.stdout);assert len(devices)==2
 assert len({x['uuid'] for x in devices})==2
 rows=[]
 for d in devices:
  assert UUID.fullmatch(d['uuid']) and d['compute_capability']==[9,0]
  assert re.search(r'\bH100\b',d['name']) and 75*1024**3<=d['total_bytes']<=82*1024**3
  raw=command_output(['nvidia-smi','--id='+d['uuid'],'--query-gpu=uuid,name,memory.used,memory.total,mig.mode.current,pci.bus_id,driver_version,index','--format=csv,noheader,nounits'])
  r=list(csv.reader(io.StringIO(raw)));assert len(r)==1 and len(r[0])==8
  ident,name,used,total,mig,pci,driver,index=[x.strip() for x in r[0]]
  assert ident.lower()==d['uuid'].lower() and re.search(r'\bH100\b',name) and '80GB' in name
  assert float(used)<=2000 and 75*1024<=float(total)<=82*1024 and mig=='Disabled'
  assert pci.lower().lstrip('0')==d['pci'].lower().lstrip('0')
  assert int(driver.split('.')[0])>=610
  processes=command_output(['nvidia-smi','--id='+d['uuid'],'--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
  assert not processes,'Allocation has existing compute processes; refusing to interfere'
  rows.append(dict(d,nvml={'name':name,'used_mib':used,'total_mib':total,'mig':mig,'driver':driver,'index':index}))
 assert os.environ['CUDA_VISIBLE_DEVICES']==original
 indices=validated_numeric_indices(rows)
 def reprobe(mask,count):
  args,host=base_command('engine',job,{'CUDA_VISIBLE_DEVICES':mask,'DH_EXPECTED_DEVICE_COUNT':str(count),'PYTHONDONTWRITEBYTECODE':'1'})
  p=subprocess.run(args+[str(ROOT/'conda/engine/bin/python'),'-I','-B',str(ROOT/'ops-r7/cuda_probe.py')],env=host,capture_output=True,text=True,timeout=60)
  assert p.returncode==0,p.stderr[-1000:]
  return json.loads(p.stdout)
 translated=reprobe(','.join(indices),2);single=reprobe(indices[1],1)
 verify_reenumeration(devices,translated,single)
 result={'job_id':job,'original_cuda_visible_devices':original,'devices':rows,'ordered_uuids':[d['uuid'] for d in devices],'ordered_indices':indices,'numeric_mask_reenumeration_matches_exactly':True,'single_gpu_mask_reenumeration_matches_exactly':True,'passed':True,'no_context_created_by_probe':True}
 save(state/'gpu-identity.json',result);return result

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
 checked=source_check()
 if args.check_only:print(json.dumps(dict(checked,gpu_used=False)));return
 model_check()
 job=os.environ['SLURM_JOB_ID'];assert re.fullmatch(r'[1-9][0-9]*',job)
 reservation=os.environ['DH_RESERVATION'];assert re.fullmatch(r'r-[0-9a-f]{32}',reservation)
 payload=os.environ['DH_PAYLOAD_SHA256'];assert re.fullmatch(r'[0-9a-f]{64}',payload)
 binding=json.loads((ROOT/'ops-r7/job-binding.json').read_text());assert binding=={'job':job,'reservation':reservation,'payload_sha256':payload}
 rows=[{'path':'ops-r7/'+n,'sha256':sha(ROOT/'ops-r7'/n)} for n in ['runtime_controller.py','cuda_probe.py','interactive.sbatch']]
 assert hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()==payload,'Actual runtime adapter differs from bound payload'
 start,fields=job_binding(job,reservation,payload);deadline=start+3600-60
 state=ROOT/'state'/job;state.mkdir(parents=True,exist_ok=False)
 for rel in ['uploads','worker-uploads','worker-hls_output','worker-generated_videos','runs','gallery']: (state/rel).mkdir()
 initialize_avatar_state(state)
 for port in PORTS.values():
  with socket.socket() as s:s.bind(('0.0.0.0',port))
 gpu=identity(job,state);ordered=gpu['ordered_indices']
 private=socket.gethostbyname(socket.gethostname());assert ipaddress.ip_address(private).is_private and not ipaddress.ip_address(private).is_loopback
 user='dh-'+secrets.token_hex(6);credential=secrets.token_urlsafe(24)
 turnconf=state/'turn.conf';turnconf.write_text('\n'.join(['listening-ip='+private,'relay-ip='+private,'listening-port='+str(PORTS['turn']),'relay-threads=1','min-port=30210','max-port=30229','realm=dh-upstream','lt-cred-mech','user='+user+':'+credential,'no-cli','no-tls','no-dtls','no-tcp-relay','allowed-peer-ip='+private,'denied-peer-ip=0.0.0.0-255.255.255.255','no-multicast-peers','no-software-attribute','log-file='+str(state/'turn-server.log'),'pidfile='+str(state/'turn-server.pid')])+'\n');turnconf.chmod(0o600)
 children=[];logs=[];shutting=False
 def stop_handler(sig,frame):
  nonlocal shutting
  shutting=True
 signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
 def alive(exempt=()):
  assert not shutting and time.time()<deadline,'Job deadline/stop reached'
  assert not (state/'stop').exists(),'Operator requested stop'
  for name,p in children:
   if name not in exempt:assert p.poll() is None,(name,'exited',p.returncode)
 def env_for(role):
  e=default_env(role)
  # Replacements are deployment paths, assigned GPUs and private ports only.
  e.update(CUDA_VISIBLE_DEVICES=','.join(ordered) if role=='liveact' else ordered[1],PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',DH_LLM_PYTHON=str(ROOT/'conda/llm/bin/python'),DH_ENGINE_PYTHON=str(ROOT/'conda/engine/bin/python'),VOXCPM_OMNI_VENV=str(ROOT/'conda/voxcpm-omni'),LLM_PORT=str(PORTS['llm']),DH_ENGINE_PORT=str(PORTS['engine']),VOXCPM_PORT=str(PORTS['voxcpm-tts']),VOXCPM_OMNI_PORT=str(PORTS['voxcpm-omni']),VOXCPM_OMNI_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-omni']),LLM_BASE_URL='http://127.0.0.1:'+str(PORTS['llm'])+'/v1',TTS_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-tts']),HI_TTS_BASE_URL='http://127.0.0.1:'+str(PORTS['voxcpm-tts']),LIVEACT_BASE_URL='http://127.0.0.1:'+str(PORTS['liveact']),DH_WARMUP_URL='http://127.0.0.1:'+str(PORTS['llm'])+'/v1/chat/completions',DH_INTERNAL_IP=private,DH_PUBLIC_IP='',DH_STUN_URL='',DH_TURN_URL='turn:127.0.0.1:'+str(PORTS['turn'])+'?transport=tcp',DH_TURN_USERNAME=user,DH_TURN_CREDENTIAL=credential,DH_TURN_LISTEN_PORT=str(PORTS['turn']),DH_TURN_RELAY_MIN_PORT='30210',DH_TURN_RELAY_MAX_PORT='30229',DH_ICE_TRANSPORT_POLICY='relay',DH_PLATFORM_BASE_URL='',DH_PLATFORM_API_KEY='',DH_INTERNAL_API_KEY='',DH_AGENT_API_KEY='')
  # Startup-only allowance for the original cold SR/decoder compilation.
  if role=='liveact':e['LIVEACT_VAE_STARTUP_TIMEOUT_SEC']='1800'
  e['PYTHONPATH']='/app'
  e['LD_LIBRARY_PATH']=str(ROOT/'multimedia/root/usr/lib/x86_64-linux-gnu')+':/usr/local/cuda/lib64:/.singularity.d/libs'
  e['OPENCV_FOR_THREADS_NUM']='2'
  e['PATH']=runtime_path(role)
  return e
 def launch(name,body=None,gpu_service=True,extra=None):
  role='engine' if name=='turn' else name
  e=env_for(role);e.update(extra or {})
  cmd,host=base_command(role,job,e,gpu=gpu_service)
  if body is None:body=json.loads((ROOT/'upstream-default-services.json').read_text())[role]['entrypoint']
  log=(state/(name+'.log')).open('xb');logs.append(log)
  p=subprocess.Popen(cmd+body,env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children.append((name,p));return p
 def wait_http(port,path,maximum,validate=None):
  import urllib.request
  until=min(deadline,time.time()+maximum);last='not started'
  while time.time()<until:
   alive()
   try:
    with urllib.request.urlopen('http://127.0.0.1:'+str(port)+path,timeout=4) as f:data=json.load(f)
    if validate is None or validate(data):return data
    last='HTTP returned but readiness predicate is false'
   except (OSError,ValueError) as err:last=type(err).__name__
   time.sleep(1)
  raise TimeoutError(str((port,path,last)))
 try:
  # Check every original model role before any model process starts.
  cmd,host=base_command('engine',job,env_for('engine'),gpu=False)
  checked_models=subprocess.run(cmd+[str(ROOT/'conda/engine/bin/python'),'/app/engine/check_models.py','all'],env=host,capture_output=True,text=True,timeout=90)
  (state/'original-all-model-check.log').write_text(checked_models.stdout+checked_models.stderr);assert checked_models.returncode==0
  turn=launch('turn',[str(ROOT/'turn/root/usr/bin/turnserver'),'-c',str(turnconf)],False,{'LD_LIBRARY_PATH':str(ROOT/'turn/root/usr/lib/x86_64-linux-gnu')})
  worker=json.loads((ROOT/'upstream-default-services.json').read_text())['liveact']['command'][0]
  worker=worker.replace('/usr/local/bin/start-liveact','/app/deploy/entrypoints/start_liveact.sh').replace('/home/longman/.venvs/soulx-liveact-exp/bin/python',str(ROOT/'conda/liveact/bin/python')).replace('--port 5010','--port '+str(PORTS['liveact']))
  launch('liveact',['/bin/bash','-lc',worker])
  launch('llm');wait_http(PORTS['llm'],'/v1/models',1200,lambda d:any(x.get('id')=='gemma-4-26B-A4B-it' for x in d.get('data',[])))
  warm=launch('warmup',gpu_service=False)
  warm_deadline=min(deadline,time.time()+650)
  while warm.poll() is None:
   alive(('warmup',));assert time.time()<warm_deadline,'Original LLM warmup exceeded allowed time';time.sleep(.5)
  assert warm.returncode==0,'Original LLM warmup failed'
  children.pop()
  launch('voxcpm-omni');wait_http(PORTS['voxcpm-omni'],'/v1/models',900)
  launch('voxcpm-tts');wait_http(PORTS['voxcpm-tts'],'/info',180)
  wait_http(PORTS['liveact'],'/api/health',2400,lambda d:d.get('status')=='ok' and d.get('engine_resolution')==[256,416] and d.get('engine_world_size')==1)
  launch('engine');health=wait_http(PORTS['engine'],'/healthz',600)
  startup_log=(state/'engine.log').read_text(errors='replace')
  for forbidden in ['FireRed text EOT unavailable','built-in voice spk_bcec238c7c9543fe registration failed','parked LiveAct warmup timed out','startup avatar prepare failed']:
   assert forbidden not in startup_log,'Original complete profile degraded: '+forbidden
  save(state/'service-ready.json',{'job':job,'ports':PORTS,'private_ip':private,'ready_epoch':time.time(),'deadline_epoch':deadline,'original_health':health,'browser_video_acceptance_pending':True,'source_unchanged':True})
  while True:alive();time.sleep(.5)
 except BaseException as exc:
  save(state/'controller-end-reason.json',{'type':type(exc).__name__,'message':str(exc),'epoch':time.time()})
  raise
 finally:
  for _,p in children:
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
  for _,p in children:
   try:p.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
  for log in logs:log.close()
  save(state/'processes-reaped.json',{'children':{name:{'pid':p.pid,'exit':p.returncode} for name,p in children},'all_reaped':all(p.poll() is not None for _,p in children),'epoch':time.time()})

if __name__=='__main__':main()
