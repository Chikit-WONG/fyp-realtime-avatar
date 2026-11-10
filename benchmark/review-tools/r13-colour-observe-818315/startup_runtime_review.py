import json,hashlib,re,sys
from pathlib import Path
J=Path(sys.argv[1]).resolve();V=J/'review'
read=lambda p:json.loads(p.read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=lambda p:dict(path=p.relative_to(J).as_posix(),sha256=sha(p))
settled=read(J/'settlement.json');job=str(settled['job']);node=settled['status']['accounting'][-1]
assert job==J.name.removeprefix('job-') and settled['gpu_released']
assert (V/'blind-observations.json').exists()
queries=[];steps={};warnings=[];nul=[]
for f in [J/'window/gpu-admission.jsonl']+[s/'gpu-admission.jsonl' for s in sorted(J.glob('step-*'))]:
 for lf,line in enumerate(f.read_bytes().split(b'\n'),1):
  if not line.strip():continue
  d=json.loads(line)
  if d['event']=='compute_process_query':queries.append(dict(**ref(f),raw_LF=lf,record=d))
assert len(queries)==7
assert all(q['record']['job']==job and q['record']['hostname']==node and q['record']['accepted'] and q['record']['query_succeeded'] and q['record']['returncode']==0 and q['record']['stdout']=='' for q in queries)
assert len({q['record']['gpu_uuid'] for q in queries if q['record']['phase']=='bootstrap'})==3
for step in sorted(J.glob('step-*')):
 arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
 ready=read(step/'service-ready.json') if (step/'service-ready.json').exists() else None;manifest=read(J/'revisions'/arm/'manifest.json');preflight=read(step/'gpu-preflight.json')
 digest=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert ready is None or (ready['job']==job and ready['revision']==arm and ready['health']['ok'] and ready['revision_digest']==digest)
 assert preflight['passed'] and preflight['revision']==arm
 suites=[dict(raw_LF=n,text=b.decode('utf8','replace')) for n,b in enumerate((step/'gpu-preflight.log').read_bytes().split(b'\n'),1) if re.search(rb'\d+ passed',b)]
 assert len(suites)==1 and re.search(r'374 passed, 5 warnings',suites[0]['text'])
 launches={}
 for name in ('decode-diagnostic-launch.json','reserve-diagnostic-launch.json','host-step-diagnostic-launch.json','colour-diagnostic-launch.json'):
  if not (step/name).exists():
   launches[name]=dict(missing=True,verified=False);continue
  d=read(step/name);assert d['job']==job and d['revision']==arm and all(manifest['files'][k]==v for k,v in d['source_sha256'].items())
  launches[name]=dict(**ref(step/name),record=d)
 assert launches['decode-diagnostic-launch.json']['record']['worker_features']['LIVEACT_BACKEND_PHASE_TRACE']=='1'
 assert launches['decode-diagnostic-launch.json']['record']['worker_features']['LIVEACT_DECODE_PHASE_TRACE']=='1'
 assert launches['reserve-diagnostic-launch.json'].get('missing') or launches['reserve-diagnostic-launch.json']['record']['gateway_features']['DH_RESERVE_PHASE_TRACE']=='1'
 host=launches['host-step-diagnostic-launch.json']['record']
 assert (host['worker_features'].get('LIVEACT_HOST_STEP_PHASE_TRACE') or '0')=='1'
 render=read(step/'renderer-identity.json');assert render['passed']
 steps[arm]=dict(gpu_test_log=ref(step/'gpu-preflight.log'),gpu_test_summary=suites[0],gpu_preflight=preflight,service_ready=ready,service_ready_verified=ready is not None,revision_digest=digest,launches=launches,renderer=render,host_step_scope_verified=host['scope_proof']['scope_verified'])
 for p in (step/'private-diagnostics').rglob('*.log'):
  raw=p.read_bytes();nul.append(dict(**ref(p),NUL=raw.count(b'\0'),bytes=len(raw)))
  selected=[dict(raw_LF=n,text=b.decode('utf8','replace')) for n,b in enumerate(raw.split(b'\n'),1) if re.search(rb'WARNING|ERROR|Traceback|finite prompt observation timed out|listen cue failed|parked.*warm=False',b)]
  if selected:warnings.append(dict(**ref(p),entries=selected))
assert steps['AY']['renderer']['devices']==steps['AZ']['renderer']['devices']
tts=read(J/'window/private-startup/tts-link-runtime.json')
assert tts['passed'] and tts['regular_project_inputs'] and tts['negative_control_failed'] and tts['positive_link_passed']
assert len(tts['paths']['project'])==3 and all(x['exists'] and x['is_file'] and not x['is_symlink'] for x in tts['paths']['project'])
speech=[];started=[]
for p in (J/'window/private-startup').glob('*.log'):
 selected=[]
 for lf,b in enumerate(p.read_bytes().split(b'\n'),1):
  item=dict(path=p.relative_to(J).as_posix(),raw_LF=lf,text=b.decode('utf8','replace'))
  if b'/v1/audio/speech' in b and b'200 OK' in b:speech.append(item)
  if b'Application startup complete' in b:started.append(item)
  if re.search(rb'WARNING|ERROR|out of memory|Traceback',b):selected.append(item)
 if selected:warnings.append(dict(**ref(p),entries=selected))
result=dict(job=job,node=node,identity=read(J/'window/gpu-identity.json'),queries=queries,seven_raw_empty_process_queries=True,steps=steps,TTS=tts,speech_HTTP200=speech,application_started=started,retained_warnings=warnings,NUL_audit=nul,scope='Current original bytes and raw LF only. Missing host-step scope remains invalid; GPU preflight, link checks and service readiness do not imply continuity, output equivalence, speed or physical acceptance.')
(V/'startup-runtime-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps(dict(job=job,node=node,empty_queries=len(queries),arms={a:s['gpu_test_summary'] for a,s in steps.items()},sampling=tts['artifact_sha256'],warning_files=len(warnings))))

