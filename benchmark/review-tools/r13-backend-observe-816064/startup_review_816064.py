"""Fresh immutable bootstrap, renderer, GPU-suite, launch and TTS evidence."""
import json,hashlib,re
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
J=P/'output/r13-backend-observe-20261109-r1/job-816064';V=J/'review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p):return dict(path=p.relative_to(J).as_posix(),sha256=sha(p))
identity=read(J/'window/gpu-identity.json');queries=[];steps={};warnings=[];nul=[]
for f in [J/'window/gpu-admission.jsonl']+[s/'gpu-admission.jsonl' for s in sorted(J.glob('step-*'))]:
 for lf,raw in enumerate(f.read_bytes().split(b'\n'),1):
  if not raw.strip():continue
  d=json.loads(raw)
  if d['event']=='compute_process_query':queries.append(dict(**ref(f),raw_LF=lf,record=d))
assert len(queries)==7
assert all(q['record']['job']=='816064' and q['record']['hostname']=='ACD1-25' and q['record']['accepted'] and q['record']['query_succeeded'] and q['record']['returncode']==0 and q['record']['stdout']=='' for q in queries)
assert len({q['record']['gpu_uuid'] for q in queries if q['record']['phase']=='bootstrap'})==3
for step in sorted(J.glob('step-*')):
 arm=step.name.rsplit('-',1)[-1];ready=read(step/'service-ready.json');manifest=read(J/'revisions'/arm/'manifest.json');preflight=read(step/'gpu-preflight.json')
 assert ready['job']=='816064' and ready['revision']==arm and ready['health']['ok'] and preflight['passed'] and preflight['revision']==arm
 digest=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert ready['revision_digest']==digest
 suites=[dict(raw_LF=n,text=b.decode('utf8','replace')) for n,b in enumerate((step/'gpu-preflight.log').read_bytes().split(b'\n'),1) if re.search(rb'\d+ passed',b)];assert len(suites)==1 and re.search(r'374 passed, 5 warnings',suites[0]['text'])
 launches={}
 for name in ('decode-diagnostic-launch.json','reserve-diagnostic-launch.json'):
  launch=read(step/name);assert launch['job']=='816064' and launch['revision']==arm
  assert all(manifest['files'][k]==v for k,v in launch['source_sha256'].items());launches[name]=dict(**ref(step/name),record=launch)
 assert (launches['decode-diagnostic-launch.json']['record']['worker_features'].get('LIVEACT_BACKEND_PHASE_TRACE') or '0')==('1' if arm=='AX' else '0')
 assert (launches['reserve-diagnostic-launch.json']['record']['gateway_features'].get('DH_RESERVE_PHASE_TRACE') or '0')==('1' if arm=='AX' else '0')
 assert launches['decode-diagnostic-launch.json']['record']['worker_features']['LIVEACT_DECODE_PHASE_TRACE']=='1'
 render=read(step/'renderer-identity.json');assert render['passed'];steps[arm]=dict(gpu_test_log=ref(step/'gpu-preflight.log'),gpu_test_summary=suites[0],gpu_preflight=preflight,service_ready=ready,revision_digest=digest,launches=launches,renderer=render)
 for p in (step/'private-diagnostics').rglob('*.log'):
  raw=p.read_bytes();nul.append(dict(**ref(p),NUL=raw.count(b'\0'),bytes=len(raw)))
  selected=[dict(raw_LF=n,text=b.decode('utf8','replace')) for n,b in enumerate(raw.split(b'\n'),1) if re.search(rb'WARNING|ERROR|Traceback|finite prompt observation timed out|listen cue failed|parked.*warm=False',b)]
  if selected:warnings.append(dict(**ref(p),entries=selected))
assert steps['AW']['renderer']['devices']==steps['AX']['renderer']['devices']
tts=read(J/'window/private-startup/tts-link-runtime.json')
assert tts['passed'] and tts['regular_project_inputs'] and tts['negative_control_failed'] and tts['positive_link_passed']
assert len(tts['paths']['project'])==3 and all(x['exists'] and x['is_file'] and not x['is_symlink'] for x in tts['paths']['project'])
assert tts['artifact_sha256']=='85111034be5912cf6c5a8460f381b4cccdc1ca56e14aaa722318bdff9bcd60ae'
speech=[];started=[]
for p in (J/'window/private-startup').glob('*.log'):
 selected=[]
 for lf,b in enumerate(p.read_bytes().split(b'\n'),1):
  item=dict(path=p.relative_to(J).as_posix(),raw_LF=lf,text=b.decode('utf8','replace'))
  if b'/v1/audio/speech' in b and b'200 OK' in b:speech.append(item)
  if b'Application startup complete' in b:started.append(item)
  if re.search(rb'WARNING|ERROR|out of memory|Traceback',b):selected.append(item)
 if selected:warnings.append(dict(**ref(p),entries=selected))
data=dict(job=816064,node='ACD1-25',identity=identity,queries=queries,seven_raw_empty_process_queries=True,steps=steps,TTS=tts,speech_HTTP200=speech,application_started=started,retained_warnings=warnings,NUL_audit=nul,scope='Actual original byte-LF runtime receipts. Link checks and three regular libraries do not substitute for either per-step service readiness. Both actual GPU suites have five retained warnings. No full-call, speed, output-equivalence or physical acceptance follows from these checks.')
(V/'startup-runtime-proof.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps(dict(empty_queries=7,arms={a:v['gpu_test_summary'] for a,v in steps.items()},sampling=tts['artifact_sha256'],speech_HTTP200=len(speech),warning_files=len(warnings))))
