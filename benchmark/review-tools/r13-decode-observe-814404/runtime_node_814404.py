"""Raw runtime, startup, and bounded counterexample evidence for job 814404."""
import collections, hashlib, json, re, sys
from pathlib import Path

J=Path(sys.argv[1]).resolve(); V=J/'review'
assert J.name=='job-814404'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,d): (V/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
steps={s.name.rsplit('-',1)[-1]:s for s in J.glob('step-*')}
raw=read(V/'raw-session-correspondence.json'); rt=read(V/'runtime-correlation.json')
vad=read(V/'vad-owner-proof.json'); pub=read(V/'prompt-state-proof.json'); seg=read(V/'segmented-host-proof.json')
queries=[]; tests={}; warnings=[]; nul=[]; compact={}
for f in [J/'window/gpu-admission.jsonl']+[s/'gpu-admission.jsonl' for s in steps.values()]:
 for i,b in enumerate(f.read_bytes().split(b'\n'),1):
  if not b.strip():continue
  q=json.loads(b)
  if q['event']=='compute_process_query':queries.append(dict(path=str(f.relative_to(J)),raw_LF=i,**q))
assert len(queries)==7 and all(q['query_succeeded'] and q['returncode']==0 and q['accepted'] and not q['stdout'].strip() for q in queries)
for a,s in steps.items():
 text=(s/'gpu-preflight.log').read_text(); summaries=re.findall(r'.*374 passed.*',text); assert len(summaries)==1
 ready=read(s/'service-ready.json'); assert ready['revision']==a and ready['job']=='814404' and ready['health']['ok']
 tests[a]=dict(summary=summaries[0],sha256=sha(s/'gpu-preflight.log'),ready=ready,preflight=read(s/'gpu-preflight.json'))
 for name in ['engine.log','liveact.log']:
  p=s/'private-diagnostics'/name; b=p.read_bytes(); nul.append(dict(path=str(p.relative_to(J)),bytes=len(b),NUL=b.count(b'\0'),sha256=sha(p)))
 for p in (s/'private-diagnostics').glob('*.log'):
  chosen=[dict(raw_LF=i,text=b.decode('utf8','replace')) for i,b in enumerate(p.read_bytes().split(b'\n'),1) if re.search(rb'WARNING|ERROR|Traceback|finite prompt observation timed out|listen cue failed|parked.*warm=False',b)]
  if chosen:warnings.append(dict(path=str(p.relative_to(J)),sha256=sha(p),entries=chosen))
 closes=[x['closes'][0] for x in vad[a]['sessions'].values()]; x=rt[a]; prime=x['interrupt_restart']
 assert all(q['two_owners_before_ack'] for q in x['ACKs']) and all(q['prime_sample_arithmetic_exact'] for q in prime)
 compact[a]=dict(gpu_tests=374,ACKs=len(x['ACKs']),two_owners_before_ACK=True,prime_count=len(prime),prime_appended_samples=[q['ack']['restart_prime']['appended_samples'] for q in prime],prime_first_window_wait_ms=[q['not_ready_to_ready_ms'] for q in prime],VAD_sessions=len(closes),VAD_frames=sum(c['snapshot']['completed'] for c in closes),max_native=max(c['snapshot']['max_inflight'] for c in closes),max_input=max(c['input_peak'] for c in closes),input_cap=8,max_native_ms=max(c['snapshot']['max_infer_ms'] for c in closes),threads_exited=all(not c['snapshot']['thread_alive'] for c in closes),resets=sum(c['snapshot']['resets_applied'] for c in closes),publication_count=pub[a]['publication_count'],terminals=pub[a]['terminal_count'],memory_errors=pub[a]['errors'],HTTP409=pub[a]['http409'],segments=seg[s.name],allocator=read(s/'allocator-runtime.json'))
tts=read(J/'window/private-startup/tts-link-runtime.json')
assert tts['artifact_sha256']=='b904d998acfa3f4faaa49f0e8241aba86db80aa91d110e2e9fd74ec302c88758'
assert tts['regular_project_inputs'] and len(tts['paths']['project'])==3 and all(q['is_file'] and not q['is_symlink'] for q in tts['paths']['project'])
speech=[]; startup=[]
for p in (J/'window/private-startup').glob('*.log'):
 rows=list(enumerate(p.read_bytes().split(b'\n'),1))
 speech += [dict(path=str(p.relative_to(J)),raw_LF=i,text=b.decode('utf8','replace')) for i,b in rows if b'/v1/audio/speech' in b and b'200 OK' in b]
 startup += [dict(path=str(p.relative_to(J)),raw_LF=i,text=b.decode('utf8','replace')) for i,b in rows if b'Application startup complete' in b]
 chosen=[dict(raw_LF=i,text=b.decode('utf8','replace')) for i,b in rows if re.search(rb'WARNING|ERROR|out of memory|Traceback',b)]
 if chosen:warnings.append(dict(path=str(p.relative_to(J)),sha256=sha(p),entries=chosen))
put('startup-runtime-proof.json',dict(node='ACD1-6',raw_process_queries=queries,seven_empty_queries=True,tests=tests,TTS=tts,speech_HTTP200_count=len(speech),speech_HTTP200=speech,application_started=startup,retained_warnings=warnings,NUL_audit=nul,scope='Actual node records. Three regular project libraries and actual sampling path/SHA; each step readiness independently recorded. Link-only stub is excluded by launcher source, no process environment dump. Warnings are retained and not declared fixed.'))
put('compact-runtime-proof.json',dict(arms=compact,limits=dict(idle_pool_GiB=8,combined_GiB=32,history_per_GPU_GiB=16,driver_free_GiB=10,source_frames=128,entries=32,host_segment_latents=2),scope='Exact KV/scale GPU suites, history, frame and memory proofs are distinct. Segment count is not per-token endpoint proof. Host timings include queues; copy enqueue is not DMA completion. Reset/cancel/concurrency above one were not triggered on GPU. GET metadata response not directly persisted.'))


print(json.dumps(dict(arms={a:dict(gpu_tests=x["gpu_tests"],ACKs=x["ACKs"],VAD_sessions=x["VAD_sessions"],threads_exited=x["threads_exited"]) for a,x in compact.items()},queries=len(queries),TTS_sampling=tts["artifact_sha256"])))
