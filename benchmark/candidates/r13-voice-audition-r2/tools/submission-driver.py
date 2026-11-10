"""Save exact receipts around the qualified once-only operator; no retry logic."""
from pathlib import Path
import hashlib,importlib.util,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-audition-20261110-r2'
W=Path(__file__).resolve().parent
def save(path,value):
 with path.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text('utf-8-sig'))
action=sys.argv[1]
assert action in ('preflight','submit-held','release','post-release')
if action=='preflight':
 for original,dest in [('finalize_reference_r2_qualification.py','finalize-cpu-qualification.py'),('collect_reference_r2_evidence.py','collect-cpu-evidence.py'),('stage_reference_r2_qualification.py','stage-qualification.py'),('run_reference_r2_qualification.py','run-cpu-qualification.py'),('audit_reference_r2_lifecycle.py','audit-lifecycle.py')]:
  raw=(W/original).read_bytes();target=H/dest
  if target.exists():assert target.read_bytes()==raw
  else:
   with target.open('xb') as f:f.write(raw)
 sys.path.insert(0,str(H/'payload'));import reference_contract as c
 frozen=c.sources(H);c.qualification(H,frozen)
 save(H/'source-freeze-final.json',dict(passed=True,payload_sha256=frozen['payload_sha256'],source_manifest_sha256=sha(H/'voice-source-manifest.json'),source_files=len(frozen['files']),qualification_sha256=sha(H/'cpu-validation-complete.json'),whole_python_modules_compiled=True,local_lifecycle_sha256={n:sha(H/n) for n in ('operator.py','export.py','monitor.py')},epoch=time.time()))
if action=='submit-held':
 assert read(H/'submission-preflight.json')['passed'] and not (H/'job.json').exists() and not (H/'reservation.json').exists()
 save(H/'submission-attempt.json',dict(action=action,epoch=time.time(),payload_sha256=read(H/'voice-source-manifest.json')['payload_sha256'],max_gpus=1,max_seconds=3600,max_cost='2.400000',new_reservation=False,adopts_only_existing_unbound_reservation=True,repeat_forbidden=True))
if action=='post-release':
 s=importlib.util.spec_from_file_location('current_reference_operator',H/'operator.py');op=importlib.util.module_from_spec(s);s.loader.exec_module(op)
 b=op.binding();status=op.remote('status',b);report=op.budget()
 budget={k:report[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit','committed_total_including_buffer','budget_exceeded')}
 budget['current_entry']=next(e for e in report['entries'] if e.get('job_id')==b['job'])
 budget['other_pending_entries']=[e for e in report['entries'] if e['state']!='settled' and e.get('job_id')!=b['job']]
 budget['epoch']=time.time()
 save(H/'post-release-status.json',status);save(H/'post-release-budget.json',budget)
 print(json.dumps(dict(job=b['job'],scheduler=status['scheduler'],budget={k:budget[k] for k in budget if k not in ('current_entry','other_pending_entries')},no_control_performed=True)));raise SystemExit(0)
args=[sys.executable,'-X','utf8','-I','-B',str(H/'operator.py'),action]
started=time.time()
try:p=subprocess.run(args,capture_output=True,timeout=180)
except subprocess.TimeoutExpired as exc:
 (H/(action+'.stdout.log')).write_bytes(exc.stdout or b'');(H/(action+'.stderr.log')).write_bytes(exc.stderr or b'')
 save(H/(action+'-timeout.json'),dict(action=action,command=args,started_epoch=started,ended_epoch=time.time(),uncertain=True,automatic_retry=False));raise
with (H/(action+'.stdout.log')).open('xb') as f:f.write(p.stdout)
with (H/(action+'.stderr.log')).open('xb') as f:f.write(p.stderr)
receipt=dict(action=action,command=args,exit=p.returncode,started_epoch=started,ended_epoch=time.time(),stdout_sha256=sha(H/(action+'.stdout.log')),stderr_sha256=sha(H/(action+'.stderr.log')))
if p.returncode==0:receipt['result']=json.loads(p.stdout)
save(H/({'preflight':'submission-preflight-invocation.json','submit-held':'submission-result-local.json','release':'release-invocation.json'}[action]),receipt)
if p.returncode:raise RuntimeError(p.stderr.decode('utf8',errors='replace')[-5000:])
if action=='preflight':save(H/'submission-preflight.json',receipt['result'])
r=receipt['result'];print(json.dumps(dict(action=action,exit=0,job=r.get('job') or r.get('binding',{}).get('job'),passed=r.get('passed'),scheduler=r.get('scheduler'),payload_sha256=r.get('payload_sha256'),qualification_sha256=r.get('qualification_sha256'))))
