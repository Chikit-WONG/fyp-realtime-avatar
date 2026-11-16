"""Only correct two CPU fixture job allowlists; keep prior outputs and production bytes."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,json,time
H=Path(__file__).resolve().parent;D=H/'cpu-fixture-repair-r1';D.mkdir()
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,j):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(j,f,ensure_ascii=False,indent=2);f.write('\n')
def keep(name):
 p=H/name;target=D/'before'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
 return p.read_bytes()
old=keep('voice-source-manifest.json');old_manifest=json.loads(old);old_sha=sha(old)
changes={}
for name,before,after in [('payload/cpu_registered_gateway_server.py',"job in ('999913','999914')","job in ('999925','999924')"),
 ('payload/cpu_registered_startup_chain.py',"(('good','999923'),('faults','999924'))","(('good','999925'),('faults','999924'))")]:
 raw=keep(name);assert raw.count(before.encode())==1;new=raw.replace(before.encode(),after.encode())
 assert ast.dump(ast.parse(new.decode().replace(after,before)),include_attributes=False)==ast.dump(ast.parse(raw),include_attributes=False)
 compile(new,str(H/name),'exec',dont_inherit=True);(H/name).write_bytes(new);changes[name]=dict(before=sha(raw),after=sha(new))
name='payload/payload-manifest.json';raw=keep(name);rows=json.loads(raw)
for row in rows:
 for f,delta in changes.items():
  if row['path']=='../fyp-'+H.name+'/'+f:row.update(bytes=(H/f).stat().st_size,sha256=delta['after'])
new=(json.dumps(rows,indent=2)+'\n').encode();(H/name).write_bytes(new);changes[name]=dict(before=sha(raw),after=sha(new))
current={n:sha((H/n).read_bytes()) for n in old_manifest['files']}
assert set(n for n in current if current[n]!=old_manifest['files'][n])==set(changes)
canonical=lambda x:sha(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode())
manifest=dict(old_manifest,files=current,payload_sha256=canonical(current))
(H/'voice-source-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
proof=dict(passed=True,old_source_manifest_sha256=old_sha,new_source_manifest_sha256=sha((H/'voice-source-manifest.json').read_bytes()),
 old_payload_sha256=old_manifest['payload_sha256'],new_payload_sha256=manifest['payload_sha256'],changed_files=changes,
 only_CPU_fixture_job_literals_and_derived_inventory=True,production_runtime_files_unchanged=True,
 retained_passed_steps=['resource','nss','actual-startup','registered','linux-ownership'],
 retained_results_keep_original_source_SHA=True,no_old_job_qualification_reused=True,
 failure_original='chain-good-fixture-failure-r1/evidence-manifest.json',new_good_fixture_job='999925',pending_fault_fixture_job='999924',
 no_Slurm_jobs=True,automatic_retry=False,execution_allowed=False,epoch=time.time())
for name in proof['retained_passed_steps']:
 j=json.loads((H/'qualification-run-r1'/(name+'.json')).read_bytes());assert j['exit']==0 and j['source_manifest_sha256']==old_sha
# All runtime modules and every dependency outside the two inert fixture entry files are byte-identical.
assert len([n for n in current if n not in changes])==230
save(D/'source-scope-audit.json',proof)
# A separate revised good-case driver leaves the failure receipt and all prior driver hashes intact.
driver=(H/'check_startup_cpu.py').read_text()
driver=driver.replace("'chain-good':'999923'","'chain-good':'999925'")
driver=driver.replace("('preflight-'+args.case+'.json')","('preflight-'+args.case+'-r2.json')")
driver=driver.replace("('preflight-'+args.case+'.raw')","('preflight-'+args.case+'-r2.raw')")
with (H/'check_startup_cpu_corrected.py').open('x',encoding='utf8',newline='\n') as f:f.write(driver)
compile(driver,str(H/'check_startup_cpu_corrected.py'),'exec',dont_inherit=True)
files={n:(H/n).read_bytes() for n in changes};files['voice-source-manifest.json']=(H/'voice-source-manifest.json').read_bytes()
save(D/'transfer-manifest.json',dict(destination='/data/user/ckwong627/workdir/fyp-'+H.name,files={n:dict(bytes=len(b),sha256=sha(b)) for n,b in files.items()},file_count=len(files),bytes=sum(map(len,files.values())),GPU_actions=False))
program='ROOT='+repr('/data/user/ckwong627/workdir/fyp-'+H.name)+'\nOLD='+repr({**{n:v['before'] for n,v in changes.items()},'voice-source-manifest.json':old_sha})+'\nNEW='+repr({n:sha(b) for n,b in files.items()})+'\nPAY='+repr({n:base64.b64encode(b).decode() for n,b in files.items()})+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
r=Path(ROOT);assert r.resolve()==r and not (r/'payload/job-binding.json').exists() and not (r/'cpu-validation-complete.json').exists()
active=[l for l in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in l];assert not active
backup=r/'cpu-fixture-repair-r1';assert not backup.exists()
for n,d in OLD.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==d,n
backup.mkdir()
for n in OLD:
 p=backup/n;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write((r/n).read_bytes())
for n,encoded in PAY.items():
 raw=base64.b64decode(encoded,validate=True);assert hashlib.sha256(raw).hexdigest()==NEW[n]
 (r/n).write_bytes(raw)
sys.path.insert(0,str(r/'payload'));import reference_contract as c
manifest=c.sources(r);c.external_sources(r)
result=dict(passed=True,old_files=OLD,new_files={n:c.sha(r/n) for n in NEW},payload_sha256=manifest['payload_sha256'],remaining_candidate_processes=active,backup=str(backup),no_GPU=True,epoch=time.time())
assert result['new_files']==NEW
print(json.dumps(result))
'''
(D/'remote-patch.py').write_text(program,encoding='utf8')
sp=importlib.util.spec_from_file_location('fixture_only_transfer',H/'stage.py');st=importlib.util.module_from_spec(sp);sp.loader.exec_module(st)
save(D/'transfer-intent.json',dict(automatic_retry=False,epoch=time.time()))
raw=st.transport().run(program,90);(D/'transfer.raw').write_text(raw,encoding='utf8');remote=json.loads(raw);assert remote['passed']
save(D/'source-staged.json',remote)
print(json.dumps(proof))
