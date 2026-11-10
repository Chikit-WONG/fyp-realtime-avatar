import ast,hashlib,json,time,sys
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-colour-observe-20261110-r1';J=P/'output/r13-colour-observe-20261110-r1/job-818315';R=J/'review'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
raws={}
for rel in ['step-002-AZ/private-diagnostics/runs/pipeline-vae.log','step-002-AZ/private-diagnostics/liveact.log','slurm.err']:
 b=(J/rel).read_bytes();lines=b.split(b'\n');found=[i for i,l in enumerate(lines) if any(x in l for x in [b'SyntaxError',b'RuntimeError',b'fast_sr.py',b'from __future__',b'pipeline VAE worker exited'])]
 use=sorted({n for i in found for n in range(max(0,i-5),min(len(lines),i+3))})
 raws[rel]=dict(bytes=len(b),sha256=sha(b),raw_LF=[dict(LF=n+1,text=lines[n].decode('utf8','replace')) for n in use])
checks={}
for arm in ('AY','AZ'):
 checks[arm]={}
 manifest=json.loads((J/'revisions'/arm/'manifest.json').read_text('utf8'))
 for n,digest in manifest['files'].items():
  p=H/'revisions'/arm/n;b=p.read_bytes();assert sha(b)==digest,(arm,n)
  if p.suffix!='.py':continue
  ast.parse(b,filename=str(p));err=None
  try:compile(b,str(p),'exec')
  except SyntaxError as exc:err=dict(type=type(exc).__name__,message=exc.msg,line=exc.lineno,offset=exc.offset,text=exc.text)
  checks[arm][n]=dict(sha256=digest,ast_parse=True,whole_file_compile=err is None,error=err)
assert not checks['AZ']['fast_sr.py']['whole_file_compile']
p=H/'revisions/AZ/fast_sr.py';b=p.read_bytes();text=b.decode('utf8')
lines=text.splitlines(keepends=True)
i=next(i for i,l in enumerate(lines) if l.strip()=='import colour_trace as _fyp_colour')
assert lines[i+1].strip()=='from __future__ import annotations'
lines[i],lines[i+1]=lines[i+1],lines[i]
fixed=''.join(lines)
compile(fixed,'independent-fast_sr.py','exec')
a=ast.parse(text);c=ast.parse(fixed)
# Only the relative positions of the identical two imports change.
a.body[1],a.body[2]=a.body[2],a.body[1]
assert ast.dump(a,include_attributes=False)==ast.dump(c,include_attributes=False)
draft=R/'proposed-startup-repair';draft.mkdir(exist_ok=False);(draft/'fast_sr.py').write_bytes(fixed.encode('utf8'))
tests={}
for rel in ['payload/test_colour_probe.py','payload/test_colour_binding.py','payload/test_colour_wire_fixed.py','revision_operator.py','payload/cpu_preflight.py']:
 p=H/rel
 if not p.exists():continue
 raw=p.read_bytes();lines=raw.split(b'\n');targets=[dict(raw_LF=i+1,text=l.decode('utf8','replace')) for i,l in enumerate(lines) if any(t in l for t in [b'ast.parse',b'compile(',b'fast_sr',b'test_colour'])]
 tests[rel]=dict(sha256=sha(raw),matching_raw_LF=targets)
report=dict(job='818315',epoch=time.time(),actual_failure='AZ isolated pipeline decoder rejected fast_sr.py at import: future import followed executable import.',raw_evidence=raws,source_checks=checks,qualification_gap=dict(ast_parse_is_not_whole_file_compile=True,extracted_class_compile_did_not_compile_module_imports=True,original_tests_preserved=tests),repair=dict(path=str((draft/'fast_sr.py').relative_to(P)),sha256=sha((draft/'fast_sr.py').read_bytes()),only_two_imports_reordered=True,whole_file_compile=True,exec_or_CUDA_initialized=False,deployed=False,qualified=False,reserved=False),limits=['No frozen file, old qualification or deployed revision modified.','Whole-file compile is local source diagnosis; it does not establish imports, startup, CUDA or full service qualification.','AZ has no service-ready/captures; absence is failure/unverified, not a completed zero-event run.'])
write(R/'startup-failure-proof.json',report)
print(json.dumps(dict(compile_failures=[dict(arm=a,file=n,error=x['error']) for a,v in checks.items() for n,x in v.items() if not x['whole_file_compile']],proposed_repair=report['repair']),ensure_ascii=False))

