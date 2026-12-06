"""Stage one new CPU candidate and authorized original inputs; no GPU or Git writes."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,json,subprocess,time
F=Path(__file__).resolve().parent;P=F.parent.parent
OLD=F.parent/'r13-avatar-complete-20261116-r1'
ROOT='/data/user/ckwong627/workdir/fyp-'+F.name
OLDROOT='/data/user/ckwong627/workdir/fyp-'+OLD.name
sha=lambda raw:hashlib.sha256(raw).hexdigest()
def save(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2);stream.write('\n')

def main():
    D=F/'initial-CPU-stage-r1';D.mkdir()
    origin=json.loads((F/'source-origin.json').read_bytes())
    names=set(origin['files'])|{'phase-repair-r1/before/gpu_admission.py'}
    before=ast.parse((OLD/'payload/gpu_admission.py').read_bytes())
    after=ast.parse((F/'payload/gpu_admission.py').read_bytes())
    def without_phases(tree):return [ast.dump(n) for n in tree.body if not(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PHASES' for t in n.targets))]
    assert without_phases(before)==without_phases(after)
    changes=[]
    for name,row in origin['files'].items():
        raw=(F/name).read_bytes();normalized=(OLD/name).read_bytes().replace(OLD.name.encode(),F.name.encode()).replace(b'fyp-r13-avatar-s1r5',b'fyp-r13-avatar-s1r5-r2')
        if raw!=normalized:changes.append(name)
    assert set(changes)=={'payload/gpu_admission.py','payload/test_full_controller.py','payload/test_gpu_admission.py'},changes
    support=F/'full-support-current.json';old_support=support.read_bytes()
    (F/'phase-repair-r1/full-support-before.json').write_bytes(old_support)
    support.write_text(json.dumps({name:dict(bytes=(F/name).stat().st_size,sha256=sha((F/name).read_bytes())) for name in json.loads(old_support)},indent=2)+'\n')
    names.update({'full-support-current.json','source-composition.json'})
    rows={}
    for name in sorted(names):
        raw=(F/name).read_bytes()
        if name.endswith('.py'):compile(raw,str(F/name),'exec')
        old_path=OLD/name
        row=dict(bytes=len(raw),sha256=sha(raw))
        if old_path.is_file() and old_path.read_bytes()==raw:row['copy_from']=str(Path(OLDROOT)/name).replace('\\','/')
        else:row['base64']=base64.b64encode(raw).decode()
        rows[name]=row
    public_rows={n:{k:v for k,v in row.items() if k!='base64'} for n,row in rows.items()}
    save(D/'input-manifest.json',public_rows)
    save(F/'phase-repair-r1/source-scope-audit.json',dict(passed=True,changed_beyond_ROOT_bindings=changes,
        production_behavior_changed_files=['payload/gpu_admission.py'],gpu_helper_change='Only PHASES adds the two exact full-controller stage labels; query command, empty-output predicate, failures and evidence writes unchanged.',
        helper_functions_AST_unchanged=True,full_controller_logic_unchanged=True,strict_owner_budget_deadline_source_gates_unchanged=True,
        parent_source_unchanged=True,new_inputs=len(rows),qualified=False,execution_allowed=False,epoch=time.time()))
    program='ROOT='+repr(ROOT)+'\nOLDROOT='+repr(OLDROOT)+'\nFILES='+repr(rows)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,shutil,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);assert not r.exists(),'New candidate ROOT must not exist'
assert r.parent==Path('/data/user/ckwong627/workdir') and r.name=='fyp-r13-avatar-complete-20261117-r1'
assert not os.environ.get('SLURM_JOB_ID')
q=subprocess.run(['squeue','-h','-u','ckwong627','-n','fyp-r13-avatar-s1r5-r2','-o','%i|%T|%R'],capture_output=True,timeout=20)
assert q.returncode==0 and not q.stdout.strip()
for name,row in FILES.items():
 p=r/name;assert p.resolve().is_relative_to(r.resolve()) and '..' not in Path(name).parts
 if 'copy_from' in row:
  source=Path(row['copy_from']);assert source.is_relative_to(Path(OLDROOT)) and source.is_file() and not source.is_symlink()
  raw=source.read_bytes()
 else:raw=base64.b64decode(row['base64'])
 assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],name
r.mkdir()
for name,row in FILES.items():
 p=r/name;p.parent.mkdir(parents=True,exist_ok=True)
 raw=Path(row['copy_from']).read_bytes() if 'copy_from' in row else base64.b64decode(row['base64'])
 with p.open('xb') as f:f.write(raw)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
compiled=0
for name in FILES:
 if name.endswith('.py'):compile((r/name).read_bytes(),str(r/name),'exec');compiled+=1
assets=json.loads((r/'demo-assets-r2/plan.json').read_bytes())
for row in assets['copy_files']:
 source=Path(row['source']);target=r/row['target']
 assert source.is_file() and not source.is_symlink() and target.resolve().is_relative_to(r.resolve())
 raw=source.read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
 target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert target.read_bytes()==raw
 else:
  with target.open('xb') as f:f.write(raw)
(r/'payload/slurm-client/scontrol').chmod(0o700)
sys.path.insert(0,str(r/'payload'));import reference_contract as c,demo_assets
assert c.ROOT==r and c.JOB_NAME=='fyp-r13-avatar-s1r5-r2'
verified=demo_assets.verify(r)
print(json.dumps(dict(passed=True,ROOT=ROOT,files=len(FILES),bytes=sum(x['bytes'] for x in FILES.values()),compiled_python_modules=compiled,
 copied_unchanged_files=sum('copy_from' in x for x in FILES.values()),private_input_files=len(verified['copy_files']),private_registrations=0,preview_requests=0,GPU_used=False,models_loaded=False,
 queue=dict(command=q.args,exit=q.returncode,stdout=q.stdout.decode(),stderr=q.stderr.decode()),new_qualification=False,epoch=time.time())))
'''
    compile(program,'stage-new-inputs.py','exec');(D/'remote-program.py').write_text(program,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('repair_stage_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=subprocess.run([*module.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=200)
    (D/'stdout.raw').write_bytes(result.stdout);(D/'stderr.raw').write_bytes(result.stderr)
    save(D/'process.json',dict(exit=result.returncode,epoch=time.time()))
    assert result.returncode==0,result.stderr.decode(errors='replace')[-2000:]
    receipt=json.loads(result.stdout);assert receipt['passed'];save(D/'receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
