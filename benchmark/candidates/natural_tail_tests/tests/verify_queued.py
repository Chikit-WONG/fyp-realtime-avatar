import importlib.util,json,time
from pathlib import Path
h=Path(__file__).resolve().parent;sp=importlib.util.spec_from_file_location('guarded_operator',h/'operator.py');o=importlib.util.module_from_spec(sp);sp.loader.exec_module(o);b=o.scope['binding']()
expected=[json.loads((h/f'control-{n}.json').read_text())['document'] for n in ('AS-formal','AT-formal','stop')]
x=o.scope['remote']('B='+repr(b)+'\nEXPECTED='+repr(expected)+'\n'+r'''
from pathlib import Path
import ast,json,sys,subprocess,hashlib,time
r=Path(ROOT);assert json.loads((r/'payload/job-binding.json').read_text())==B
sys.path.insert(0,str(r/'payload'));import window_protocol as p;from launch_contract import validate
commands=[json.loads(f.read_text()) for f in sorted((r/'commands'/B['job']).glob('*.command.json'))]
assert commands==EXPECTED
for d in commands:p.command(d,B)
assert [d['op'] for d in commands]==['test','test','stop']
assert [d['revision'] for d in commands[:2]]==['AS','AT'] and all(d['suite']=='formal' for d in commands[:2])
for d in commands[:2]:assert p.revision(r/'revisions',d['revision'])[1]==d['digest']
script=subprocess.check_output(['scontrol','write','batch_script',B['job'],'-'],text=True,timeout=15)
entry=validate(script,ROOT);entry.update(soft_seconds=7140,submitted_script_sha256=hashlib.sha256(script.encode()).hexdigest(),excluded_failed_node='ACD1-56')
tree=ast.parse((r/'payload/window_controller.py').read_text())
expected=ast.parse("self.deadline=datetime.fromisoformat(f['StartTime']).timestamp()+7140").body[0]
assert any(isinstance(n,ast.Assign) and ast.dump(n,include_attributes=False)==ast.dump(expected,include_attributes=False) for n in ast.walk(tree))
print(json.dumps(dict(binding=B,commands=commands,actual_sbatch_entry=entry,submitted_script=script,verified=True,epoch=time.time())))
''',45)
script=x.pop('submitted_script');(h/('submitted-'+b['job']+'.sbatch')).write_text(script,encoding='utf-8',newline='\n');(h/'queued-command-proof.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
