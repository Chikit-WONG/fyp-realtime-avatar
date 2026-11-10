"""Actual Flask endpoint and extracted owner publication, CPU-only."""
import ast,copy,hashlib,json,sys,threading
from pathlib import Path
from types import SimpleNamespace as N
import pytest
sys.path.insert(0,'/opt/liveact/tests')
from test_chunk_schedule_api import service,run_payload
from liveact_experiments import web_api as api_module
ACTIVE=hasattr(api_module.ExperimentApi,'begin_prompt_state')

def state(n=1,terminal=False):
 return dict(command_id='1793827298678846168',terminal=terminal,stage_index=n,
             first_index=5793+n*8,end_index=5801+n*8,phase=0,
             frame_budget=dict(requested=32,emitted=n*8),relocation_version=1)

def create(service):
 cl,api,_,_=service
 res=cl.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4]));assert res.status_code==202,res.get_json()
 run=res.get_json()['run_id'];rec=api.runs.require(run);rec.status='running'
 return cl,api,run,rec

def test_legacy_corrupt_state_still_409_not_completion(service):
 cl,api,run,rec=create(service)
 (rec.directory/'stream_prompt_state.json').write_text('{')
 res=cl.get(f'/api/runs/{run}/prompt-plan');assert res.status_code==409
 assert 'error' in res.get_json()

def test_legacy_valid_file_unchanged(service):
 cl,api,run,rec=create(service);s=state()
 (rec.directory/'stream_prompt_state.json').write_text(json.dumps(s))
 res=cl.get(f'/api/runs/{run}/prompt-plan');assert res.status_code==200
 assert res.get_json()['command_id']==s['command_id'] and 'state_transport' not in res.get_json()

@pytest.mark.skipif(not ACTIVE,reason='AP owner-memory candidate only')
@pytest.mark.parametrize('fault',['invalid_json','read_oserror','deleted'])
def test_exact_http_snapshot_survives_disk_read_fault_without_false_terminal(service,monkeypatch,fault):
 cl,api,run,rec=create(service);p=rec.directory/'stream_prompt_state.json';p.write_text(json.dumps(state()))
 api.begin_prompt_state(run);api.publish_prompt_state(run,state())
 if fault=='invalid_json':p.write_text('{')
 elif fault=='deleted':p.unlink()
 else:
  original=Path.read_text
  def broken(path,*a,**kw):
   if path==p:raise OSError(116,'injected stale file handle')
   return original(path,*a,**kw)
  monkeypatch.setattr(Path,'read_text',broken)
 result=cl.get(f'/api/runs/{run}/prompt-plan');assert result.status_code==200
 got=result.get_json();assert got['state_transport']=='owner-memory-v1' and got['state_run']==run
 assert got['terminal'] is False and got['end_index']==5809 and got['state_sequence']==1
 api.publish_prompt_state(run,state(2,True));got=cl.get(f'/api/runs/{run}/prompt-plan').get_json()
 assert got['terminal'] is True and got['end_index']==5817 and got['state_sequence']==2

@pytest.mark.skipif(not ACTIVE,reason='AP only')
def test_actual_demo_publisher_updates_exact_bound_api_snapshot(service):
 cl,api,run,rec=create(service);api.begin_prompt_state(run)
 tree=ast.parse(Path('/opt/liveact/demo.py').read_text())
 fn=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='_publish_prompt_state')
 h=N(command_id='1793827298678846168',terminal=False,terminal_end_index=None,phase_index=0,
     current='lower hand',lock='',identity='',relocation_status='',stages_left=1,skip_left=0,
     _fyp_frame_budget=N(kind='phase',requested_frames=32,emitted_frames=8,remaining_frames=24,overshoot_frames=0,unit_frames=16))
 ns=dict(Path=Path,json=json,hashlib=hashlib,experiment_api=api,run_id=run,
         stream_prompt_path=str(rec.directory/'stream_prompt.txt'),prompt_hold=h)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual-demo-publisher','exec'),ns)
 stage=N(latent_count=2,output_frames=N(start=5793,end=5801))
 ns['_publish_prompt_state'](h,stage,707,'hold',False)
 got=cl.get(f'/api/runs/{run}/prompt-plan').get_json()
 assert got['command_id']==h.command_id and got['first_index']==5793 and got['frame_budget']['emitted']==8
 assert json.loads((rec.directory/'stream_prompt_state.json').read_text())['frame_budget']==got['frame_budget']
 ns['_publish_prompt_state'](h,stage,707,'hold',False)
 assert cl.get(f'/api/runs/{run}/prompt-plan').get_json()['state_sequence']==1
 h.terminal=True;h.phase_index=1;h._fyp_frame_budget=None;stage.output_frames=N(start=5833,end=5841)
 ns['_publish_prompt_state'](h,stage,710,'terminal',True)
 got=cl.get(f'/api/runs/{run}/prompt-plan').get_json()
 assert got['terminal'] and got['end_index']==5841 and got['state_sequence']==2

@pytest.mark.skipif(not ACTIVE,reason='AP only')
def test_record_thread_and_mutability_guards(service):
 cl,api,run,rec=create(service);api.begin_prompt_state(run);original=state();api.publish_prompt_state(run,original)
 original['frame_budget']['emitted']=999
 p=rec._fyp_prompt_state; got=p.read(run);got['frame_budget']['emitted']=222
 assert p.read(run)['frame_budget']['emitted']==8
 errors=[]
 def foreign():
  try:api.publish_prompt_state(run,state(2))
  except RuntimeError as e:errors.append(str(e))
 t=threading.Thread(target=foreign);t.start();t.join(2);assert not t.is_alive() and len(errors)==1
 assert p.read(run)['state_sequence']==1
 with pytest.raises(RuntimeError):p.read('other-run')
 with pytest.raises(RuntimeError):p.publish('other-run',state())
 with pytest.raises(RuntimeError):api.begin_prompt_state(run)
 with pytest.raises(KeyError):api.publish_prompt_state('missing',state())
 assert cl.get('/api/runs/missing/prompt-plan').status_code==404
 rec.status='failed';assert cl.get(f'/api/runs/{run}/prompt-plan').status_code==409

@pytest.mark.skipif(not ACTIVE,reason='AP only')
@pytest.mark.parametrize('fault',['empty','numeric','unicode','long','missing_terminal','bool_index','negative','reversed','nan','oversize','not_object'])
def test_invalid_publication_never_replaces_valid_state(service,fault):
 _,api,run,rec=create(service);api.begin_prompt_state(run);api.publish_prompt_state(run,state());s=state(2)
 if fault=='empty':s['command_id']=''
 elif fault=='numeric':s['command_id']=123
 elif fault=='unicode':s['command_id']='١٠٠'
 elif fault=='long':s['command_id']='9'*25
 elif fault=='missing_terminal':s.pop('terminal')
 elif fault=='bool_index':s['first_index']=True
 elif fault=='negative':s['stage_index']=-1
 elif fault=='reversed':s['end_index']=0
 elif fault=='nan':s['extra']=float('nan')
 elif fault=='oversize':s['extra']='x'*8192
 elif fault=='not_object':s=[]
 with pytest.raises(ValueError):api.publish_prompt_state(run,s)
 assert rec._fyp_prompt_state.read(run)['state_sequence']==1

@pytest.mark.skipif(not ACTIVE,reason='AP only')
def test_concurrent_readers_never_mix_owner_snapshots(service):
 _,api,run,rec=create(service);api.begin_prompt_state(run);api.publish_prompt_state(run,state())
 stop=threading.Event();errors=[];counts=[0,0]
 def reader(i):
  while not stop.is_set():
   s=rec._fyp_prompt_state.read(run);counts[i]+=1
   if s['end_index']-s['first_index']!=8 or s['frame_budget']['emitted']!=s['stage_index']*8:errors.append(s)
 threads=[threading.Thread(target=reader,args=(i,)) for i in range(2)]
 for t in threads:t.start()
 try:
  for n in range(2,202):api.publish_prompt_state(run,state(n))
 finally:
  stop.set()
  for t in threads:t.join(2)
 assert not errors and all(counts) and all(not t.is_alive() for t in threads)
 assert rec._fyp_prompt_state.read(run)['state_sequence']==201
