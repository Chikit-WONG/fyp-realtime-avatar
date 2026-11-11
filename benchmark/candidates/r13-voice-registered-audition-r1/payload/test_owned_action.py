"""Owned gesture transfer: real Flask negotiation, unchanged prefix and finite guards."""
import sys,json,threading,time,copy
from pathlib import Path
sys.path.insert(0,'/opt/liveact/tests')
import pytest
from test_chunk_schedule_api import service
from test_gesture_history import prepare
from liveact_experiments import playback_rewind as r
from liveact_experiments.stream_prompt_hold import StreamPromptHold
D=dict(version=1,command_id='100',release_id='101')
def hold():
 h=StreamPromptHold();h.set_spec('raise hand',2,'listen',phases=[dict(prompt='raise hand',stages=2),dict(prompt='lower hand',stages=1)],command_id='100');return h
@pytest.mark.parametrize('fault',['version','boolversion','old','new','equal','extra','missing','unicode','long','notdict'])
def test_descriptor_rejects_unbound_protocol(fault):
 d=dict(D)
 if fault=='version':d['version']=2
 if fault=='boolversion':d['version']=True
 if fault=='old':d['command_id']='x'
 if fault=='new':d['release_id']=101
 if fault=='equal':d['release_id']='100'
 if fault=='extra':d['force']=True
 if fault=='missing':del d['version']
 if fault=='unicode':d['command_id']='١٠٠'
 if fault=='long':d['release_id']='1'*25
 if fault=='notdict':d=[]
 with pytest.raises(ValueError):r.owned_action_descriptor(d)
@pytest.mark.parametrize('phase',['main','descent','quiet','pending'])
def test_release_uses_historical_pose_and_is_bounded(phase):
 current=hold();saved=hold();meta=dict(eligible=False,prompt_hold=saved)
 if phase=='descent':saved.phases.clear();saved.current='already lowering';saved.phase_index=1;saved.stages_left=0
 if phase=='quiet':meta['eligible']=True;saved=StreamPromptHold();saved.current='listen';meta['prompt_hold']=saved
 if phase=='pending':saved.pending=('raise',2,'listen');saved.skip_left=1
 before=copy.deepcopy(saved.__dict__);spec=r.owned_release_plan(current,meta,D,'listen')
 assert spec['command_id']=='101' and spec['stages']==2 and spec['skip']==0 and len(spec['phases'])==1
 text=spec['prompt'];assert ('lower hand' in text if phase=='main' else 'already lowering' in text if phase=='descent' else text.startswith('listen'))
 assert saved.__dict__==before
 selected,_=saved.preview(spec)
 for _ in range(4):selected.advance()
 assert selected.terminal and selected.current=='listen' and selected.stages_left is None
@pytest.mark.parametrize('fault',['current_owner','current_lock','current_identity','current_reference','history_owner','history_lock','history_identity','history_reference','release_long','no_release','terminal_long'])
def test_release_rejects_scene_new_owner_and_unknown_phase(fault):
 current=hold();saved=hold();meta=dict(eligible=False,prompt_hold=saved);listen='listen'
 if fault=='current_owner':current.command_id='102'
 if fault.startswith('current_') and fault!='current_owner':setattr(current,fault.split('_')[1],'scene')
 if fault=='history_owner':saved.command_id='99'
 if fault.startswith('history_') and fault!='history_owner':setattr(saved,fault.split('_')[1],'scene')
 if fault=='release_long':saved.phases[-1]['stages']=16
 if fault=='no_release':saved.phases.clear()
 if fault=='terminal_long':listen='x'*4097
 with pytest.raises(ValueError):r.owned_release_plan(current,meta,D,listen)
def setup(service,monkeypatch):
 client,api,run,pcm,c,body=prepare(service,monkeypatch)
 c.main.entries[11].metadata.update(prompt_hold=hold())
 spec=dict(prompt='raise',phases=[dict(prompt='raise',stages=2),dict(prompt='lower',stages=1)],after='listen',command_id='100')
 (api.runs.require(run).directory/'stream_prompt.txt').write_text(json.dumps(spec))
 body['owned_action']=dict(D)
 return client,api,run,pcm,c,body
@pytest.mark.parametrize('fault',['new_file','scene_file','no_history','mismatch_commit'])
def test_real_api_rejects_changed_ownership_without_pcm_write(service,monkeypatch,fault):
 cl,api,run,pcm,c,b=setup(service,monkeypatch);before=pcm.read_bytes();prefix=f'/api/runs/{run}/audio/rewind'
 o=cl.post(prefix+'/prepare',json=b);assert o.status_code==200,o.get_json();o=o.get_json()
 f=api.runs.require(run).directory/'stream_prompt.txt';spec=json.loads(f.read_text())
 if fault=='new_file':spec['command_id']='102';f.write_text(json.dumps(spec))
 if fault=='scene_file':spec['lock']='generated';f.write_text(json.dumps(spec))
 commit=dict(token=o['token'],played_frame=21,prompt='listen',mode='interrupt',interrupt_restart=True,gesture_history=fault!='no_history',owned_action=dict(D))
 if fault=='mismatch_commit':commit['owned_action']['release_id']='103'
 response=cl.post(prefix+'/commit',json=commit)
 assert response.status_code==409 and c.pending is None and pcm.read_bytes()==before

def test_real_api_waits_for_owner_and_matches_descriptor(service,monkeypatch):
 cl,api,run,pcm,c,b=setup(service,monkeypatch);before=pcm.read_bytes();prefix=f'/api/runs/{run}/audio/rewind'
 response=cl.post(prefix+'/prepare',json=b);assert response.status_code==200,response.get_json();o=response.get_json();assert o['owned_action']==D
 out=[]
 def send():
  with cl.application.test_client() as other:out.append(other.post(prefix+'/commit',json=dict(token=o['token'],played_frame=21,prompt='listen',mode='interrupt',interrupt_restart=True,gesture_history=True,owned_action=D)))
 thread=threading.Thread(target=send);thread.start();deadline=time.monotonic()+2
 while c.pending is None and time.monotonic()<deadline:time.sleep(.005)
 job=c.take()
 try:
  assert job is not None and job.owned_action==D and not out and pcm.read_bytes()==before
 finally:
  if job:c.complete(job,dict(accepted=True,owned_action=dict(D,release_stages=2)))
  thread.join(3)
 assert not thread.is_alive() and out[0].status_code==200

def test_owner_and_scene_validation_precedes_any_restore():
 s=Path('/opt/liveact/demo.py').read_text();s=s[s.index('            def apply_playback_rewind(job):'):s.index('            for stage_index in stage_indices:')]
 assert s.index('rewind_impl.owned_release_plan(')<s.index('self.stream_step0.rewind_async(')
 for marker in ["finite prompt now owns boundary","scene changed after rewind reservation","rewind_impl.owned_action_file(","partial model rewind"]:assert marker in s
