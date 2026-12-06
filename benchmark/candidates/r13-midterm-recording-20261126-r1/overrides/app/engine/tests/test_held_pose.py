"""Actual pose ownership policy with explicit CPU worker/model fixtures."""
import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest

from engine import avatar_actions as actions, held_pose
from server.llm.control import ReplyControl, resolve_act
from test_avatar_actions import Live


def live_turn():
    live=Live();live._rewind_generation=1;live.turn_seq=2;live.sr=24000
    live.turn=SimpleNamespace(ended=False,aborted=False,offset_sec=5.0,real_end_sec=5.0,fed_sec=0.0)
    return live


def status(live, remaining=16, command='101'):
    return dict(command_id=command,state_run=live.run_id,phase=0,terminal=False,
                frame_budget=dict(kind='phase',remaining=remaining,requested=128,unit=16,overshoot=0))


@pytest.mark.parametrize('fragment',[1,3,17,999])
def test_model_selects_held_pose_without_spoken_metadata(fragment):
    ctrl=ReplyControl(user_text='fixture meaning is not interpreted by the parser')
    raw='[emo=calm act=think_speaking]\n第一句。第二句。第三句。'
    spoken=''.join(ctrl.feed(raw[i:i+fragment]) for i in range(0,len(raw),fragment))+ctrl.flush()
    assert ctrl.act=='think_speaking' and spoken.strip()=='第一句。第二句。第三句。'
    assert resolve_act('none','请托着下巴讲话')=='none'
    assert actions.GESTURES['think'].seconds==1.6


def test_lease_fits_unchanged_worker_protocol(monkeypatch):
    from liveact_experiments.stream_prompt_hold import validate_phases
    live=live_turn();monkeypatch.setenv('DH_ACTION_RELEASE_STAGES','1')
    phases=actions.plan_phases(live,actions.GESTURES['think_speaking'])
    assert len(phases)==2 and phases[0]['stages']==8 and phases[1]['stages']==1
    assert validate_phases(phases)==phases
    assert 'under the chin' in phases[0]['prompt'] and 'briefly' not in phases[0]['prompt']


@pytest.mark.parametrize('field,value',[('ended',True),('aborted',True)])
def test_no_owner_for_completed_or_aborted_turn(field,value):
    live=live_turn();setattr(live.turn,field,value);assert held_pose.bind(live,0) is None


def test_tts_end_does_not_release_before_final_source_picture():
    live=live_turn();owner=held_pose.bind(live,0)
    live.turn.ended=True;live.turn.fed_sec=14.08;live.turn.real_end_sec=19.08
    live.video_frames=180
    assert held_pose.decide(live,owner,status(live),'101',1)==('renew','owned_turn_still_pending')
    live.video_frames=381
    assert held_pose.decide(live,owner,status(live),'101',2)[0]=='renew'
    live.video_frames=382
    assert held_pose.decide(live,owner,status(live),'101',3)==('release','natural_source_end')


@pytest.mark.parametrize('end',[None,float('nan'),0,5.01,'unknown',True])
def test_unknown_or_short_endpoint_cannot_claim_natural_release(end):
    live=live_turn();owner=held_pose.bind(live,0)
    live.turn.ended=True;live.turn.fed_sec=10;live.turn.real_end_sec=end
    live.video_frames=500
    assert held_pose.decide(live,owner,status(live),'101',1)[1]!='natural_source_end'


@pytest.mark.parametrize('field,value',[('fps',None),('fps',float('nan')),('video_frames',99),('video_frames',None),('STEADY_CHUNK_SEC',0)])
def test_invalid_source_progress_does_not_renew(field,value):
    live=live_turn();owner=held_pose.bind(live,0);setattr(live,field,value)
    assert held_pose.decide(live,owner,status(live),'101',1)[0]=='release'


@pytest.mark.parametrize('field,value',[('sid','other'),('run_id','other'),('_rewind_generation',2),('alive',False),('_closed',True)])
def test_foreign_identity_or_generation_never_mutates_new_plan(field,value):
    live=live_turn();owner=held_pose.bind(live,0);s=status(live);setattr(live,field,value)
    assert held_pose.decide(live,owner,s,'101',1)[0]=='abandon'


@pytest.mark.parametrize('change',['turn','abort','sequence'])
def test_owned_replacement_or_abort_requests_bounded_release(change):
    live=live_turn();owner=held_pose.bind(live,0)
    if change=='turn':live.turn=copy.copy(live.turn)
    elif change=='abort':live.turn.aborted=True
    else:live.turn_seq+=1
    assert held_pose.decide(live,owner,status(live),'101',1)[0]=='release'


@pytest.mark.parametrize('change',['foreign','newer','skip','invalid','overshoot','terminal'])
def test_status_cannot_renew_without_current_phase_proof(change):
    live=live_turn();owner=held_pose.bind(live,0);s=status(live)
    if change=='foreign':s['state_run']='foreign'
    elif change=='newer':s['command_id']='102'
    elif change=='skip':s['frame_budget']['kind']='skip'
    elif change=='invalid':s['frame_budget']['remaining']=-1
    elif change=='overshoot':s['frame_budget']['overshoot']=1
    else:s['terminal']=True
    assert held_pose.decide(live,owner,s,'101',1)[0]!='renew'


def test_wall_and_source_limits_are_finite():
    live=live_turn();owner=held_pose.bind(live,0)
    assert held_pose.decide(live,owner,status(live),'101',60)==('release','wall_safety_limit')
    live.video_frames=1400
    assert held_pose.decide(live,owner,status(live),'101',1)==('release','source_safety_limit')


@pytest.mark.asyncio
async def test_first_begin_flush_defers_until_actual_new_turn_exists(monkeypatch):
    live=Live();live._dh_pending_gesture=actions.GESTURES['think_speaking'];live._pending_action=live._dh_pending_gesture.prompt
    submit=AsyncMock();monkeypatch.setattr(actions,'submit_plan',submit)
    await live._flush_pending_action();submit.assert_not_awaited()
    assert live._pending_action and not actions.dispatched(live)


@pytest.mark.asyncio
async def test_actual_observer_renews_then_releases_same_owner(monkeypatch):
    live=live_turn();plans=[];observations=0
    async def submit(client,run,phases,after,skip,command,*,chin_side=None):
        plans.append(dict(command=command,phases=copy.deepcopy(phases),after=after,skip=skip,side=chin_side))
        return dict(plan_version=1,command_id=command)
    async def read(client,run):
        nonlocal observations
        observations+=1
        if len(plans)>=3:
            return dict(command_id=plans[-1]['command'],state_run=run,terminal=True,end_index=live.video_frames)
        if len(plans)==2:
            live.turn.ended=True;live.turn.fed_sec=14.08;live.turn.real_end_sec=19.08;live.video_frames=382
        return status(live,16,plans[-1]['command'])
    monkeypatch.setattr(actions,'submit_plan',submit);monkeypatch.setattr(actions,'read_plan',read)
    live._dh_pending_gesture=actions.GESTURES['think_speaking'];live._pending_action=live._dh_pending_gesture.prompt
    try:
        await live._flush_pending_action(skip=1)
        await asyncio.wait_for(live._dh_gesture_task,2)
        assert len(plans)==3 and plans[0]['skip']==1 and plans[1]['skip']==0
        assert [x['side'] for x in plans] == ['right','right',None]
        assert plans[0]['phases'][1] == plans[1]['phases'][1] and len(plans[2]['phases'])==1
        assert plans[0]['phases'][0]['prompt'] != plans[1]['phases'][0]['prompt']
        assert plans[1]['phases'][0]['prompt'].endswith(actions.GESTURES['think_speaking'].sustained_prompt)
        assert all(int(b['command'])>int(a['command']) for a,b in zip(plans,plans[1:]))
        assert live._dh_held_pose_result['reason']=='natural_source_end'
        assert not actions.busy(live)
        assert live.send_json.await_count==2
    finally:actions.clear(live);await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault',['interrupt','rewind_during_renewal','session_during_read','renewal_failure','ack_failure'])
async def test_actual_observer_preserves_boundaries_during_inflight_io(monkeypatch,fault):
    live=live_turn();plans=[];reads=0
    async def submit(client,run,phases,after,skip,command,*,chin_side=None):
        plans.append(copy.deepcopy(dict(command=command,phases=phases,chin_side=chin_side)))
        if len(plans)==2:
            if fault=='rewind_during_renewal':live._rewind_generation+=1
            if fault=='renewal_failure':raise RuntimeError('explicit CPU transport failure')
        return dict(plan_version=1,command_id=command)
    async def read(client,run):
        nonlocal reads
        reads+=1
        if reads==1:
            if fault=='interrupt':
                actions.request_release(live);live._rewind_generation+=1
            if fault=='session_during_read':live.sid='replacement-session'
        if len(plans)>=2 and fault in ('interrupt','ack_failure'):
            return dict(command_id=plans[-1]['command'],state_run=run,terminal=True,end_index=live.video_frames)
        return status(live,16,plans[-1]['command'])
    monkeypatch.setattr(actions,'submit_plan',submit);monkeypatch.setattr(actions,'read_plan',read)
    if fault=='ack_failure':live.send_json.side_effect=RuntimeError('closed CPU diagnostic socket')
    live._dh_pending_gesture=actions.GESTURES['think_speaking'];live._pending_action=live._dh_pending_gesture.prompt
    try:
        await live._flush_pending_action()
        await asyncio.wait_for(live._dh_gesture_task,2)
        assert len(plans)==(1 if fault=='session_during_read' else 2)
        if fault=='interrupt':
            assert len(plans[-1]['phases'])==1
            assert live._dh_held_pose_result['reason']=='interrupted'
        if fault=='rewind_during_renewal':
            assert live.send_json.await_count==1
            assert live._dh_held_pose_result['reason']=='identity_changed_during_renewal'
        if fault=='renewal_failure':assert live._dh_held_pose_result['accepted'] is False
        assert not actions.busy(live)
        live.client.set_prompt.assert_not_awaited()
    finally:actions.clear(live);await asyncio.sleep(0)
