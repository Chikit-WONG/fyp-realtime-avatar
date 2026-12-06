"""Streaming ASR replay through gateway ownership and the real worker prompt file."""
import asyncio
import copy
import json
import threading
import time
from types import MethodType, SimpleNamespace as NS
from unittest.mock import AsyncMock
import pytest

from engine import avatar_actions, hand_instruction as hand, held_pose, playback_rewind as gateway
from liveact_experiments import playback_rewind as worker
from liveact_experiments.stream_prompt_hold import StreamPromptHold, write_prompt_command
from server.session import Session, TurnMetrics


@pytest.mark.parametrize("text", ["等一下","把手","把手放","等一下不要把手放下来","你为什么把手放下来",
    "假如我说把手放下来","她说“把手放下来”","听到把手放下来再动","wait a moment","please put your hand",
    "do not lower your hand","he said put your hand down","wait, look at me"])
def test_word_fragments_narration_and_negation_keep_the_hand(text):
    assert not hand.lowering_request(text)


@pytest.mark.parametrize("text", ["等一下，把手放下来，停止说话。","请把右手轻轻放下来",
    "放下你的手","Please put your hand down.","wait, lower your right hand","कृपया हाथ नीचे रखो"])
def test_completed_direction(text):
    assert hand.lowering_request(text,held_side="right")


@pytest.mark.parametrize("text", ["把左手放下来","lower your left hand","बायाँ हाथ नीचे रखो"])
def test_other_hand_is_not_implicitly_reassigned(text):
    assert not hand.lowering_request(text,held_side="right")


@pytest.mark.parametrize("words,asked", [
    ("等一下，把手放下来。只用一句话推荐一种早餐。", True),
    ("等一下把手放下来只用一句话推荐一种早餐", True),
    ("等一下只用一句话讲讲什么叫把手放下来", False),
    ("不要把手放下来。只用一句话推荐早餐。", False),
])
def test_complete_lowering_instruction_before_a_new_question(words, asked):
    assert hand.lowering_request(words, held_side="right") is asked


def fixture():
    turn=NS(ended=False,aborted=False)
    live=NS(sid="s",run_id="run",alive=True,_closed=False,_rewind_generation=2,turn_seq=1,
            turn=turn,video_frames=110,fps=20,STEADY_CHUNK_SEC=.8,sr=24000,
            _pending_action="",finish=AsyncMock())
    state=(("s","run"),240,time.monotonic()+12)
    live._dh_gesture=live._dh_gesture_dispatched=state
    avatar_actions._hold_release(live,state)
    live._dh_gesture_task=asyncio.create_task(asyncio.Event().wait())
    live._dh_gesture_lock=asyncio.Lock()
    live._dh_chin_owner=(state,held_pose.bind(live),"right")
    live._dh_chin_command="100"
    session=NS(sid="s",_avatar_live=live,_turn_seq=1,metrics=TurnMetrics(turn_seq=1),_closed=False)
    session._owns_live=MethodType(Session._owns_live,session)
    session._observe_hand_transcript=MethodType(hand.observe,session)
    return session,live,state


@pytest.mark.asyncio
@pytest.mark.parametrize("final_only,split_turn",[(False,False),(True,False),(True,True)])
async def test_cut_audio_at_wait_but_descend_only_on_recognized_instruction(monkeypatch,tmp_path,final_only,split_turn):
    monkeypatch.setenv("DH_GESTURE_REWIND_HISTORY","1")
    # Native browser presentation is covered by the endpoint suite; this case
    # uses a CPU frame cursor and a local file-backed worker transport.
    monkeypatch.setenv("DH_OWNED_RELEASE_PRESENTED","0")
    session,live,old=fixture()
    lock=threading.Lock();clock=StreamPromptHold()
    phases=avatar_actions.plan_phases(live,avatar_actions.GESTURES["think_speaking"])
    seed=dict(prompt=phases[0]["prompt"],stages=8,phases=phases,after="quiet",skip=0,command_id="100",chin_side="right")
    write_prompt_command(tmp_path,seed,lock)
    clock,_=worker.preview_frame_budget(clock,8,seed)
    path=tmp_path/"stream_prompt.txt"
    status=dict(command_id="100",phase=0,state_run=live.run_id,terminal=False)
    posts=[]
    async def post(url,*,json,timeout):
        assert url=="http://worker/api/runs/run/prompt"
        result=write_prompt_command(tmp_path,json,lock)
        posts.append(dict(json))
        return NS(status_code=200,json=lambda:result,raise_for_status=lambda:None)
    live.client=NS(base_url="http://worker",client=NS(post=post))
    async def read(client,run):return dict(status)
    monkeypatch.setattr(avatar_actions,"read_plan",read)
    async def commit_at_fixture_boundary(h,*,restart,owned):
        nonlocal clock
        assert h is live and restart and owned[0] is old
        descriptor=owned[1]
        worker.owned_action_file(tmp_path,descriptor)
        release=worker.owned_release_plan(clock,dict(prompt_hold=copy.deepcopy(clock)),descriptor,"quiet")
        assert release["hold_for_instruction"] and release["stages"]==12
        path.write_text(json.dumps(release),encoding="utf8")
        live._rewind_generation+=1
        clock,_=worker.preview_frame_budget(clock,8,release)
        status.update(command_id=clock.command_id)
        await gateway.adopt_owned_release(live,old,descriptor,hold_stages=release["stages"])
        return True
    monkeypatch.setattr(gateway,"_try_interrupt",commit_at_fixture_boundary)
    hand.arm(session)
    wait=live._dh_hand_wait
    assert wait.input_seq==2 and hand.old_owner(live,old) is wait
    live.turn.aborted=True
    assert avatar_actions.prepare_interrupt(live)
    assert not getattr(live,"_dh_action_release_requested",None)
    first_metrics=session.metrics
    session._turn_seq=2;session.metrics=TurnMetrics(turn_seq=2)
    try:
        assert await gateway.try_interrupt(live,restart=True)
        for text in ("等一下","等一下","等一下","等一下把手"):
            Session._heard_transcript(session,session.metrics,text)
        Session._heard_transcript(session,first_metrics,"把手放下来",final=True)
        assert not wait.confirmed
        await asyncio.sleep(.13)
        assert not posts and clock.phase_index==0
        if split_turn:
            Session._heard_transcript(session,session.metrics,"等一下。",final=True)
            assert wait.wait_only_final and not wait.confirmed
            session._turn_seq += 1
            session.metrics = TurnMetrics(turn_seq=session._turn_seq)
        Session._heard_transcript(session,session.metrics,"把手放下来",final=final_only)
        if not final_only:
            assert not wait.confirmed
            Session._heard_transcript(session,session.metrics,"等一下把手放下来")
        assert wait.confirmed
        for _ in range(30):
            if posts:break
            await asyncio.sleep(.02)
        assert posts==[{"finish_held":clock.command_id}]
        clock,event=worker.preview_frame_budget(clock,16,json.loads(path.read_text()))
        assert event=="phase" and clock.phase_index==1
        clock,_=worker.preview_frame_budget(clock,16)
        clock,_=worker.preview_frame_budget(clock,8)
        assert clock.terminal and clock.current=="quiet"
        status.update(terminal=True,phase=2,end_index=112)
        live.video_frames=112
        await asyncio.wait_for(live._dh_gesture_task,1)
        assert live._dh_hand_wait is None and not live._dh_release_hold
        live.finish.assert_not_awaited()
    finally:
        avatar_actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_replacement_while_worker_read_is_pending_keeps_replacement(monkeypatch):
    monkeypatch.setenv("DH_OWNED_RELEASE_PRESENTED","0")
    session, live, old = fixture()
    entered, allow = asyncio.Event(), asyncio.Event()
    async def read(client, run):
        entered.set()
        await allow.wait()
        return {"command_id":"101","terminal":True,"end_index":111}
    live.client = NS()
    monkeypatch.setattr(avatar_actions,"read_plan",read)
    await gateway.adopt_owned_release(live, old, {"version":1,"command_id":"100","release_id":"101"})
    observer = live._dh_gesture_task
    try:
        await asyncio.wait_for(entered.wait(),1)
        newer = (("s","run"),310,time.monotonic()+12)
        live._dh_gesture = live._dh_gesture_dispatched = newer
        avatar_actions._hold_release(live,newer)
        allow.set()
        await asyncio.wait_for(observer,1)
        assert live._dh_gesture is newer and live._dh_release_owner is newer
        live.finish.assert_not_awaited()
    finally:
        allow.set()
        avatar_actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed",["session","run","generation","turn_sequence","expired","metrics","closed"])
async def test_stale_or_missing_instruction_keeps_new_generation_untouched(changed):
    session,live,state=fixture()
    try:
        hand.arm(session);w=live._dh_hand_wait
        session._turn_seq=2;session.metrics=TurnMetrics(turn_seq=2);metrics=session.metrics
        if changed=="session":session.sid="other"
        if changed=="run":live.run_id="other"
        if changed=="generation":live._rewind_generation+=1
        if changed=="turn_sequence":session._turn_seq+=1
        if changed=="expired":w.expires=time.monotonic()-1
        if changed=="metrics":metrics=TurnMetrics(turn_seq=2)
        if changed=="closed":session._closed=True
        Session._heard_transcript(session,metrics,"把手放下来",final=True)
        assert not w.confirmed
    finally:
        avatar_actions.clear(live);await asyncio.sleep(0)
