"""Use actual worker prompt/rollback code and tiny CPU K/V tensors."""
import copy
import json
import threading
from types import SimpleNamespace

import pytest
import torch

from liveact_experiments import playback_rewind as rewind
from liveact_experiments.chunk_plan import HalfOpenRange
from liveact_experiments.stream_prompt_hold import StreamPromptHold, write_prompt_command


def source_hold(side):
    hold = StreamPromptHold()
    hold.set_spec("reach once", 8, "listen", command_id="40", chin_side=side,
                  phases=[dict(prompt="fixed contact", stages=8), dict(prompt="lower smoothly", stages=2)])
    return hold


@pytest.mark.parametrize("side", ["right", "left"])
def test_same_side_until_instruction_then_one_descent_at_unreserved_frame(tmp_path, side):
    lock = threading.Lock()
    old = source_hold(side)
    desc = dict(version=2, chin_side=side, command_id="40", release_id="41")
    write_prompt_command(tmp_path, dict(prompt="fixed contact", command_id="40", chin_side=side,
            after="listen", phases=[dict(prompt="fixed contact", stages=8),dict(prompt="lower", stages=2)]), lock)
    assert rewind.owned_action_file(tmp_path, desc)["chin_side"] == side
    new = rewind.owned_release_plan(old,dict(prompt_hold=copy.deepcopy(old)),desc,"listen")
    assert new["hold_for_instruction"] and new["chin_side"] == side
    assert f"same {side} fingertips" in new["phases"][0]["prompt"]
    assert new["phases"][1]["prompt"].startswith("lower smoothly")
    path=tmp_path/"stream_prompt.txt"
    path.write_text(json.dumps(new))
    state, _ = rewind.preview_frame_budget(old, 8, new)
    for _ in range(5):
        state, _ = rewind.preview_frame_budget(state,8)
        assert state.command_id=="41" and state.phase_index==0 and not state.terminal
    # Stage already reserved before the instruction keeps its original context.
    reserved,_=rewind.preview_frame_budget(state,8)
    assert write_prompt_command(tmp_path, {"finish_held":"41"}, lock)["finish_held"]=="41"
    raw=path.read_bytes()
    write_prompt_command(tmp_path, {"finish_held":"41"}, lock)
    assert path.read_bytes()==raw
    assert reserved.phase_index==state.phase_index==0
    released,event=rewind.preview_frame_budget(reserved,8,json.loads(raw))
    assert event=="phase" and released.phase_index==1
    assert released._fyp_frame_budget.remaining_frames==24 and reserved.phase_index==0
    for _ in range(3):
        released,_=rewind.preview_frame_budget(released,8,json.loads(raw))
        assert released.phase_index==1
    released,event=rewind.preview_frame_budget(released,8)
    assert released.terminal and event=="revert" and released.current=="listen"
    final,_=rewind.preview_frame_budget(released,8,json.loads(raw))
    assert final.terminal and final.current=="listen"


def test_partly_generated_descent_does_not_override_the_visible_cut():
    displayed=source_hold("right")
    ahead=copy.deepcopy(displayed)
    ahead.stages_left=0
    ahead.advance()
    assert ahead.phase_index==1 and displayed.phase_index==0
    desc=dict(version=2,chin_side="right",command_id="40",release_id="41")
    planned=rewind.owned_release_plan(ahead,dict(prompt_hold=displayed),desc,"quiet")
    assert planned["hold_for_instruction"] and planned["stages"]==12


def test_wait_without_instruction_expires_and_never_repeats_reach():
    h=source_hold("left")
    p=rewind.owned_release_plan(h,dict(prompt_hold=h),dict(version=2,chin_side="left",command_id="40",release_id="41"),"quiet")
    state,_=rewind.preview_frame_budget(h,16,p)
    phases=[state.phase_index]
    for _ in range(14):
        state,_=rewind.preview_frame_budget(state,16)
        phases.append(state.phase_index)
    assert phases==[0]*12+[1]*2+[2] and state.terminal and state.current=="quiet"


@pytest.mark.parametrize("kind", ["before","descending","v1"])
def test_previous_quiet_or_completed_approach_is_not_raised_again(kind):
    h=source_hold("right")
    old=copy.deepcopy(h)
    if kind=="descending":
        old.stages_left=0
        old.advance()
    meta=dict(prompt_hold=old,eligible=kind=="before")
    d=dict(version=1 if kind=="v1" else 2,command_id="40",release_id="45")
    if kind!="v1":d["chin_side"]="right"
    p=rewind.owned_release_plan(h,meta,d,"listen")
    assert "hold_for_instruction" not in p and len(p["phases"])==1 and p["stages"]==2


def test_stale_wrong_side_or_unrelated_plan_cannot_be_shortened(tmp_path):
    h=source_hold("left")
    d=dict(version=2,chin_side="right",command_id="40",release_id="45")
    with pytest.raises(ValueError,match="chin side"):
        rewind.owned_release_plan(h,dict(prompt_hold=h),d,"quiet")
    lock=threading.Lock()
    write_prompt_command(tmp_path,dict(prompt="wave",after="rest",command_id="100",
        phases=[dict(prompt="wave",stages=1),dict(prompt="lower",stages=1)],hold_for_instruction=True),lock)
    path=tmp_path/"stream_prompt.txt";raw=path.read_bytes()
    for body in ({"finish_held":"99"},{"finish_held":"100"},{"finish_held":"100","prompt":"replace"}):
        with pytest.raises(ValueError):
            write_prompt_command(tmp_path,body,lock)
        assert path.read_bytes()==raw
    assert "hold_for_instruction" not in json.loads(raw)
    with pytest.raises(ValueError):
        rewind.preview_frame_budget(h,8,{"command_id":"100","finish_held":"100"})


def cache():
    return {i:{n:torch.arange(30*width,dtype=torch.float32).reshape(1,30,width)
               for n,width in (("k",2),("v",2),("k_scale",1),("v_scale",1))}
            for i in range(2)}


def stage():
    return SimpleNamespace(index=41,output_frames=HalfOpenRange(345,353),compress_before=True,
                           cache_valid_before_latents=17,cache_write_tokens=lambda frame_len:HalfOpenRange(14,18))


def wait_allocator(reserve):
    with reserve.journal.lock:
        th=reserve.thread
    if th is not None:
        th.join(4)
        assert not th.is_alive()
    assert reserve.error is None


def test_seven_latent_compression_reuses_storage_with_exact_restore():
    results=[]
    for prime in (False,True):
        kv=cache()
        bank=rewind.UndoJournal(max_bytes=10000,host_pool_bytes=5000,host_segment_latents=2,history_frames=128)
        if prime:
            bank.prepare_host_buffers(kv,2)
            wait_allocator(bank._host_reserve)
            assert 0<bank.host_pool_bytes<=5000 and bank.bytes==0
        saved=copy.deepcopy(kv);ptr={i:{n:t.data_ptr() for n,t in lay.items()} for i,lay in kv.items()}
        assert bank.capture(kv,stage(),2,dict(source=345))
        stats=bank.last_capture_stats
        results.append((stats["new_host_bytes"],stats["pool_reused_bytes"],stats["size"]))
        for layer in kv.values():
            for t in layer.values():t[:,4:18].fill_(98)
        assert bank.restore(kv,41)==dict(source=345)
        for i,layer in kv.items():
            for n,t in layer.items():assert t.data_ptr()==ptr[i][n] and torch.equal(t,saved[i][n])
        reserve=bank._host_reserve
        bank.clear()
        if reserve:
            wait_allocator(reserve)
            assert reserve.cancelled
        assert bank.bytes==bank.host_pool_bytes==len(bank.boundaries())==0
    plain,warm=results
    assert plain[0]==plain[2]>0 and warm[0]==0 and warm[1]==warm[2]==plain[2]


def test_reserve_respects_hard_host_and_combined_limits():
    kv=cache();bank=rewind.UndoJournal(max_bytes=1400,host_pool_bytes=180,host_segment_latents=2)
    bank.prepare_host_buffers(kv,2);wait_allocator(bank._host_reserve)
    assert 0<bank.host_pool_bytes<=180
    assert bank.capture(kv,stage(),2)
    wait_allocator(bank._host_reserve)
    assert bank.host_pool_bytes<=180 and bank.host_pool_bytes+bank.bytes<=1400
    assert bank.last_capture_stats["new_host_bytes"]>0 and bank.boundaries()==((41,345),)
    bank.clear()
