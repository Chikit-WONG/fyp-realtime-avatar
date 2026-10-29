import time
from types import SimpleNamespace
import pytest
from liveact_experiments.idle_interrupt import require_idle


def owner():
    return SimpleNamespace(audio_wait_poll=True,generation=2,head_wait=dict(index=10,
        first_frame=160,end_frame=176,required_audio_sec=9.2,generation=2,
        producer_ready=True,decoder_idle=True,decoder_pending=False,finite=False,
        observed=time.monotonic()))


def test_only_current_unfunded_complete_boundary_can_skip_silence_padding(monkeypatch):
    monkeypatch.setenv('LIVEACT_IDLE_INTERRUPT_REWIND','1')
    c=owner()
    assert require_idle(c,8*24000*2,24000,wait_index=10) is c.head_wait
    assert require_idle(c,round(9.2*24000)*2-2,24000)


@pytest.mark.parametrize('fault',['off','legacy','missing','producer','decoder','pending',
    'finite','generation','stale','future_time','funded','finished','advanced','odd_pcm'])
def test_incomplete_idle_proof_rejects_before_any_mutation(monkeypatch,fault):
    monkeypatch.setenv('LIVEACT_IDLE_INTERRUPT_REWIND','1')
    c=owner(); size=8*24000*2; finished=False; index=10
    if fault=='off':monkeypatch.setenv('LIVEACT_IDLE_INTERRUPT_REWIND','0')
    elif fault=='legacy':c.audio_wait_poll=False
    elif fault=='missing':c.head_wait=None
    elif fault=='producer':c.head_wait['producer_ready']=False
    elif fault=='decoder':c.head_wait['decoder_idle']=False
    elif fault=='pending':c.head_wait['decoder_pending']=True
    elif fault=='finite':c.head_wait['finite']=True
    elif fault=='generation':c.head_wait['generation']=1
    elif fault=='stale':c.head_wait['observed']-=1
    elif fault=='future_time':c.head_wait['observed']+=1
    elif fault=='funded':size=round(9.2*24000)*2
    elif fault=='finished':finished=True
    elif fault=='advanced':index=11
    elif fault=='odd_pcm':size+=1
    with pytest.raises(ValueError):require_idle(c,size,24000,finished=finished,wait_index=index)


@pytest.mark.parametrize('phase',['stage','initial','resync'])
def test_full_paired_restart_accepts_both_existing_pcm_boundaries(monkeypatch,phase):
    from liveact_experiments.idle_interrupt import require_restart
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    job=SimpleNamespace(mode='interrupt',audio_wait=phase,stage=10)
    require_restart(job,10)
    require_restart(job,11)


@pytest.mark.parametrize('fault',['off','mode','head','idle','future_stage','missing_phase','decode'])
def test_full_restart_never_runs_outside_owning_pcm_boundary(monkeypatch,fault):
    from liveact_experiments.idle_interrupt import require_restart
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    job=SimpleNamespace(mode='interrupt',audio_wait='resync',stage=10)
    if fault=='off':monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','0')
    elif fault=='mode':job.mode='opening'
    elif fault=='head':job.head_only=True
    elif fault=='idle':job.idle_boundary=True
    elif fault=='future_stage':job.stage=12
    elif fault=='missing_phase':job.audio_wait=None
    elif fault=='decode':job.audio_wait='decode'
    with pytest.raises(ValueError):require_restart(job,10)
