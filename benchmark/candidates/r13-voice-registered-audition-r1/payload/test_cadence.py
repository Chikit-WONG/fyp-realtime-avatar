"""Native burst cadence must preserve prefetched plans and all cache/warmup phases."""
import copy
from pathlib import Path
import pytest
from liveact_experiments import playback_rewind as mod
from liveact_experiments.flex_plan import RuntimeFlexChunkPlan,FlexChunkPlan
from liveact_experiments.dit_warmup import runtime_shapes
from liveact_experiments.optimization_policy import validate_run
from liveact_experiments.variants import get_variant

def plan():return RuntimeFlexChunkPlan(FlexChunkPlan((1,2,4)))
def signature(s):return s.latent_count,s.cache_write_latents.start,s.cache_write_latents.end,s.compress_before,s.cache_valid_before_latents

def test_existing_full_warmup_covers_all_1000_stage_cadence_shapes():
 p=plan();shapes={signature(s) for s in runtime_shapes(p.base)};end=0;max_pending=0
 validate_run(get_variant('V'),p.base,{'LIVEACT_STREAM_STEP0':'1','LIVEACT_EXTRA_REFERENCE_LATENTS':'2','LIVEACT_DIT_WARM_ALL_PHASES':'1'})
 for index in range(1000):
  mod.replenish_supported_cadence(p,index);s=p.stage(index)
  assert s.output_frames.start==end;end=s.output_frames.end
  assert 0<=s.cache_write_latents.start<s.cache_write_latents.end<=15
  if s.role=='steady':
   assert s.latent_count in (1,2) and signature(s) in shapes
  max_pending=max(max_pending,len(p._burst))
  assert len(p._counts)==index+1
 assert max_pending<=2 and end>4000
 assert p.base.schedule==(1,2,4) and p.steady_latents==4

@pytest.mark.parametrize('index',range(3,27))
def test_prefetched_stage_and_prefix_never_rewritten(index):
 p=plan()
 for n in range(index+1):mod.replenish_supported_cadence(p,n);p.stage(n)
 before=copy.deepcopy(p);s=p.stage(index)
 assert mod.replenish_supported_cadence(p,index) is False
 assert p._counts==before._counts and p._burst==before._burst and p.stage(index)==s

@pytest.mark.parametrize('burst',[(2,4),(1,4),(1,2),(2,2)])
def test_pending_requested_turn_burst_keeps_order_and_is_bounded(burst):
 p=plan();p.stage(2);p.request_burst(burst);before=list(p._burst)
 assert not mod.replenish_supported_cadence(p,3) and p._burst==before
 for i in range(3,103):
  mod.replenish_supported_cadence(p,i);s=p.stage(i)
  assert s.cache_write_latents.end<=15 and len(p._burst)<=3

@pytest.mark.parametrize('cut',range(4,24))
def test_rewind_exact_prefix_and_saved_plan_stay_independent(cut):
 p=plan()
 for i in range(35):mod.replenish_supported_cadence(p,i);p.stage(i)
 before=copy.deepcopy(p);q=mod.restore_opening_plan(p,cut)
 assert p._counts==before._counts and p._burst==before._burst
 assert q._counts==p._counts[:cut] and q.stage(cut).output_frames.start==p.stage(cut).output_frames.start
 end=q.stage(cut).output_frames.end
 for i in range(cut+1,cut+80):
  mod.replenish_supported_cadence(q,i);s=q.stage(i);assert s.output_frames.start==end;end=s.output_frames.end
  assert s.cache_write_latents.end<=15

@pytest.mark.parametrize('value',[-1,True,1.5,'3'])
def test_bad_stage_rejected_without_mutation(value):
 p=plan();before=copy.deepcopy(p)
 with pytest.raises(ValueError):mod.replenish_supported_cadence(p,value)
 assert p==before

def test_different_plan_cannot_bypass_full_phase_gate():
 p=RuntimeFlexChunkPlan(FlexChunkPlan((1,2)))
 with pytest.raises(ValueError):mod.replenish_supported_cadence(p,5)
 with pytest.raises(ValueError):validate_run(get_variant('V'),p.base,{'LIVEACT_DIT_WARM_ALL_PHASES':'1'})
 assert mod.replenish_supported_cadence(FlexChunkPlan((1,2,4)),5) is False

def test_prefetch_and_main_use_same_unmaterialized_plan():
 p=plan();p.stage(2)
 for i in range(3,103):
  mod.replenish_supported_cadence(p,i)
  preview=p.preview_stage(i);assert len(p._counts)==i
  prefetched=p.stage(i);assert prefetched==preview
  assert not mod.replenish_supported_cadence(p,i)
  assert p.stage(i)==prefetched
