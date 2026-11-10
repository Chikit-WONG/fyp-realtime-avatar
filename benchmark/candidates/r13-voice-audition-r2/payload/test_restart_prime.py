"""Exact preview against the actual rolling plan and the prior audio formula."""
import copy,math,pytest
from pathlib import Path
from liveact_experiments import playback_rewind as m
from liveact_experiments.flex_plan import RuntimeFlexChunkPlan,FlexChunkPlan
from liveact_experiments.runtime import audio_window_start

def make():return RuntimeFlexChunkPlan(FlexChunkPlan((1,2,4)))
def old_required(plan,i,init=53,stage1=53):
 s=plan.stage(i);n=init
 if s.cache_write_latents.end<plan.cache_capacity_latents:n=min(init,s.cache_write_latents.end*plan.temporal_stride-1+6)
 elif i==1 and plan.stage(0).frame_count==1:n=stage1
 return audio_window_start(plan,i)+n

@pytest.mark.parametrize('stage1',[17,29,53])
def test_1000_variable_stages_exactly_match_original(stage1):
 p=make()
 for i in range(1000):
  m.replenish_supported_cadence(p,i)
  if i%41==0 and i>3:p.request_burst((1,2))
  assert m.required_stream_audio_frame(p,i,53,stage1)==old_required(p,i,53,stage1)

@pytest.mark.parametrize('cut',range(4,28))
def test_exact_restart_preview_does_not_consume_saved_plan_or_grow(cut):
 p=make()
 for i in range(40):m.replenish_supported_cadence(p,i);p.stage(i)
 before=copy.deepcopy(p);first=p.stage(cut).output_frames.start
 a=m.interrupt_prime_preview(p,cut,first,20.,53,53,16000)
 restored=m.restore_opening_plan(p,cut)
 assert a['required_frame']==old_required(restored,cut)
 assert a['end_frame']==first+8 and 0<a['appended_samples']<=19200
 assert a['total_samples']==math.ceil(old_required(restored,cut)/20*16000-1e-7)
 for _ in range(100):assert m.interrupt_prime_preview(p,cut,first,20.,53,53,16000)==a
 assert p==before

@pytest.mark.parametrize('fps',[20.,25.,29.97])
def test_sample_quantized_readiness_never_short(fps):
 p=make();first=p.stage(20).output_frames.start
 x=m.interrupt_prime_preview(p,20,first,fps,53,53,44100)
 assert x['total_samples']/44100+1e-12>=x['required_audio_sec']
 assert 0<=x['total_samples']/44100-x['required_audio_sec']<1/44100+1e-12

@pytest.mark.parametrize('field,value',[('stage_index',True),('stage_index',-1),('first_frame',-1),('first_frame',True),('fps',float('nan')),('fps',float('inf')),('fps',0),('sr',0)])
def test_bad_geometry_rejected_before_mutation(field,value):
 p=make();first=p.stage(20).output_frames.start;before=copy.deepcopy(p)
 kw=dict(stage_index=20,first_frame=first,fps=20.,frame_num_init=53,stage1_frames=53,sr=16000);kw[field]=value
 with pytest.raises(ValueError):m.interrupt_prime_preview(p,**kw)
 assert p==before

def test_wrong_prefix_rejected():
 p=make();first=p.stage(20).output_frames.start
 with pytest.raises(ValueError,match='boundary'):m.interrupt_prime_preview(p,20,first+1,20.,53,53,16000)

def test_preview_is_before_either_gpu_restore_and_default_path_remains():
 source=Path("/opt/liveact/demo.py").read_text()
 body=source[source.index('            def apply_playback_rewind(job):'):source.index('            for stage_index in stage_indices:')]
 assert body.index('restart_prime = None')<body.index('self.stream_step0.rewind_async')
 assert 'if interrupt_restart:\n                        restart_prime' in body
 assert 'padding_sec = 0.0 if opening_rewind or idle_boundary or interrupt_restart else 3.0' in body
 assert 'pcm.truncate(keep_bytes)' in body and 'experiment_api._stream_audio_lock' in body
 assert body.index('interrupt_prime_preview')<body.index('rewind_main.restore')
