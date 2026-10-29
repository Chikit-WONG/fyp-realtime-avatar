"""Optional call-wall timing for native rank-zero audio preprocessing.

Wrappers return the exact original objects and preserve exceptions. These are
host-call durations, not synchronized CUDA kernel timings. No text, audio,
image, capability or path is logged. Install once after the native module has
defined its functions. Never changes models, reference conditioning or PCM.
"""
import functools
import time


def install_audio_timing(demo, jobs, lock, *, clock=time.perf_counter):
    if getattr(demo,'_fyp_audio_timing_installed',False):
        raise ValueError('Audio timing already installed')
    bindings=((demo.torchaudio,'load','audio_load_wall_ms'),
              (demo,'resample_audio','audio_resample_wall_ms'),
              (demo,'get_embedding','audio_embedding_wall_ms'))
    originals=[]
    for owner,name,label in bindings:
        original=getattr(owner,name)
        if not callable(original):raise ValueError('Missing native audio function')
        originals.append((owner,name,label,original))
    def wrapped(original,label):
        @functools.wraps(original)
        def call(*args,**kwargs):
            started=clock();failed=False
            try:return original(*args,**kwargs)
            except BaseException:
                failed=True;raise
            finally:
                elapsed=max(0,(clock()-started)*1000)
                # Optional telemetry must not add another blocking lock wait
                # to the real renderer or replace its original exception.
                if lock.acquire(blocking=False):
                    try:
                        active=[j for j in jobs.values() if j.get('continuity')
                                and not j['done'].is_set() and not j['cancel'].is_set()]
                        if len(active)==1:
                            state=active[0]['continuity']
                            claim_id=state.get('claim_id',0)
                            if state.get('audio_stage_claim_id')!=claim_id:
                                state['audio_stage_claim_id']=claim_id
                                state['audio_stage_wall_ms']={}
                            state['audio_stage_wall_ms'][label]=elapsed
                            state['audio_stage_failed']=failed
                    except Exception:
                        pass  # Missing telemetry is not a rendering failure.
                    finally:
                        lock.release()
        return call
    for owner,name,label,original in originals:
        setattr(owner,name,wrapped(original,label))
    demo._fyp_audio_timing_installed=True


def public_audio_timings(state,claim_id):
    if state.get('audio_stage_claim_id')!=claim_id:return {}
    return {'audio_stage_wall_ms':dict(state.get('audio_stage_wall_ms',{})),
            'audio_stage_failed':state.get('audio_stage_failed',False),
            'audio_stage_scope':'Rank-zero host call wall times; no CUDA synchronization; not pure GPU timings'}
