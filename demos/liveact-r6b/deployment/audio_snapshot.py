"""Exact versioned PCM transport for the existing two-rank streaming renderer.

No path/mtime cache, windowing, model changes, CUDA or file reads. Rank zero
attaches its already-committed immutable PCM bytes to the Gloo-only plan. Each
rank validates the same full snapshot, then converts PCM16 to normalized CPU
float32. Public browser metadata must never include this private plan field.
"""
import hashlib
import math
import os
import re
import time

RATE=48000
SAMPLES_PER_FRAME=2400
MAX_SECONDS=180
MODE='pcm16_plan_v1'
KEY='_fyp_pcm_snapshot'


class SnapshotError(ValueError):
    pass


def require(ok,message):
    if not ok:raise SnapshotError(message)


def integer(value,minimum,maximum,name):
    require(type(value) is int and minimum<=value<=maximum,'Invalid '+name)
    return value


def digest(value,name):
    require(isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None,'Invalid '+name)
    return value


def task_id(value):
    require(isinstance(value,str) and re.fullmatch('[0-9a-f]{32}',value) is not None,'Invalid task binding')
    return value


def attach_snapshot(job,task,plan):
    """Called under the existing bridge lock, AFTER its metadata claim copy."""
    pcm=job['pcm'];state=job['continuity'];evidence=job['reference_evidence']
    limit=integer(state['session_limit_seconds'],60,180,'session limit')
    require(limit in (60,180),'Unsupported session limit')
    require(type(pcm) is bytes and 0<len(pcm)<=limit*RATE*2 and len(pcm)%2==0,'Invalid immutable PCM16 bytes')
    version=integer(job['version'],0,1000000,'audio version')
    require(plan['audio_version']==version and plan['pcm_sha256']==hashlib.sha256(pcm).hexdigest(),'Claim differs from committed PCM')
    require(type(job['input_done']) is bool,'Invalid terminal flag')
    snapshot={'mode':MODE,'task_id':task_id(task),
        'reference_sha256':digest(evidence['reference_sha256'],'reference SHA'),
        'catalog_sha256':digest(evidence['catalog_sha256'],'catalog SHA'),
        'audio_version':version,'input_epoch':integer(state['input_epoch'],0,1000000,'input epoch'),
        'sample_rate':RATE,'channels':1,'sample_format':'s16le','samples':len(pcm)//2,
        'session_limit_seconds':limit,'terminal':job['input_done'],
        'pcm_sha256':plan['pcm_sha256'],'pcm':pcm}
    # New top-level key only: state['claim'] was copied before this call and
    # therefore remains ordinary, safely serializable metadata with no PCM.
    plan[KEY]=snapshot
    return plan


class SnapshotState:
    """One per native task/rank; keeps only the last small binding, no tensors."""
    def __init__(self,task,reference_sha256,catalog_sha256,limit,initial_path):
        self.task=task_id(task)
        self.reference=digest(reference_sha256,'reference SHA')
        self.catalog=digest(catalog_sha256,'catalog SHA')
        require(type(limit) is int and limit in (60,180),'Invalid session limit binding')
        require(isinstance(initial_path,str) and 0<len(initial_path)<4096,'Invalid original audio path')
        self.limit=limit;self.initial_path=initial_path;self.last=None

    def validate(self,plan):
        require(isinstance(plan,dict),'Plan must be a dictionary')
        snap=plan.get(KEY)
        require(isinstance(snap,dict) and set(snap)=={
            'mode','task_id','reference_sha256','catalog_sha256','audio_version','input_epoch',
            'sample_rate','channels','sample_format','samples','session_limit_seconds',
            'terminal','pcm_sha256','pcm'},'Missing or unexpected authoritative snapshot fields')
        require(snap['mode']==MODE and snap['task_id']==self.task
            and snap['reference_sha256']==self.reference and snap['catalog_sha256']==self.catalog
            and type(snap['session_limit_seconds']) is int
            and snap['session_limit_seconds']==self.limit,'Snapshot task/reference/catalog binding differs')
        require(snap['sample_rate']==RATE and snap['channels']==1 and snap['sample_format']=='s16le',
                'Snapshot must be mono 48k PCM16')
        # Reject bool aliases as well as floats/mutable views.
        require(type(snap['sample_rate']) is int and type(snap['channels']) is int,'Invalid PCM scalar types')
        samples=integer(snap['samples'],1,self.limit*RATE,'sample count')
        pcm=snap['pcm'];require(type(pcm) is bytes and len(pcm)==samples*2,'PCM length/type differs')
        sha=digest(snap['pcm_sha256'],'PCM SHA')
        require(hashlib.sha256(pcm).hexdigest()==sha,'PCM SHA differs')
        version=integer(snap['audio_version'],0,1000000,'snapshot version')
        epoch=integer(snap['input_epoch'],0,1000000,'snapshot epoch')
        require(plan.get('audio_version')==version and type(plan.get('audio_version')) is int
            and plan.get('input_epoch')==epoch and type(plan.get('input_epoch')) is int
            and plan.get('pcm_sha256')==sha,'Outer plan binding differs')
        claim=integer(plan.get('claim_id'),1,1000,'claim id')
        consumed=integer(plan.get('consumed_frames'),0,self.limit*20,'consumed frames')
        required=integer(plan.get('required_frames'),1,self.limit*20+32,'required frames')
        require(required==(21 if consumed==0 else consumed+32),'Native 21/32 schedule differs')
        require(type(snap['terminal']) is bool,'Invalid terminal flag')
        require(samples>=consumed*SAMPLES_PER_FRAME and
            (snap['terminal'] or samples>=required*SAMPLES_PER_FRAME),'Snapshot lacks claimed PCM')
        duration=plan.get('duration')
        require(type(duration) in (int,float) and math.isfinite(duration)
            and duration==samples/RATE,'Snapshot full-context duration differs')
        path=plan.get('path');require(isinstance(path,str) and 0<len(path)<4096,'Invalid plan path metadata')
        binding=(version,epoch,sha,samples,path,claim,required)
        if self.last is None:
            require(consumed==0 and claim==1,'First snapshot does not start at native origin')
            if version==0:require(path==self.initial_path,'Version-zero original path differs')
            # Keep the preexisting initial WAV preprocessing EXACTLY unchanged.
            reload_audio=not(version==0 and path==self.initial_path)
        else:
            old_version,old_epoch,old_sha,old_samples,old_path,old_claim,old_required=self.last
            require(claim==old_claim+1 and consumed==old_required,'Stale/noncontiguous claim')
            require(version>=old_version and epoch>=old_epoch,'Stale version or input epoch')
            if version==old_version:
                require((epoch,sha,samples,path)==(old_epoch,old_sha,old_samples,old_path),'Same version changed bytes or path')
                reload_audio=False
            else:
                # Version is authoritative even if a path is atomically reused.
                reload_audio=True
        return pcm,binding,reload_audio


def state_from_params(params,initial_path):
    enabled=os.environ.get('FYP_AUDIO_PLAN_SNAPSHOT','0')
    require(enabled in ('0','1'),'Invalid explicit snapshot configuration')
    mode=params.get('fyp_audio_snapshot_mode')
    if enabled=='0':
        require(mode is None,'Snapshot marker present while explicit mode is off')
        return None  # Explicit legacy/WAV mode; not an error fallback.
    require(mode is not None,'Snapshot mode is on but streaming task marker is missing')
    require(mode==MODE,'Unsupported explicit snapshot mode')
    return SnapshotState(params['task_id'],params['fyp_audio_snapshot_reference_sha256'],
        params['fyp_audio_snapshot_catalog_sha256'],params['fyp_audio_snapshot_limit_seconds'],initial_path)


def pcm16_to_tensor(pcm):
    """Same normalization as torchaudio.load(normalize=True) for PCM16 WAV."""
    require(type(pcm) is bytes and 0<len(pcm)<=MAX_SECONDS*RATE*2 and len(pcm)%2==0,'Invalid PCM16 decoder input')
    import numpy as np
    import torch
    array=np.frombuffer(pcm,dtype='<i2').astype(np.float32)
    array*=np.float32(1/32768)
    return torch.from_numpy(array).unsqueeze(0),RATE


def prepare_plan_audio(plan,state,*,group=None,use_dist=False,dist_module=None,broadcast_wall_ms=None):
    """Validate/decode on every rank, then synchronously agree before GPU work.

Returns None only for a validated unchanged snapshot or original version0.
Any invalid snapshot or rank disagreement raises on all ranks, never falls
back to a file. The Gloo group is already created by the original renderer.
"""
    started=time.perf_counter()
    result=None;binding=None;reload_audio=None;error=None;decode_ms=0
    try:
        require(isinstance(state,SnapshotState),'Missing task-scoped snapshot state')
        if broadcast_wall_ms is not None:
            require(type(broadcast_wall_ms) in (int,float) and math.isfinite(broadcast_wall_ms) and broadcast_wall_ms>=0,'Invalid Gloo call time')
        attached=plan.get('pcm_snapshot_attach_host_wall_ms') if isinstance(plan,dict) else None
        if attached is not None:
            require(type(attached) in (int,float) and math.isfinite(attached) and attached>=0,'Invalid snapshot attach time')
        pcm,binding,reload_audio=state.validate(plan)
        if reload_audio:
            decode_started=time.perf_counter();result=pcm16_to_tensor(pcm)
            decode_ms=(time.perf_counter()-decode_started)*1000
    except Exception as exc:
        error=type(exc).__name__  # No raw paths, PCM or credentials in status.
    status={'error':error,'binding':binding,'reload':reload_audio}
    statuses=[status]
    collective_started=time.perf_counter()
    if use_dist:
        if dist_module is None:
            import torch.distributed as dist_module
        require(group is not None and dist_module.get_backend(group)=='gloo','Existing Gloo control group required')
        statuses=[None]*dist_module.get_world_size(group)
        dist_module.all_gather_object(statuses,status,group=group)
    require(all(isinstance(s,dict) and s.get('error') is None for s in statuses),
            'Authoritative PCM snapshot rejected on at least one rank; no file fallback')
    require(all(s['binding']==binding and s['reload']==reload_audio for s in statuses),
            'Authoritative PCM snapshot rank disagreement; no file fallback')
    state.last=binding
    state.last_timings={'pcm_decode_host_wall_ms':decode_ms,
        'pcm_rank_status_host_wall_ms':(time.perf_counter()-collective_started)*1000,
        'pcm_prepare_host_wall_ms':(time.perf_counter()-started)*1000,
        'pcm_snapshot_bytes':len(pcm),'pcm_decoded':reload_audio,
        'pcm_scope':'Full immutable PCM; CPU call-wall timings; Gloo call includes rank rendezvous; no CUDA synchronization'}
    if broadcast_wall_ms is not None:
        state.last_timings['pcm_plan_broadcast_host_wall_ms']=broadcast_wall_ms
    if attached is not None:state.last_timings['pcm_snapshot_attach_host_wall_ms']=attached
    return result
