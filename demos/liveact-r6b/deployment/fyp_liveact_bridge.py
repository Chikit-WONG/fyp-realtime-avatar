"""Loopback streaming adapter for the public SoulX-LiveAct demo engine."""
import base64
import io
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from media_timing import frame_count
from reference_anchor import ReferenceAnchor, ValidationPlan, image_conditioning
from reference_catalog import ReferenceCatalog
import continuity_splice as continuity
# Imported by both renderer ranks, before serving any request.
validation_plan = ValidationPlan.from_environment(os.environ)

jobs={}
cancelled_ids={}
lock=threading.Lock()
module=None
AUDIO_PLAN_MODE=os.environ.get('FYP_AUDIO_PLAN_SNAPSHOT','0')
if AUDIO_PLAN_MODE not in ('0','1'):raise ValueError('Invalid explicit PCM snapshot mode')

def next_audio(task_id, required_frames, consumed_frames, fps):
    """Rank zero chooses ONE immutable audio snapshot for both renderer ranks."""
    wait_started=time.monotonic()
    deadline=wait_started+90
    while True:
        with lock:
            job=jobs.get(task_id)
            if job is None or job['cancel'].is_set():return {'stop':True}
            frames=frame_count(len(job['pcm'])/96000,fps)
            if job['input_done'] and consumed_frames>=frames:return {'stop':True}
            enough=(len(job['pcm'])*fps>=required_frames*96000
                    if job.get('strict_pcm') and not job['input_done']
                    else frames>=required_frames)
            if enough or job['input_done']:
                if job.get('continuity'):
                    try:plan=continuity.claim(job,required_frames,consumed_frames,fps)
                    except continuity.ProtocolError as exc:return {'stop':True,'error':str(exc)}
                    if plan is not None:
                        waited=max(0,(time.monotonic()-wait_started)*1000)
                        if AUDIO_PLAN_MODE=='1':
                            try:
                                from audio_snapshot import attach_snapshot
                                attached=time.perf_counter()
                                attach_snapshot(job,task_id,plan)
                                plan['pcm_snapshot_attach_host_wall_ms']=(time.perf_counter()-attached)*1000
                            except Exception:
                                # Both ranks receive this through the SAME original
                                # broadcast; never throw on rank0 before peers join.
                                job['input_error']='Authoritative PCM snapshot invalid; no file fallback'
                                job['cancel'].set()
                                return {'stop':True,'error':job['input_error']}
                        plan['input_and_playback_gate_wait_ms']=waited
                        job['continuity']['claim']['input_and_playback_gate_wait_ms']=waited
                        return plan
                else:
                    return {'stop':False,'path':job['audio_path'],'duration':len(job['pcm'])/96000}
        if time.monotonic()>deadline:
            # Abandoned input is a request failure, not a distributed-engine failure.
            with lock:
                job=jobs.get(task_id)
                if job:job['cancel'].set();job['input_error']='Speech input ended unexpectedly'
            return {'stop':True}
        time.sleep(.02)

def emit(task_id, rgb, count, width, height, fps):
    import numpy as np
    from PIL import Image
    with lock:
        job=jobs.get(task_id)
        if job is None or job['cancel'].is_set():return
        frames=np.frombuffer(rgb,dtype=np.uint8).reshape(count,height,width,3)
        # Reserve frame positions and PCM from the same committed snapshot.
        # A later final trim cannot rewind these positions. The gateway's
        # output gate filters any packet already reserved beyond its boundary.
        # Only final input may pad a partial frame. Premature padding would
        # consume positions belonging to PCM that arrives in a later append.
        available=(len(job['pcm'])*fps//96000
                   if job.get('strict_pcm') and not job['input_done']
                   else frame_count(len(job['pcm'])/96000,fps))
        remaining=available-job['frame']
        count=min(count,max(0,remaining))
        if not count:return
        frame_start=job['frame']
        start=frame_start*48000//fps;end=(frame_start+count)*48000//fps
        audio=job['pcm'][start*2:end*2]
        audio+=b'\0'*max(0,(end-start)*2-len(audio))
        job['frame']+=count
        continuity_fields={}
        if job.get('continuity'):
            state=job['continuity']
            claim=state['claim'] or {}
            started=state['claim_started_monotonic']
            state['claim_to_emit_ms']=(time.monotonic()-started)*1000 if started is not None else None
            continuity_fields={'claim_id':claim.get('claim_id'),
                'input_epoch':claim.get('input_epoch'),
                'silent_from_frame':state['splice_frame'],
                'claim_to_emit_ms':state['claim_to_emit_ms'],
                'claim_consumed_frames':claim.get('consumed_frames'),
                'claim_required_frames':claim.get('required_frames'),
                'replacement_from_frame':state['replacement_from_frame'],
                'replacement_mode':state['replacement_mode'],
                'max_render_ahead_frames':state['max_render_ahead_frames'],
                'input_and_playback_gate_wait_ms':claim.get('input_and_playback_gate_wait_ms')}
            from native_audio_timing import public_audio_timings
            continuity_fields.update(public_audio_timings(state,claim.get('claim_id')))
            if state.get('pcm_snapshot_timing_claim_id')==claim.get('claim_id'):
                continuity_fields.update(state.get('pcm_snapshot_timing',{}))
    frames=frames[:count]
    jpeg_started=time.perf_counter()
    images=[]
    for frame in frames:
        out=io.BytesIO();Image.fromarray(frame).save(out,format='JPEG',quality=78)
        images.append(base64.b64encode(out.getvalue()).decode())
    continuity_fields['jpeg_encode_wall_ms']=(time.perf_counter()-jpeg_started)*1000
    packet={'type':'media','fps':fps,'frames':images,
            'audio':base64.b64encode(audio).decode(),'sample_rate':48000,
            'frame_start':frame_start,**continuity_fields}
    while not job['cancel'].is_set():
        try:job['queue'].put(packet,timeout=.2);return
        except queue.Full:pass

def record_snapshot_timing(task_id,claim_id,timing):
    # Diagnostics only, no PCM/paths/keys. Contention skips this sample.
    import math
    if not isinstance(timing,dict) or not lock.acquire(blocking=False):return False
    try:
        job=jobs.get(task_id)
        if not job or not job.get('continuity'):return False
        state=job['continuity']
        if state['claim_id']!=claim_id:return False
        allowed=('pcm_decode_host_wall_ms','pcm_rank_status_host_wall_ms','pcm_prepare_host_wall_ms',
                 'pcm_plan_broadcast_host_wall_ms','pcm_snapshot_attach_host_wall_ms','pcm_snapshot_bytes')
        values={key:value for key,value in timing.items() if key in allowed
                and type(value) in (int,float) and math.isfinite(value) and value>=0}
        if type(timing.get('pcm_decoded')) is bool:values['pcm_decoded']=timing['pcm_decoded']
        values['pcm_scope']='Full immutable PCM; CPU host calls; Gloo includes rendezvous; not pure GPU or network timings'
        state['pcm_snapshot_timing_claim_id']=claim_id;state['pcm_snapshot_timing']=values
        return True
    finally:lock.release()


def cancelled(task_id):
    job=jobs.get(task_id)
    return bool(job and job['cancel'].is_set())

def finish(task_id):
    job=jobs.get(task_id)
    if job:
        job['done'].set()
        if job.get('disconnected'):jobs.pop(task_id,None)

def install(demo):
    global module
    module=demo
    if os.environ.get('FYP_AUDIO_STAGE_TIMING')=='1':
        from native_audio_timing import install_audio_timing
        install_audio_timing(demo,jobs,lock)
    catalog=ReferenceCatalog.from_environment()
    default_reference=catalog.get()
    from flask import request,jsonify,Response
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from PIL import Image
    @demo.app.errorhandler(continuity.ProtocolError)
    def continuity_error(exc):return jsonify(error=str(exc)),exc.status

    def owned_continuity(task_id, *, epoch=False):
        job=jobs.get(task_id)
        if job is None:raise continuity.ProtocolError('Unknown task',404)
        continuity.authenticate(job,request.headers.get('X-FYP-Task-Key'))
        if epoch:continuity.require_epoch(job,request.form.get('expected_epoch'))
        return job

    @demo.app.get('/fyp/continuity/<task_id>')
    def continuity_status(task_id):
        with lock:return jsonify(**continuity.public_state(owned_continuity(task_id)))

    @demo.app.post('/fyp/ack/<task_id>')
    def continuity_ack(task_id):
        with lock:
            job=owned_continuity(task_id)
            result=continuity.acknowledge(job,request.form.get('expected_epoch'),
                request.form.get('drawn_frames'),request.form.get('played_samples'))
            job['seen']=time.monotonic()
            return jsonify(**result)

    @demo.app.post('/fyp/splice/<task_id>')
    def continuity_splice(task_id):
        with lock:
            job=owned_continuity(task_id)
            try:result=continuity.splice(job,request.form.get('expected_epoch'),request.form.get('operation_id'))
            except OSError:return jsonify(error='Could not publish immutable audio snapshot'),500
            job['seen']=time.monotonic()
            return jsonify(**result)

    @demo.app.post('/fyp/replace/<task_id>')
    def continuity_replace(task_id):
        # Validate ownership before expensive decoding; revalidate under lock
        # after decoding because an interrupt may have advanced the input epoch.
        with lock:owned_continuity(task_id)
        files=request.files.getlist('audio')
        if len(files)!=1 or 'audio' in request.form:return jsonify(error='Exactly one replacement WAV is required'),400
        raw=files[0].read(4_000_001)
        if len(raw)>4_000_000:return jsonify(error='audio too large'),413
        if raw[:4]!=b'RIFF' or raw[8:12]!=b'WAVE':return jsonify(error='Replacement must be a WAV'),400
        try:
            audio,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            if not 0<len(audio)/sr<=30 or not np.isfinite(audio).all():raise ValueError()
            g=gcd(sr,48000);samples=resample_poly(audio.mean(axis=1),48000//g,sr//g)
            pcm=(np.clip(samples,-1,1)*32767).astype('<i2').tobytes()
        except Exception:return jsonify(error='Invalid replacement WAV'),400
        with lock:
            job=owned_continuity(task_id)
            try:result=continuity.replace_audio(job,request.form.get('expected_epoch'),
                request.form.get('operation_id'),pcm)
            except OSError:return jsonify(error='Could not publish immutable audio snapshot'),500
            job['seen']=time.monotonic()
            return jsonify(**result)
    def watchdog():
        while True:
            time.sleep(5)
            with lock:
                for key,job in list(jobs.items()):
                    if time.monotonic()-job['seen']>45:
                        job['cancel'].set();job['disconnected']=True
                        if job['done'].is_set():jobs.pop(key,None)
    threading.Thread(target=watchdog,daemon=True).start()

    @demo.app.get('/fyp/health')
    def health():return jsonify(ready=hasattr(demo,'engine'),busy=demo.streaming_active or any(not j['done'].is_set() for j in jobs.values()),
        **default_reference.anchor.evidence(),**catalog.evidence(default_reference),references=catalog.public()['references'])

    @demo.app.post('/fyp/render')
    def render():
        with lock:
            if demo.streaming_active:return jsonify(error='renderer busy'),409
            if any(not j['done'].is_set() for j in jobs.values()):return jsonify(error='renderer busy'),409
            task_id=request.form.get('task_id') or uuid.uuid4().hex
            if len(task_id)!=32 or any(c not in '0123456789abcdef' for c in task_id):return jsonify(error='invalid task ID'),400
            if task_id in cancelled_ids:return jsonify(error='task already cancelled'),409
            if task_id in jobs:return jsonify(error='duplicate task ID'),409
            strict_values=request.form.getlist('validated_stream')
            if ('validated_stream' in request.files or len(strict_values)>1
                    or strict_values and strict_values[0] not in {'0','1'}):
                return jsonify(error='validated_stream must be 0 or 1'),400
            strict_pcm=strict_values==['1']
            continuous_values=request.form.getlist('continuity')
            if 'continuity' in request.files or continuous_values not in ([],['0'],['1']):
                return jsonify(error='continuity must be 0 or 1'),400
            continuous=continuous_values==['1']
            creation_task_key=continuity.creation_key(request.headers.get('X-FYP-Task-Key')) if continuous else None
            max_ahead=request.form.getlist('max_render_ahead_frames')
            if 'max_render_ahead_frames' in request.files or len(max_ahead)>1:
                return jsonify(error='Exactly one max_render_ahead_frames is allowed'),400
            max_ahead=continuity.integer(max_ahead[0] if max_ahead else
                os.environ.get('FYP_CONTINUITY_MAX_AHEAD_FRAMES','43'),'max_render_ahead_frames')
            if max_ahead not in continuity.ALLOWED_LEAD_FRAMES:
                return jsonify(error='max_render_ahead_frames must be 43, 53 or 64'),400
            if continuous and (os.environ.get('FYP_CONTINUITY_SPLICE')!='1'
                    or not strict_pcm or request.form.getlist('streaming')!=['1']):
                return jsonify(error='Continuous rendering requires enabled validated streaming'),400
            session_limit=continuity.integer(os.environ.get('FYP_CONTINUITY_SESSION_LIMIT_SECONDS','60'),
                'session_limit_seconds') if continuous else 60
            if session_limit not in (60,180):return jsonify(error='Invalid continuous session limit'),400
            try:
                values=request.form.getlist('reference_id')
                if 'reference_id' in request.files or len(values)>1:
                    raise ValueError('Exactly one whitelisted reference_id is allowed')
                reference=catalog.get(values[0] if values else None)
                expected_catalog=request.form.getlist('catalog_sha256')
                if ('catalog_sha256' in request.files or len(expected_catalog)>1
                        or expected_catalog and expected_catalog!=[catalog.sha256]):
                    raise ValueError('Reference catalog binding differs')
                anchor=reference.anchor
                profile=validation_plan.consume(task_id,request.form.getlist('validation'),
                    has_file='validation' in request.files,
                    free_policy=any(key in request.form or key in request.files
                                    for key in ('pose_policy','reference_policy')))
                if profile!='anchored_reference' and reference.id!=catalog.default_id:
                    raise ValueError('Historical policy validation is restricted to the original reference')
                if continuous and profile!='anchored_reference':
                    raise ValueError('Continuous sessions require canonical anchored reference')
                identities=request.files.getlist('identity')
                if len(identities)!=1 or 'identity' in request.form:
                    raise ValueError('Exactly one original identity upload is required')
                anchor.validate_upload(identities[0].read(4_000_001))
            except ValueError as exc:return jsonify(error=str(exc)),400
            folder=Path(demo.UPLOAD_ROOT)/task_id;folder.mkdir(parents=True)
            wav=request.files.get('audio');img=request.files.get('image')
            if not wav or not img:return jsonify(error='audio and image required'),400
            raw=wav.read(4_000_001)
            if len(raw)>4_000_000:return jsonify(error='audio too large'),413
            try:audio,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            except Exception:return jsonify(error='invalid audio'),400
            if len(audio)/sr>30 or len(audio)==0:return jsonify(error='audio must be 0–30 seconds'),400
            pose_input=img.read(4_000_001)
            if len(pose_input)>4_000_000:return jsonify(error='image too large'),400
            with Image.open(io.BytesIO(pose_input)) as image:
                if image.width*image.height>16_000_000:return jsonify(error='image too large'),400
                image.convert('RGB').save(folder/'image.png')
            identity_path=anchor.save_snapshot(folder/'identity.png')
            conditioning=image_conditioning(identity_path,str(folder/'image.png'),profile)
            reference_evidence={**anchor.evidence(profile,pose_input),**catalog.evidence(reference)}
            mono=audio.mean(axis=1);sf.write(folder/'audio.wav',mono,sr)
            g=gcd(sr,48000);pcm=resample_poly(mono,48000//g,sr//g)
            pcm=(np.clip(pcm,-1,1)*32767).astype('<i2').tobytes()
            try:prompts=json.loads(request.form.get('edits','[]'))
            except ValueError:return jsonify(error='invalid edits'),400
            if not isinstance(prompts,list) or len(prompts)>5:return jsonify(error='invalid edits'),400
            for item in prompts:
                if not isinstance(item,list) or len(item)!=3 or not isinstance(item[2],str) or len(item[2])>400:
                    return jsonify(error='invalid edits'),400
                if not all(isinstance(x,int) and 0<=x<=100 for x in item[:2]):return jsonify(error='invalid block range'),400
            jobs[task_id]={'queue':queue.Queue(maxsize=3),'cancel':threading.Event(),
                'done':threading.Event(),'pcm':pcm,'frame':0,'created':time.monotonic(),'seen':time.monotonic(),'disconnected':False,
                'input_done':request.form.get('streaming','0')!='1','folder':folder,
                'audio_path':str(folder/'audio.wav'),'version':0,'strict_pcm':strict_pcm,
                'reference_evidence':reference_evidence}
            if continuous:continuity.initialize(jobs[task_id],max_ahead,session_limit,creation_task_key)
            demo.streaming_active=True
            demo.task_queue.put({'task_id':task_id,'prompt_list':prompts,
                'main_prompt':request.form.get('prompt','人物面对镜头，自然地说话。')[:500],
                'fps':20,'audio_path':str(folder/'audio.wav'),**conditioning,
                'stream_with_audio':True,'fyp_streaming':request.form.get('streaming','0')=='1',
                'fyp_audio_snapshot_mode':'pcm16_plan_v1' if continuous and AUDIO_PLAN_MODE=='1' else None,
                'fyp_audio_snapshot_reference_sha256':reference.sha256,
                'fyp_audio_snapshot_catalog_sha256':catalog.sha256,
                'fyp_audio_snapshot_limit_seconds':session_limit})
            print(json.dumps({'event':'reference_conditioning','task_id':task_id,**reference_evidence},sort_keys=True),flush=True)
        extra={}
        if continuous:
            extra={'task_token':jobs[task_id]['continuity']['token'],
                **continuity.public_state(jobs[task_id])}
        return jsonify(task_id=task_id,**reference_evidence,**extra)

    @demo.app.post('/fyp/append/<task_id>')
    def append_audio(task_id):
        final_samples=None
        if 'final_samples' in request.form or 'final_samples' in request.files:
            values=request.form.getlist('final_samples')
            if (len(values)!=1 or 'final_samples' in request.files
                    or request.form.getlist('final')!=['1']
                    or 'audio' in request.files or 'audio' in request.form):
                return jsonify(error='final_samples requires final=1 without audio'),400
            value=values[0]
            if (not value or len(value)>10 or not value.isascii()
                    or not value.isdecimal() or value[0]=='0'):
                return jsonify(error='final_samples must be a positive integer'),400
            final_samples=int(value)
        extra=b''
        if 'audio' in request.files:
            raw=request.files['audio'].read(4_000_001)
            try:
                if len(raw)>4_000_000:raise ValueError()
                audio,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
                if not 0<len(audio)/sr<=30:raise ValueError()
                g=gcd(sr,48000)
                samples=resample_poly(audio.mean(axis=1),48000//g,sr//g)
                extra=(np.clip(samples,-1,1)*32767).astype('<i2').tobytes()
            except Exception:return jsonify(error='Invalid appended WAV'),400
        with lock:
            job=jobs.get(task_id)
            if job is None:return jsonify(error='unknown task'),404
            if job.get('continuity'):
                owned_continuity(task_id,epoch=True)
            if job['done'].is_set() or job['cancel'].is_set() or job['input_done']:
                return jsonify(error='audio input closed'),409
            if final_samples is not None:
                if job.get('continuity') and final_samples<job['continuity']['claimed_frames']*2400:
                    return jsonify(error='Cannot trim renderer-claimed audio'),409
                if final_samples>len(job['pcm'])//2:
                    return jsonify(error='final_samples exceeds received audio'),400
                combined=job['pcm'][:final_samples*2]
                version=job['version']+1
                path=job['folder']/f'audio-{version}-{uuid.uuid4().hex}.wav'
                snapshot=path.open('xb')
                try:
                    # The old paths stay immutable for both renderer ranks.
                    # Close the new complete WAV before publishing its state.
                    with snapshot:
                        sf.write(snapshot,np.frombuffer(combined,dtype='<i2'),48000,
                                 format='WAV',subtype='PCM_16')
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
                job.update(pcm=combined,audio_path=str(path),version=version,
                           input_done=True,seen=time.monotonic())
                return jsonify(ok=True,final_samples=final_samples)
            limit=job.get('continuity',{}).get('session_limit_seconds',60)
            if len(job['pcm'])+len(extra)>96000*limit:return jsonify(error='audio exceeds allowed session duration'),400
            if extra:
                combined=job['pcm']+extra
                version=job['version']+1
                path=job['folder']/f'audio-{version}.wav'
                # Publish only after the immutable file is complete. Both ranks
                # receive its exact path via the existing Gloo control group.
                sf.write(path,np.frombuffer(combined,dtype='<i2'),48000,subtype='PCM_16')
                job['pcm']=combined;job['audio_path']=str(path);job['version']=version
            if request.form.get('final')=='1':job['input_done']=True
            job['seen']=time.monotonic()
        return jsonify(ok=True)

    @demo.app.post('/fyp/cancel/<task_id>')
    def cancel(task_id):
        with lock:
            if jobs.get(task_id,{}).get('continuity'):owned_continuity(task_id)
            # Cancellation can arrive before the render POST finishes uploading.
            now=time.monotonic()
            for tid,when in list(cancelled_ids.items()):
                if now-when>180:cancelled_ids.pop(tid,None)
            cancelled_ids[task_id]=now
            job=jobs.get(task_id)
            if job:job['cancel'].set()
        return jsonify(cancel_requested=bool(job))

    @demo.app.get('/fyp/chunks/<task_id>')
    def chunks(task_id):
        job=jobs.get(task_id)
        if job is None:return jsonify(error='unknown task'),404
        if job.get('continuity'):
            with lock:owned_continuity(task_id)
        def stream():
            try:
                while True:
                    job['seen']=time.monotonic()
                    try:packet=job['queue'].get(timeout=1)
                    except queue.Empty:
                        if job['done'].is_set():break
                        yield json.dumps({'type':'waiting'})+'\n';continue
                    yield json.dumps(packet,separators=(',',':'))+'\n'
                state=demo.get_task_status(task_id) or {}
                if state.get('status')=='failed' or job.get('input_error'):
                    yield json.dumps({'type':'error','error':job.get('input_error') or state.get('error','render failed')})+'\n'
                yield json.dumps({'type':'done','cancelled':job['cancel'].is_set(),**job['reference_evidence']})+'\n'
            finally:
                job['cancel'].set()
                job['disconnected']=True
                # Keep cancellation state until all distributed ranks finish.
                if job['done'].is_set():jobs.pop(task_id,None)
        return Response(stream(),mimetype='application/x-ndjson')
