"""Loopback streaming adapter for the public SoulX-LiveAct demo engine."""
import base64
import io
import json
import queue
import threading
import time
import uuid
from pathlib import Path
from media_timing import frame_count

jobs={}
cancelled_ids={}
lock=threading.Lock()
module=None

def next_audio(task_id, required_frames, consumed_frames, fps):
    """Rank zero chooses ONE immutable audio snapshot for both renderer ranks."""
    deadline=time.monotonic()+90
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
    frames=frames[:count]
    images=[]
    for frame in frames:
        out=io.BytesIO();Image.fromarray(frame).save(out,format='JPEG',quality=78)
        images.append(base64.b64encode(out.getvalue()).decode())
    packet={'type':'media','fps':fps,'frames':images,
            'audio':base64.b64encode(audio).decode(),'sample_rate':48000,
            'frame_start':frame_start}
    while not job['cancel'].is_set():
        try:job['queue'].put(packet,timeout=.2);return
        except queue.Full:pass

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
    from flask import request,jsonify,Response
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from PIL import Image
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
    def health():return jsonify(ready=hasattr(demo,'engine'),busy=demo.streaming_active or any(not j['done'].is_set() for j in jobs.values()))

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
            folder=Path(demo.UPLOAD_ROOT)/task_id;folder.mkdir(parents=True)
            wav=request.files.get('audio');img=request.files.get('image')
            if not wav or not img:return jsonify(error='audio and image required'),400
            raw=wav.read(4_000_001)
            if len(raw)>4_000_000:return jsonify(error='audio too large'),413
            try:audio,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            except Exception:return jsonify(error='invalid audio'),400
            if len(audio)/sr>30 or len(audio)==0:return jsonify(error='audio must be 0–30 seconds'),400
            with Image.open(io.BytesIO(img.read(4_000_001))) as image:
                if image.width*image.height>16_000_000:return jsonify(error='image too large'),400
                image.convert('RGB').save(folder/'image.png')
            identity=request.files.get('identity')
            identity_path=str(folder/'image.png')
            if identity:
                try:
                    identity_bytes=identity.read(4_000_001)
                    if len(identity_bytes)>4_000_000:raise ValueError()
                    with Image.open(io.BytesIO(identity_bytes)) as image:
                        if image.width*image.height>16_000_000:raise ValueError()
                        image.convert('RGB').save(folder/'identity.png')
                    identity_path=str(folder/'identity.png')
                except Exception:return jsonify(error='invalid identity image'),400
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
                'audio_path':str(folder/'audio.wav'),'version':0,'strict_pcm':strict_pcm}
            demo.streaming_active=True
            demo.task_queue.put({'task_id':task_id,'prompt_list':prompts,
                'main_prompt':request.form.get('prompt','人物面对镜头，自然地说话。')[:500],
                'fps':20,'img_path':str(folder/'image.png'),'audio_path':str(folder/'audio.wav'),
                'identity_path':identity_path,
                'stream_with_audio':True,'fyp_streaming':request.form.get('streaming','0')=='1'})
        return jsonify(task_id=task_id)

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
            if job['done'].is_set() or job['cancel'].is_set() or job['input_done']:
                return jsonify(error='audio input closed'),409
            if final_samples is not None:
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
            if len(job['pcm'])+len(extra)>96000*60:return jsonify(error='turn audio exceeds 60 seconds'),400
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
                if state.get('status')=='failed':yield json.dumps({'type':'error','error':state.get('error','render failed')})+'\n'
                yield json.dumps({'type':'done','cancelled':job['cancel'].is_set()})+'\n'
            finally:
                job['cancel'].set()
                job['disconnected']=True
                # Keep cancellation state until all distributed ranks finish.
                if job['done'].is_set():jobs.pop(task_id,None)
        return Response(stream(),mimetype='application/x-ndjson')
