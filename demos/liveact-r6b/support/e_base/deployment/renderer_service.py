"""Loopback adapter for public MuseTalk / FlashTalk. One model owner thread.

Requests are speech clauses. FlashTalk keeps motion state between clauses with
the same turn_id; LiveAct's separate bridge currently resets per clause.
All output packets carry matching 48kHz PCM and frames. No audio-only shortcut.
"""
import base64, io, json, math, os, queue, threading, time, uuid
from pathlib import Path
from flask import Flask, request, jsonify, Response

ROOT=Path(os.environ['LAB_ROOT']);VARIANT=os.environ['RENDERER']
app=Flask(__name__);jobs={};guard=threading.Lock();work=queue.Queue(1)
ready=False;failure=None

def worker():
    global ready,failure
    try:
        from renderer_backends import MuseTalk, FlashTalk
        engine=(MuseTalk if VARIANT=='musetalk' else FlashTalk)(ROOT)
        # Real warmup produces output, but is NOT a passed dialogue validation.
        for _ in engine.render(__import__('numpy').zeros(16000,dtype='float32'),16000,'warmup'):pass
        ready=True
        while True:
            task=work.get();j=jobs[task]
            try:
                import numpy as np, soundfile as sf
                from scipy.signal import resample_poly
                from PIL import Image
                mono,sr=sf.read(io.BytesIO(j['wav']),dtype='float32',always_2d=True)
                mono=mono.mean(axis=1);g=math.gcd(sr,48000)
                pcm=(np.clip(resample_poly(mono,48000//g,sr//g),-1,1)*32767).astype('<i2')
                frame=0;started=time.monotonic()
                for frames,fps in engine.render(mono,sr,j['turn']):
                    if j['cancel'].is_set():break
                    n=min(len(frames),max(0,math.ceil(len(pcm)*fps/48000)-frame))
                    if not n:break
                    images=[]
                    for rgb in frames[:n]:
                        out=io.BytesIO();Image.fromarray(rgb).save(out,format='JPEG',quality=78)
                        images.append(base64.b64encode(out.getvalue()).decode())
                    start=frame*48000//fps;end=(frame+n)*48000//fps
                    audio=pcm[start:end].tobytes();audio+=b'\0'*max(0,(end-start)*2-len(audio))
                    packet={'type':'media','fps':fps,'frames':images,'audio':base64.b64encode(audio).decode(),
                            'sample_rate':48000,'frame_start':frame,'render_elapsed_s':time.monotonic()-started}
                    frame+=n
                    while not j['cancel'].is_set():
                        try:j['out'].put(packet,timeout=.2);break
                        except queue.Full:pass
            except Exception as e:
                import traceback;traceback.print_exc();j['error']=str(e)
            finally:j['done'].set()
    except Exception as e:
        import traceback,sys
        traceback.print_exc();failure=str(e)
        sys.stderr.flush()
        # A failed model initialization cannot recover by polling /health.
        # Exit so the allocation supervisor releases GPU resources promptly.
        os._exit(1)

@app.get('/fyp/health')
def health():return jsonify(ready=ready,error=failure,variant=VARIANT,
                           busy=any(not j['done'].is_set() for j in jobs.values())),200 if ready else 503

@app.post('/fyp/render')
def render():
    if not ready:return jsonify(error='renderer not ready'),503
    raw=request.files['audio'].read(4_000_001)
    import soundfile as sf
    try:
        with sf.SoundFile(io.BytesIO(raw)) as sound:
            if len(raw)>4_000_000 or not 0<len(sound)/sound.samplerate<=30:raise ValueError()
    except Exception:return jsonify(error='invalid WAV; limit 30 seconds'),400
    with guard:
        if any(not j['done'].is_set() for j in jobs.values()):return jsonify(error='busy'),409
        task=uuid.uuid4().hex
        jobs[task]={'wav':raw,'turn':request.form.get('turn_id',task),'out':queue.Queue(3),
                    'cancel':threading.Event(),'done':threading.Event(),'seen':time.monotonic()}
        work.put_nowait(task)
    return jsonify(task_id=task)

@app.post('/fyp/cancel/<task>')
def cancel(task):
    if task in jobs:jobs[task]['cancel'].set()
    return jsonify(cancel_requested=task in jobs)

@app.get('/fyp/chunks/<task>')
def chunks(task):
    if task not in jobs:return jsonify(error='unknown task'),404
    j=jobs[task]
    def packets():
        try:
            while not (j['done'].is_set() and j['out'].empty()):
                j['seen']=time.monotonic()
                try:p=j['out'].get(timeout=1)
                except queue.Empty:p={'type':'waiting'}
                yield json.dumps(p,separators=(',',':'))+'\n'
            if 'error' in j:yield json.dumps({'type':'error','error':j['error']})+'\n'
            yield json.dumps({'type':'done','cancelled':j['cancel'].is_set()})+'\n'
        finally:
            j['cancel'].set()
            if j['done'].is_set():jobs.pop(task,None)
    return Response(packets(),mimetype='application/x-ndjson')

def reap():
    while True:
        time.sleep(5)
        for task,j in list(jobs.items()):
            if time.monotonic()-j['seen']>60:
                j['cancel'].set()
                if j['done'].is_set():jobs.pop(task,None)

if __name__=='__main__':
    threading.Thread(target=worker,daemon=True).start()
    threading.Thread(target=reap,daemon=True).start()
    app.run(host='127.0.0.1',port=19600,threaded=True)
