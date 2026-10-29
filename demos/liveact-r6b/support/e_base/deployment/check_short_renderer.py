"""GPU regression: 20ms speech must not kill the multi-rank service."""
import io,json,time
from pathlib import Path
import httpx,numpy as np,soundfile as sf
root=Path(__file__).resolve().parents[1]
buf=io.BytesIO();sf.write(buf,np.zeros(320,dtype='float32'),16000,format='WAV')
with httpx.Client(timeout=120) as c:
    h=c.get('http://127.0.0.1:19600/fyp/health').json();assert not h['busy']
    r=c.post('http://127.0.0.1:19600/fyp/render',files={'audio':('short.wav',buf.getvalue(),'audio/wav'),
        'image':('avatar.png',(root/'assets/avatar.png').read_bytes(),'image/png')},data={'streaming':'1'})
    r.raise_for_status();task=r.json()['task_id']
    c.post('http://127.0.0.1:19600/fyp/append/'+task,data={'final':'1'}).raise_for_status()
    frames=0;done=False
    with c.stream('GET','http://127.0.0.1:19600/fyp/chunks/'+task) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            p=json.loads(line)
            assert p['type']!='error',p
            if p['type']=='media':frames+=len(p['frames'])
            if p['type']=='done':done=True
    assert done and frames>=1
    for _ in range(50):
        h=c.get('http://127.0.0.1:19600/fyp/health').json()
        if not h['busy']:break
        time.sleep(.1)
    assert h['ready'] and not h['busy']
    print(json.dumps({'short_audio_ms':20,'actual_frames':frames,'renderer_alive':True}))
