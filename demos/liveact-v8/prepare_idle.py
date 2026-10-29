"""Generate a real silent LiveAct clip once; browser loops it without idle GPU work."""
import io,json,time
from pathlib import Path
import httpx,numpy as np,soundfile as sf
import base64
from PIL import Image
root=Path(__file__).resolve().parents[1]
out=root/'results/idle-liveact';out.mkdir(exist_ok=True)
buf=io.BytesIO();sf.write(buf,np.zeros(16000*4,dtype='float32'),16000,format='WAV')
with httpx.Client(timeout=180) as c:
    r=c.post('http://127.0.0.1:19600/fyp/render',files={'audio':('silence.wav',buf.getvalue(),'audio/wav'),
        'image':('avatar.png',(root/'assets/avatar.png').read_bytes(),'image/png')},
        data={'streaming':'0','prompt':'人物安静地面对镜头倾听，嘴巴闭合，自然眨眼，轻微呼吸，保持外观和背景一致。'})
    r.raise_for_status();task=r.json()['task_id'];frames=[]
    with c.stream('GET','http://127.0.0.1:19600/fyp/chunks/'+task) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            p=json.loads(line)
            if p['type']=='error':raise RuntimeError(p)
            if p['type']=='media':frames+=p['frames'];fps=p['fps']
    assert len(frames)>40
    # End near the initial pose rather than jump back from a large head turn.
    # Select existing generated frames only; no synthetic interpolation.
    source_frames=len(frames)
    small=[np.asarray(Image.open(io.BytesIO(base64.b64decode(f))).resize((40,68)),dtype=float) for f in frames]
    end=min(range(2*fps,len(frames)),key=lambda i:np.mean((small[i]-small[0])**2))
    frames=frames[:end+1]
    (out/'clip.json').write_text(json.dumps({'fps':fps,'frames':frames,'source_frames':source_frames}),encoding='utf-8')
    print('Actual idle clip frames:',source_frames,'selected loop:',len(frames))
