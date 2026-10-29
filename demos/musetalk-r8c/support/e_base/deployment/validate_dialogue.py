"""Real model/media validation. Saves evidence; human visual/audio review required."""
import base64,io,json,os,threading,time,wave
from pathlib import Path
import httpx
from PIL import Image,ImageDraw
from validate_transitions import ServerMediaRecorder

import sys
if '--check-runtime' in sys.argv:
    import soundfile
    from scipy.signal import resample_poly
    assert os.environ['LAB_ROOT'] and os.environ['RENDERER'] and os.environ['FYP_DEMO_KEY']
    print('Validation container imports and environment passed', flush=True)
    sys.exit(0)
root=Path(os.environ['LAB_ROOT']);variant=os.environ['RENDERER']
out=root/'results'/f'{variant}-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
url='http://127.0.0.1:19220';headers={'Authorization':'Bearer '+os.environ['FYP_DEMO_KEY']}
stop=threading.Event()
with httpx.Client(timeout=240) as client:
    image=Image.new('RGB',(640,360),'white');d=ImageDraw.Draw(image)
    d.ellipse((40,50,290,300),fill='red');d.rectangle((370,50,590,300),fill='blue')
    buf=io.BytesIO();image.save(buf,format='JPEG');camera=base64.b64encode(buf.getvalue()).decode()
    # Explicit text+vision model warmup, kept separate from measured turns.
    for content in ('你好',[{'type':'text','text':'简短描述画面。'},
              {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+camera}}]):
        r=client.post('http://127.0.0.1:19410/v1/chat/completions',json={'model':'qwen3.6-35b',
             'messages':[{'role':'user','content':content}],'max_tokens':40,
             'chat_template_kwargs':{'enable_thinking':False}});r.raise_for_status()
    r=client.post('http://127.0.0.1:19501/tts',json={'text':'请告诉我画面里的两个形状和颜色。'});r.raise_for_status()
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    samples,rate=sf.read(io.BytesIO(r.content),dtype='float32',always_2d=True)
    divisor=gcd(rate,16000)
    samples=resample_poly(samples.mean(axis=1),16000//divisor,rate//divisor)
    audio_buffer=io.BytesIO();sf.write(audio_buffer,samples,16000,format='WAV',subtype='PCM_16')
    microphone=base64.b64encode(audio_buffer.getvalue()).decode()
    r=client.post(url+'/api/session',headers=headers);r.raise_for_status();session=r.json()['id']
    def ping():
        with httpx.Client(timeout=5) as c:
            while not stop.wait(15):
                try:c.post(url+'/api/ping',headers=headers,json={'session':session}).raise_for_status()
                except Exception:return
    t=threading.Thread(target=ping,daemon=True);t.start()
    results=[]
    try:
        for name,inputs in [('text',{'text':'你好，请用两句话介绍你自己。'}),
                            ('camera',{'text':'画面里有什么形状和颜色？','image':camera}),
                            ('microphone',{'audio':microphone,'image':camera}),
                            ('repeat',{'text':'请用两句话说明为什么天会下雨。'})]:
            folder=out/name;folder.mkdir(exist_ok=True);frames=0;pcm=bytearray();packets=[];reply=[]
            recording=ServerMediaRecorder(folder)
            start=time.monotonic();done=None
            with client.stream('POST',url+'/api/turn',headers=headers,json={'session':session,**inputs}) as stream:
                stream.raise_for_status()
                for line in stream.iter_lines():
                    arrival=time.monotonic()-start
                    if not line:continue
                    p=json.loads(line);kind=p['type']
                    if kind=='error':raise RuntimeError(p.get('message',p.get('error')))
                    if kind=='reply':reply.append(p['text'])
                    if kind=='media':
                        packets.append({'arrival_s':arrival,'frames':len(p['frames']),'fps':p['fps']})
                        recording.add(p,arrival)
                        frames=recording.frames;pcm=recording.pcm;rate=recording.sample_rate
                    if kind=='done':done=p
            if not frames or not pcm or done is None:raise RuntimeError('Missing complete real video/audio response')
            capture=recording.save(complete=True)
            first=packets[0]['arrival_s'];play_end=first;underrun=0
            for p in packets:
                underrun+=max(0,p['arrival_s']-play_end)
                play_end=max(p['arrival_s'],play_end)+p['frames']/p['fps']
            result={'input':name,'reply':''.join(reply),'frames':frames,'first_media_s':first,
                    'elapsed_s':time.monotonic()-start,'audio_s':len(pcm)/2/rate,
                    'server_arrival_underflow_s':underrun,'packets':packets,'done':done,
                    'review':'pending human audio/video review','microphone_source':'synthetic test speech',
                    'media_timeline':'media-timeline.json','recording_io_s':capture['recording_io_s'],
                    'timing_note':capture['timing_note'],'clip_source':capture['source']}
            (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            results.append(result)
            # Quality check is OUTSIDE measured turn latency. Actual output WAV
            # is resampled for the real ASR model, never treated as human listening.
            import numpy as np,re
            output_samples=np.frombuffer(pcm,dtype='<i2').astype('float32')/32768
            divisor=gcd(rate,16000)
            check_audio=resample_poly(output_samples,16000//divisor,rate//divisor)
            check_wav=io.BytesIO();sf.write(check_wav,check_audio,16000,format='WAV',subtype='PCM_16')
            qa=client.post('http://127.0.0.1:19767/transcribe',files={'audio':('reply.wav',check_wav.getvalue(),'audio/wav')})
            qa.raise_for_status();transcript=qa.json()['text']
            from recheck_saved_audio import cer
            score=cer(result['reply'],transcript)
            (folder/'audio-quality.json').write_text(json.dumps({'asr_transcript':transcript,
                'character_error_rate':score['cer'],'expected_normalized':score['expected_normalized'],
                'recognized_normalized':score['recognized_normalized'],
                'rms':float(np.sqrt(np.mean(output_samples**2))),
                'clipped_fraction':float(np.mean(np.abs(output_samples)>.999)),
                'human_listening':'not performed'},ensure_ascii=False,indent=2))
        (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
        first_media=threading.Event();probe_errors=[]
        def interrupted_turn():
            try:
                with httpx.Client(timeout=180) as c:
                    with c.stream('POST',url+'/api/turn',headers=headers,json={'session':session,
                              'text':'请用三句话解释太阳、月亮和地球的关系。'}) as stream:
                        stream.raise_for_status()
                        for line in stream.iter_lines():
                            if not line:continue
                            p=json.loads(line)
                            if p['type']=='media':first_media.set()
                            if p['type']=='error':raise RuntimeError(p.get('message'))
            except Exception as e:probe_errors.append(str(e))
        reader=threading.Thread(target=interrupted_turn,daemon=True);reader.start()
        if not first_media.wait(120):raise RuntimeError('Interruption test never reached real media: '+str(probe_errors))
        before=time.monotonic()
        r=client.post(url+'/api/interrupt',headers=headers,json={'session':session});r.raise_for_status()
        ack=time.monotonic()-before
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            state=client.get('http://127.0.0.1:19600/fyp/health');state.raise_for_status()
            if not state.json().get('busy',False):break
            time.sleep(.2)
        else:raise RuntimeError('Renderer remained busy 30 seconds after interrupt')
        reader.join(timeout=5)
        if reader.is_alive():raise RuntimeError('Interrupted HTTP stream did not finish')
        (out/'interrupt.json').write_text(json.dumps({'http_ack_s':ack,'renderer_idle_s':time.monotonic()-before,
                'stream_errors_after_cancel':probe_errors,'browser_audio_stop':'not measured'},indent=2))
        (out/'transport.complete').write_text('Real outputs and server interruption checked; human quality/browser review required.\n')
        print('Real model/media/server-interruption test complete; human quality and browser review required',flush=True)
    finally:
        stop.set();t.join(timeout=5)
        client.post(url+'/api/release',headers=headers,json={'session':session}).raise_for_status()
