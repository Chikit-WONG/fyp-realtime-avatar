"""Bounded speech/idle/interruption checks inside an existing candidate Slurm job.

Uses actual server media and its last received frame as the next pose. This is
not a browser rendering, microphone/AEC, or subjective identity-quality test.
"""
import argparse
import base64
import io
import json
import math
import os
import re
import threading
import time
import uuid
import wave
from pathlib import Path

import httpx
from PIL import Image
from warmup_probe import read_audio

GATEWAY='http://127.0.0.1:19220'
IDLE='http://127.0.0.1:19221'
RENDERER='http://127.0.0.1:19600'


class ServerMediaRecorder:
    """Bounded original JPEG/PCM capture; no GPU-side video encoding or resampling.

    Arrival timestamps must be captured by the caller before passing each packet.
    File I/O happens afterwards and can delay receiving subsequent packets.
    """
    MAX_FRAMES=1200
    MAX_SECONDS=60
    MAX_JPEG_BYTES=2*1024*1024

    def __init__(self,folder,audio=True):
        self.folder=Path(folder);self.audio=audio;self.frames=0;self.pcm=bytearray()
        self.sample_rate=None;self.video_s=0.;self.packets=[];self.last=None;self.io_s=0.

    def add(self,packet,arrival_s):
        started=time.monotonic()
        fps=packet['fps'];encoded_frames=packet['frames']
        if not isinstance(fps,(int,float)) or not math.isfinite(fps) or not 0<fps<=120:
            raise RuntimeError('Invalid capture frame rate.')
        count=len(encoded_frames)
        if not count or self.frames+count>self.MAX_FRAMES or self.video_s+count/fps>self.MAX_SECONDS:
            raise RuntimeError('Capture frame/time bound exceeded.')
        chunk=b'';rate=self.sample_rate
        if self.audio:
            rate=packet['sample_rate']
            if not isinstance(rate,int) or not 8000<=rate<=192000 or (self.sample_rate is not None and rate!=self.sample_rate):
                raise RuntimeError('Capture PCM sample rate changed or is invalid.')
            if len(packet['audio'])>4*(rate*2*self.MAX_SECONDS//3+1):
                raise RuntimeError('Capture PCM packet exceeds bound.')
            chunk=base64.b64decode(packet['audio'],validate=True)
            if len(chunk)%2 or (len(self.pcm)+len(chunk))/2/rate>self.MAX_SECONDS:
                raise RuntimeError('Capture PCM duration/alignment bound exceeded.')
        raw_frames=[]
        for encoded in encoded_frames:
            if len(encoded)>4*(self.MAX_JPEG_BYTES//3+1):raise RuntimeError('Capture JPEG exceeds bound.')
            raw=base64.b64decode(encoded,validate=True)
            if len(raw)>self.MAX_JPEG_BYTES:raise RuntimeError('Capture JPEG exceeds bound.')
            with Image.open(io.BytesIO(raw)) as im:
                if im.format!='JPEG':raise RuntimeError('Expected original server JPEG.')
                im.verify()
            raw_frames.append(raw)
        record={'packet_index':len(self.packets),'arrival_s':arrival_s,'frame_start':self.frames,
                'frame_end_exclusive':self.frames+count,'frames':count,'fps':fps,
                'video_pts_start_s':self.video_s,'video_pts_end_s':self.video_s+count/fps,
                'pcm_sample_start':len(self.pcm)//2 if self.audio else None,
                'pcm_sample_end_exclusive':(len(self.pcm)+len(chunk))//2 if self.audio else None,
                'sample_rate':rate if self.audio else None,
                'audio_pts_start_s':len(self.pcm)/2/rate if self.audio else None,
                'audio_pts_end_s':(len(self.pcm)+len(chunk))/2/rate if self.audio else None}
        for raw in raw_frames:
            # Exclusive creation avoids mixing reruns with earlier recordings.
            with (self.folder/f'frame-{self.frames:05d}.jpg').open('xb') as target:target.write(raw)
            self.last=raw;self.frames+=1
        self.pcm.extend(chunk);self.sample_rate=rate;self.video_s+=count/fps
        record['recording_io_s']=time.monotonic()-started;self.io_s+=record['recording_io_s']
        self.packets.append(record)

    def save(self,complete):
        if self.pcm:
            with wave.open(str(self.folder/'reply.wav'),'wb') as target:
                target.setparams((1,2,self.sample_rate,0,'NONE',''));target.writeframes(self.pcm)
        fps_values=sorted(set(packet['fps'] for packet in self.packets))
        report={'schema_version':1,'source':'server_generated_sequence_not_screen_recording',
                'complete':bool(complete),'frame_pattern':'frame-%05d.jpg','frames':self.frames,
                'frame_encoding':'original_JPEG_bytes','fps':fps_values[0] if len(fps_values)==1 else None,
                'fps_per_packet':True,'video_duration_s':self.video_s,
                'audio_file':'reply.wav' if self.pcm else None,'audio_format':'mono_PCM16_LE' if self.pcm else None,
                'sample_rate':self.sample_rate,'audio_samples':len(self.pcm)//2,
                'audio_duration_s':len(self.pcm)/2/self.sample_rate if self.pcm else 0,
                'limits':{'frames':self.MAX_FRAMES,'media_seconds':self.MAX_SECONDS},
                'recording_io_s':self.io_s,'packets':self.packets,
                'timing_note':'first-media is measured at packet receipt before recording I/O; later arrivals/elapsed include synchronous recording I/O and are not pure transport timings',
                'encoding':'not performed; encode later with CPU ffmpeg at recorded fps/PCM timeline'}
        (self.folder/'media-timeline.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--expected-job-id')
    parser.add_argument('--audio',type=Path)
    args=parser.parse_args(argv)
    if not args.run:
        print(json.dumps({'mode':'dry-run','network_requests':0,'sequence':['speech','forward idle across one segment boundary','uploaded WAV speech','interrupt speech','next complete speech']}))
        return 0
    job=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(r'[0-9]+',job) or args.expected_job_id!=job:
        parser.error('Explicit run requires the matching Slurm job.')
    root=Path(os.environ['LAB_ROOT']);key=os.environ['FYP_DEMO_KEY']
    if not key or args.audio is None:parser.error('Caller token and --audio are required.')
    audio,metadata=read_audio(args.audio)
    output=root/'results'/('transitions-'+job);output.mkdir(parents=True,exist_ok=False)
    headers={'Authorization':'Bearer '+key}
    report={'job_id':job,'input_audio':metadata,'steps':[],'success':False,'lease_released':False,
            'browser_playback':'not measured','pose_source':'last server-received frame, not verified browser display',
            'human_visual_audio_identity_review':'not performed'}
    session=None;idle_id=None;stop=threading.Event();heartbeat_failed=threading.Event();thread=None

    def persist():
        path=output/'result.tmp';path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');path.replace(output/'result.json')

    with httpx.Client(timeout=30,trust_env=False,follow_redirects=False) as client:
        def post(base,path,data):
            response=client.post(base+path,headers=headers,json=data);response.raise_for_status();return response.json()

        def wait_idle(seconds=20):
            started=time.monotonic()
            while time.monotonic()-started<seconds:
                response=client.get(RENDERER+'/fyp/health');response.raise_for_status()
                if response.json().get('busy') is False:return time.monotonic()-started
                time.sleep(.1)
            raise RuntimeError('Renderer did not become idle within the bound.')

        def check_frame(encoded):
            raw=base64.b64decode(encoded,validate=True)
            with Image.open(io.BytesIO(raw)) as im:im.verify()
            return raw

        def turn(name,payload,pose=None,interrupt=False):
            folder=output/name;folder.mkdir()
            body={'session':session,'action':'none',**payload}
            if pose:body['pose_image']=base64.b64encode(pose).decode('ascii')
            started=time.monotonic();frames=0;pcm=bytearray();last=None;done=None;reply=[];first=None;rate=None
            recording=ServerMediaRecorder(folder)
            with client.stream('POST',GATEWAY+'/api/turn',headers=headers,json=body,timeout=30) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    arrival=time.monotonic()-started
                    if time.monotonic()-started>120 or heartbeat_failed.is_set():raise RuntimeError('Turn exceeded bound or lease heartbeat failed.')
                    if not line:continue
                    packet=json.loads(line)
                    if packet['type']=='error':raise RuntimeError('Gateway emitted a turn error.')
                    if packet['type']=='reply':reply.append(packet.get('text',''))
                    if packet['type']=='media':
                        if first is None:first=arrival
                        recording.add(packet,arrival)
                        frames=recording.frames;pcm=recording.pcm;rate=recording.sample_rate;last=recording.last
                        if len(recording.packets)==1:(folder/'first.jpg').write_bytes((folder/'frame-00000.jpg').read_bytes())
                        if interrupt:
                            before=time.monotonic();post(GATEWAY,'/api/interrupt',{'session':session})
                            ack=time.monotonic()-before
                            break
                    if packet['type']=='done':done=packet
            if not frames or not pcm or (not interrupt and (not done or done.get('cancelled'))):raise RuntimeError('Incomplete valid media for '+name)
            if pose and not interrupt and done.get('timings',{}).get('pose_continuation') is not True:
                raise RuntimeError('Gateway did not confirm requested pose continuation for '+name)
            import numpy as np
            samples=np.frombuffer(pcm,dtype='<i2').astype('float32')/32768
            rms=float(np.sqrt(np.mean(samples*samples)))
            if rms<=1e-5:raise RuntimeError('Silent output for '+name)
            (folder/'last.jpg').write_bytes(last)
            capture=recording.save(complete=not interrupt)
            step={'name':name,'frames':frames,'first_media_s':first,'elapsed_s':time.monotonic()-started,'rms':rms,
                  'audio_s':len(pcm)/2/rate,'reply':''.join(reply),'interrupted':interrupt,
                  'pose_requested':pose is not None,'server_timings':done.get('timings') if done else None,
                  'media_timeline':'media-timeline.json','recording_io_s':capture['recording_io_s'],
                  'timing_note':capture['timing_note'],'clip_source':capture['source']}
            if interrupt:step.update(interrupt_ack_s=ack,renderer_idle_after_interrupt_s=wait_idle())
            report['steps'].append(step);persist();return last

        try:
            response=client.get(GATEWAY+'/health');response.raise_for_status();health=response.json()
            if str(health.get('job_id'))!=job or not health.get('ready') or health.get('busy') or health.get('candidate')!='v8-warmup-metrics-v1':
                raise RuntimeError('Candidate job is not ready and unoccupied.')
            session=post(GATEWAY,'/api/session',{})['id']
            def heartbeat():
                with httpx.Client(timeout=5,trust_env=False) as ping:
                    while not stop.wait(10):
                        try:ping.post(GATEWAY+'/api/ping',headers=headers,json={'session':session}).raise_for_status()
                        except Exception:heartbeat_failed.set();return
            thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
            pose=turn('speech-before-idle',{'text':'请只说一句：你好，我正在听你说话。'})
            wait_idle();idle_id=uuid.uuid4().hex;started=time.monotonic();count=0;segments=set();first=None
            idle_folder=output/'forward-idle';idle_folder.mkdir();(idle_folder/'seed.jpg').write_bytes(pose)
            idle_recording=ServerMediaRecorder(idle_folder,audio=False)
            with client.stream('POST',IDLE+'/idle',headers=headers,json={'session':session,'task_id':idle_id,
                               'image':base64.b64encode(pose).decode('ascii'),'continuous':True},timeout=30) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    arrival=time.monotonic()-started
                    if time.monotonic()-started>65 or heartbeat_failed.is_set():raise RuntimeError('Idle transition exceeded bound or lease heartbeat failed.')
                    if not line:continue
                    packet=json.loads(line)
                    if packet['type']=='error':raise RuntimeError('Idle service reported an error.')
                    if packet['type']!='media':continue
                    if first is None:first=arrival
                    if packet['frame_start']!=count:raise RuntimeError('Idle frame sequence is not forward contiguous.')
                    segments.add(packet['segment'])
                    idle_recording.add(packet,arrival);pose=idle_recording.last;count=idle_recording.frames
                    if packet['segment']>=1:
                        before=time.monotonic();post(IDLE,'/cancel',{'session':session,'task_id':idle_id});cancel_s=time.monotonic()-before
                        break
            if len(segments)<2:raise RuntimeError('Did not observe an actual idle segment boundary.')
            (idle_folder/'last.jpg').write_bytes(pose)
            idle_capture=idle_recording.save(complete=False)
            report['steps'].append({'name':'speech-to-forward-idle-to-listening','frames':count,'segments':sorted(segments),
                                    'first_media_s':first,'elapsed_s':time.monotonic()-started,'cancel_ack_s':cancel_s,
                                    'renderer_idle_s':wait_idle(),'media_timeline':'forward-idle/media-timeline.json',
                                    'recording_io_s':idle_capture['recording_io_s'],'timing_note':idle_capture['timing_note'],
                                    'clip_source':idle_capture['source']});idle_id=None;persist()
            pose=turn('uploaded-wav-after-idle',{'audio':base64.b64encode(audio).decode('ascii')},pose)
            pose=turn('interrupt-during-speech',{'text':'请用三句话介绍太阳、月亮和地球之间的关系。'},pose,interrupt=True)
            turn('complete-after-interrupt',{'text':'请只说一句：好的，我们继续。'},pose)
            report['success']=True
        except Exception as exc:
            report['error']=type(exc).__name__+': '+str(exc).replace(key,'[redacted]')[:300]
        finally:
            stop.set()
            if thread:thread.join(timeout=6)
            if session:
                if idle_id:
                    try:post(IDLE,'/cancel',{'session':session,'task_id':idle_id})
                    except Exception:report['idle_cancel_error']='Idle cancellation was not acknowledged.'
                try:report['lease_released']=post(GATEWAY,'/api/release',{'session':session}).get('released') is True
                except Exception:report['lease_released']=False
            report['success']=report['success'] and report['lease_released'];persist()
    print(json.dumps({'success':report['success'],'lease_released':report['lease_released'],'result':str(output/'result.json')}),flush=True)
    return 0 if report['success'] else 1


if __name__=='__main__':raise SystemExit(main())
