import argparse,importlib.util,json,subprocess,wave
from pathlib import Path
import numpy as np,cv2
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cmp',H/'compare.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
ap=argparse.ArgumentParser();ap.add_argument('job',type=Path);ap.add_argument('--baseline',default='AW');args=ap.parse_args();baseline=args.baseline
for folder in sorted((args.job.resolve()/'review').glob(baseline+'-*')):
    label=folder.name.split('-',1)[1]
    if label not in c.LABELS:continue
    proof=json.loads((folder/'clip-check.json').read_text());sections=[];inputs=[];filters=[];sr=48000
    waves=[]
    for track in (0,1):
        path=folder/f'joined-track-{track}.wav';w=wave.open(str(path),'wb');w.setparams((1,2,sr,0,'NONE','not compressed'));waves.append((path,w))
    cursor_frames=0
    for i,row in enumerate(proof['chapters']):
        path=folder/(row['phase']+'-'+row['event']+'.mp4');cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release();assert fps==25 and count>0
        n=count*sr//25;duration=count/25;row.update(start=cursor_frames/25,measured_video_frames=count,requested_seconds=row['seconds'],seconds=duration)
        cursor_frames+=count
        sections.append((path,duration));inputs+=['-i',str(path)];filters.append(f'[{i}:v]trim=end_frame={count},settb=1/25,setpts=N[v{i}]')
        for track,(_,writer) in enumerate(waves):
            p=subprocess.run([str(c.audio.FF),'-nostdin','-v','error','-i',str(path),'-map',f'0:a:{track}','-ac','1','-ar',str(sr),'-f','s16le','pipe:1'],capture_output=True,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            data=p.stdout[:n*2];writer.writeframesraw(data+bytes(max(0,n*2-len(data))))
    for _,writer in waves:writer.close()
    filters.append(''.join(f'[v{i}]' for i in range(len(sections)))+f'concat=n={len(sections)}:v=1:a=0[v]')
    video=folder/'joined-video-exact.mp4'
    c.film.ff(*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-r','25','-pix_fmt','yuv420p',video)
    target=folder/f'r13-{baseline}-vs-{label}.mp4'
    c.film.ff('-i',video,'-i',waves[0][0],'-i',waves[1][0],'-map','0:v','-map','1:a','-map','2:a','-c:v','copy','-c:a','aac','-b:a','144k','-ar',str(sr),'-disposition:a:0','default','-disposition:a:1','0','-metadata:s:a:0',f'handler_name={baseline} input and answer','-metadata:s:a:1',f'handler_name={label} input and answer','-movflags','+faststart',target)
    cap=cv2.VideoCapture(str(target));actual=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release();assert actual==sum(r['measured_video_frames'] for r in proof['chapters'])
    proof['tracks']=c.verify(target,sections);maximum=max(abs(r['offset_ms']) for rows in proof['tracks'].values() for r in rows);assert maximum<=40,proof['tracks']
    proof['concatenation']='Each chapter audio decoded to PCM, trimmed/padded to exact measured video sample count, then concatenated as PCM and encoded once. Video concatenated separately on exact frames. Original speed and all waits retained.'
    proof['maximum_join_offset_ms']=maximum;proof['video_frames']=actual
    (folder/'clip-check.json').write_text(json.dumps(proof,indent=2)+'\n')
    c.film.ff('-i',target,'-map','0:v','-map','0:a:1','-c','copy','-movflags','+faststart',folder/f'r13-{baseline}-vs-{label}-listen-right.mp4')
    print(json.dumps(dict(path=str(target),frames=actual,max_audio_join_offset_ms=maximum)))
