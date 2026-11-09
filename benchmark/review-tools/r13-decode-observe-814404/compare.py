"""Produce two original-speed, event-aligned films and verify their two audio tracks."""
import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import correlate

H=Path(__file__).resolve().parent
OLD=H.parent/"r13-idle-gesture-ab-20261031-r1"
spec=importlib.util.spec_from_file_location("film_tools",OLD/"review.py")
film=importlib.util.module_from_spec(spec);spec.loader.exec_module(film)
spec=importlib.util.spec_from_file_location("track_check",OLD/"verify_video.py")
audio=importlib.util.module_from_spec(spec);spec.loader.exec_module(audio)
LABELS={"AV":"AV · 原释放边界基线", "AW":"AW · 仅阶段耗时观察"}

def clip(views,starts,span,event,label,output,baseline="AV"):
    font="C\\:/Windows/Fonts/msyh.ttc"
    filters=[]
    for i,arm in enumerate((baseline,label)):
        filters.append(f"[{i}:v]crop=456:786:156:8,pad=456:856:0:70:black,"
          f"drawtext=fontfile='{font}':text='{LABELS[arm]}':x=14:y=6:fontsize=22:fontcolor=white,"
          f"drawtext=fontfile='{font}':text='{event}':x=14:y=40:fontsize=18:fontcolor=0xCDD5D9,"
          "drawbox=x=0:y=67:w=iw:h=3:color=0x55DABB:t=fill:enable='between(t,2.5,3.15)'"
          f"[v{i}]")
    film.ff("-ss",f"{starts[0]-2.5:.4f}","-i",views[0],"-ss",f"{starts[1]-2.5:.4f}","-i",views[1],
        "-t",str(span),"-filter_complex",";".join(filters+["[v0][v1]hstack=inputs=2:shortest=1[v]"]),
        "-map","[v]","-map","0:a","-map","1:a","-c:v","libx264","-threads","3","-crf","19","-preset","veryfast",
        "-r","25","-pix_fmt","yuv420p","-c:a","aac","-b:a","144k","-ar","48000",output)

def verify(video,chapters):
    proof={}
    for track in (0,1):
        full=audio.load_audio(video,track)
        rows=[]
        cursor=0
        for path,seconds in chapters:
            segment=audio.load_audio(path,track)
            n=round(.75*audio.SR)
            start=max(range(0,len(segment)-n,max(1,n//2)),key=lambda i:np.dot(segment[i:i+n],segment[i:i+n]))
            ref=segment[start:start+n]
            lo=max(0,cursor+start-audio.SR//2);hi=min(len(full),cursor+start+n+audio.SR//2)
            excerpt=full[lo:hi]
            power=np.cumsum(np.r_[0.,excerpt**2])
            scores=correlate(excerpt,ref,mode="valid",method="fft")/np.sqrt(np.maximum(1e-12,(power[n:]-power[:-n])*np.dot(ref,ref)))
            peak=int(np.argmax(scores))
            value=float(scores[peak])
            assert value>.90,(path,value)
            rows.append(dict(chapter=path.name,correlation=round(value,4),offset_ms=round(1000*(lo+peak-cursor-start)/audio.SR)))
            cursor+=round(seconds*audio.SR)
        proof[str(track+1)]=rows
    return proof

def main():
    parser=argparse.ArgumentParser();parser.add_argument("job",type=Path);parser.add_argument("--baseline",default="AV",choices=tuple(LABELS));parser.add_argument("--candidate",choices=tuple(LABELS));args=parser.parse_args();baseline=args.baseline
    out=args.job.resolve()/"review";calls=json.loads((out/"calls.json").read_text(encoding="utf8"))
    for other in (a for a in calls if a!=baseline and (args.candidate is None or a==args.candidate)):
        sections=[];ledger=[]
        folder=out/f"{baseline}-{other}";folder.mkdir(exist_ok=True)
        for phase in (key for key in calls[baseline] if key!="warmup"):
            a,b=(calls[arm][phase] for arm in (baseline,other))
            if not all(c.get("paired_input_eligible",False) for c in (a,b)):continue
            label={"stress-early":"追加 · 提早打断","stress-late":"追加 · 较晚打断"}.get(phase,"第 "+phase.removeprefix("pair-")+" 轮")
            for name,title in film.EVENTS.items():
                anchors=[c.get("anchors",{}).get(name) for c in (a,b)]
                if None in anchors or min(anchors)<2.5:continue
                secs=9.0 if name=="spoken_interruption" else 7.0
                if name=="spoken_interruption":
                    # Keep the entire wait through recovery, including a slow counterexample.
                    recovery=[c.get("anchors",{}).get("replacement_reply") for c in (a,b)]
                    if all(t is not None for t in recovery):
                        secs=max(secs,max(t-start for t,start in zip(recovery,anchors))+5.0)
                path=folder/f"{phase}-{name}.mp4"
                clip([a["video"],b["video"]],anchors,secs,f"{label}  ·  {title}",other,path,baseline=baseline)
                sections.append((path,secs));ledger.append(dict(phase=phase,event=name,seconds=secs,baseline_anchor=anchors[0],candidate=anchors[1],
                    baseline_call_accepted=a["accepted"],candidate_call_accepted=b["accepted"]))
        if not sections:continue
        (folder/"clip-check.json").write_text(json.dumps({"chapters":ledger,"baseline":baseline,"candidate":other},indent=2))
        print(folder,len(sections))

if __name__=="__main__":
    main()
