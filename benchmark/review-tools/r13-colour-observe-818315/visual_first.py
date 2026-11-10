import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Review immutable step exports; gate visual unblinding on saved observations."""
import argparse,csv,gzip,hashlib,importlib.util,json,math,random,subprocess,sys
from pathlib import Path
from statistics import median
import cv2
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent;W=H.parents[1]
P=W/"deployment/r13-colour-observe-20261110-r1";FIX=P/"payload/fixtures"
sys.path.insert(0,str(W/"fyp-realtime-avatar"))
from benchmark.r13_handoff import session,align,frame_time
from benchmark.r13_display_path import window
from benchmark.r13_gestures import observations
def load(name,p):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
EV=load("finite_eval",W/"deployment/r13-transition-20261031-r1/evaluate.py")
POSE=load("full_interval_pose",H/"pose_cache.py")
INPUT=load("input_audit",H/"input_audit.py")
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def verify(job):
    settled=read(job/"settlement.json")
    assert settled["gpu_released"] and not settled["status"]["queue"]
    receipt=read(job/"receipt-final.json")
    assert hashlib.sha256((job/"export-final.tar.gz").read_bytes()).hexdigest()==receipt["sha256"]
    for n,sha in receipt["files"].items():assert hashlib.sha256((job/n).read_bytes()).hexdigest()==sha,n
    return dict(job=settled["job"],files=len(receipt["files"]),archive_sha256=receipt["sha256"],actual_cost_cny=settled["settlement"]["actual_cost"],gpu_released=True)
def prepare(job):
    out=job/"review";out.mkdir(exist_ok=True);write(out/"verified-export.json",verify(job))
    calls={};details={};ids=[]
    phases=["warmup","pair-1","pair-2","pair-3","stress-early","stress-late"]
    for step in capture_steps(job,'visual_first'):
        label=step.name.rsplit("-",1)[-1]
        proof=read(step/"step-complete.json");assert proof["revision"]==label
        identity=read(step/"renderer-identity.json");assert identity["passed"]
        ids.append(identity["devices"])
        trace=[json.loads(x) for x in gzip.open(step/"trace.jsonl.gz","rt",encoding="utf8")]
        calls[label]={};details[label]={}
        for tag in phases:
            folder=step/"captures"/tag;metric=next(folder.glob("[0-9]*.json"));video=next(folder.glob("*.webm"))
            d=read(metric);attempt=read(folder/"summary.json")
            m=session(metric,trace,FIX);sound=EV.audio.inspect(video,metric,FIX)
            obs=observations(d,m,trace);joined,_=align(d["frames"],trace)
            source=[(frame_time(f),e) for f,e in joined if e]
            runs={e["run"] for _,e in source};lo=min((e["mono_ns"] for _,e in source),default=0);hi=max((e["mono_ns"] for _,e in source),default=0)
            branches=[e for e in trace if e.get("run") in runs and lo<=e.get("mono_ns",-1)<=hi and e.get("stage","").startswith(("fyp_","fyp2_"))]
            row=dict(accepted=attempt["passed"] and sound["passed"],attempt=attempt,video=str(video),metrics_file=str(metric),duplex=sound,inputs=[(i["id"],i["sha256"]) for i in d["injections"]],branches=branches,coverage=m["coverage"],turns=m["turns"],barge=m["barge"],**obs)
            INPUT.partial_anchors(row,m,d)
            b=m.get("barge") or {};start=b.get("estimated_spoken_start_ms");replacement=next((t for t in m["turns"] if t["fixture"] in ("p03","p12")),None);end=(replacement or {}).get("first_attributed_ms")
            if start and end:row["full_interval"]=window(joined,start,end+500)
            if b:
                scheduled=b.get("scheduled_start_ms",0)
                last=scheduled+(b.get("scheduled_to_last_old_decoded_estimate_s") or 0)*1000
                row["old_stop_confounded_by_pre_notice_pause"]=last < (b.get("interrupt_message_ms") or 0)
            calls[label][tag]=row;details[label][tag]=m
        details[label]["negotiation"]=[e for e in trace if e.get("stage") in ("gesture_history_offer","playback_rewind_ack","fyp_retiring_source_floor")]
    assert ids and all(x==ids[0] for x in ids)
    INPUT.audit(calls,phases,FIX,out)
    write(out/"calls.json",calls);write(out/"metrics.json",details)
    cards(job)

def cards(job):
    out=job/"review";calls=read(out/"calls.json")
    phases=["warmup","pair-1","pair-2","pair-3","stress-early","stress-late"]
    cv2.setNumThreads(2)
    if not (out/"masked-key.json").exists():EV.visual_cards(out,calls)
    keyfile=out/"full-interval-key.json";keys=read(keyfile) if keyfile.exists() else {}
    for tag in phases[1:]:
        if tag not in keys:keys[tag]=random.SystemRandom().sample(list(calls),len(calls))
    write(keyfile,keys)
    scopes=[]
    for tag in phases[1:]:
        for j,a in enumerate(keys[tag]):
            c=calls[a][tag];start,end=INPUT.bounds(c);anchor=c['anchors'].get('spoken_interruption')
            origin=anchor if anchor is not None else 0.
            pts=[min(end,start+k*.25) for k in range(math.ceil((end-start)/.25)+1)]
            cap=cv2.VideoCapture(c['video']);assert cap.isOpened();last=-1.;frame=None
            for page in range(math.ceil(len(pts)/48)):
                chunk=pts[page*48:(page+1)*48];cols=8;cw,ch=120,220
                sheet=Image.new('RGB',(cols*cw,30+math.ceil(len(chunk)/cols)*ch),'#15212d');draw=ImageDraw.Draw(sheet)
                scope='relative to interruption' if anchor is not None else 'entire failed capture; relative to capture start; NO interruption anchor'
                draw.text((3,3),tag+' / '+chr(80+j)+' / '+scope,fill='white')
                for n,t in enumerate(chunk):
                    while last<t:
                        ok,frame=cap.read();assert ok,(tag,chr(80+j),t,last)
                        last=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                    x=n%cols*cw;y=30+n//cols*ch;roi=frame[8:794,156:612]
                    sheet.paste(Image.fromarray(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)).resize((110,190)),(x,y+20))
                    draw.text((x+2,y+2),f'{chr(80+j)} {t-origin:+.2f}s',fill='white')
                name=f'masked-full-{tag}-{chr(80+j)}-page{page+1:02d}.jpg';sheet.save(out/name,quality=94)
                scopes.append(dict(file=name,phase=tag,anonymous=chr(80+j),scope=scope,start_s=chunk[0],end_s=chunk[-1],sample_step_s=.25))
            cap.release()
    write(out/'anonymous-card-scope.json',scopes)
    print("Visual-first pass only; full pose preparation remains a separate CPU process.")
    print(json.dumps(dict(verified=read(out/"verified-export.json"),calls=sum(len(v) for v in calls.values()),masked_ready=True)))
def report(job):
    out=job/"review";assert (out/"blind-observations.json").exists(),"save blinded visual observations first"
    calls=read(out/"calls.json");details=read(out/"metrics.json");summary={};rows=[]
    for arm,phases in calls.items():
        summary[arm]={}
        for scope,names in [("formal",["pair-1","pair-2","pair-3"]),("holdout",["stress-early","stress-late"])]:
            group=[phases[n] for n in names];vals={k:[] for k in ["ordinary_voice","ordinary_picture","long_voice","long_picture","stop_old_voice","old_picture_replaced","recovery_voice","recovery_picture"]}
            for n,c in zip(names,group):
                ordinary=[t for t in c["turns"] if t["fixture"]=="p02"]
                rec=next(t for t in c["turns"] if t["fixture"] in ("p03","p12"))
                longer=next(t for t in c["turns"] if t["fixture"] in ("p10","p11"))
                vals["long_voice"].append(longer["first_decoded_voice_s"])
                vals["long_picture"].append(longer["first_attributed_presented_reply_s"])
                for t in ordinary:
                    vals["ordinary_voice"].append(t["first_decoded_voice_s"]);vals["ordinary_picture"].append(t["first_attributed_presented_reply_s"])
                vals["recovery_voice"].append(rec["first_decoded_voice_s"]);vals["recovery_picture"].append(rec["first_attributed_presented_reply_s"])
                b=c["barge"] or {};vals["stop_old_voice"].append(None if c.get("old_stop_confounded_by_pre_notice_pause") else b.get("spoken_to_last_old_decoded_estimate_s"));vals["old_picture_replaced"].append(b.get("spoken_to_next_distinct_picture_s"))
                rows.append(dict(arm=arm,call=n,complete=c["accepted"],ordinary_sound_s=[t["first_decoded_voice_s"] for t in ordinary],ordinary_picture_s=[t["first_attributed_presented_reply_s"] for t in ordinary],recovery_sound_s=rec["first_decoded_voice_s"],recovery_picture_s=rec["first_attributed_presented_reply_s"],old_voice_stop_estimate_s=b.get("spoken_to_last_old_decoded_estimate_s"),old_stop_pause_confounded=c.get("old_stop_confounded_by_pre_notice_pause"),full_interval=c.get("full_interval")))
            summary[arm][scope]=dict(complete=sum(x["accepted"] for x in group),calls=len(group),**{k:dict(median_s=median([x for x in v if x is not None]) if any(x is not None for x in v) else None,n=sum(x is not None for x in v)) for k,v in vals.items()})
    write(out/"summary.json",summary);write(out/"latencies.json",rows)
    flat=[]
    for arm,phases in calls.items():
        for phase,c in phases.items():
            for n,t in enumerate(c["turns"],1):
                flat.append(dict(arm=arm,call=phase,scope="warmup" if phase=="warmup" else "formal" if phase.startswith("pair-") else "held_out",turn=n,fixture=t["fixture"],input_sha256=t["input_sha256"],browser_media_pass=c["accepted"],first_decoded_voice_s=t["first_decoded_voice_s"],first_attributed_presented_reply_s=t["first_attributed_presented_reply_s"],trace_turn=t["trace_turn"]))
    with (out/"per-turn-latency.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps(dict(summary=summary,full_interval_rows=rows,visual_key=read(out/"masked-key.json"),full_key=read(out/"full-interval-key.json")),ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["prepare","cards"]);ap.add_argument("job",type=Path);a=ap.parse_args()
    {"prepare":prepare,"cards":cards,"report":report}[a.action](a.job.resolve())
