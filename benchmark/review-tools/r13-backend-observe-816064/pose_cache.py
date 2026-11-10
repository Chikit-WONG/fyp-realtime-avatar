"""CPU pose samples for closed browser captures, including the full handoff interval."""
import argparse,gzip,hashlib,importlib.util,json,math,sys
from pathlib import Path
H=Path(__file__).resolve().parent;W=H.parents[1];sys.path.insert(0,str(W/"fyp-realtime-avatar"))
from benchmark.r13_handoff import session
from benchmark.r13_gestures import observations
from benchmark.r13_pose import measure
FIX=W/"deployment/r13-backend-observe-20261109-r1/payload/fixtures"
WEIGHT=W/"experiments/r13-pose-handoff/dw-ll_ucoco_384.onnx"
def windows(m,anchors):
    out={k:v for k,v in anchors.items() if v is not None}
    b=m.get("barge") or {};start=b.get("estimated_spoken_start_ms");rec=next((t for t in m["turns"] if t["fixture"] in ("p03","p12")),None);end=(rec or {}).get("first_attributed_ms")
    if start is not None and end is not None and end>start:
        first=(start-m["recording_origin_ms"])/1000
        last=(end-m["recording_origin_ms"])/1000+.5
        for n in range(math.ceil((last-first)/1.25)+1):out[f"full_handoff_{n:02d}"]=min(first+1.25*n,last)
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument("step",type=Path);p=a.parse_args().step.resolve();assert (p/"step-complete.json").is_file()
    job=p.parent;label=p.name.rsplit("-",1)[-1];out=job/"review/pose-cache";out.mkdir(parents=True,exist_ok=True)
    trace=[json.loads(x) for x in gzip.open(p/"trace.jsonl.gz","rt",encoding="utf8")]
    for folder in sorted((p/"captures").glob("*")):
        if folder.name=="warmup":continue
        metric=next(folder.glob("[0-9]*.json"));video=next(folder.glob("*.webm"));d=json.loads(metric.read_text());m=session(metric,trace,FIX)
        obs=observations(d,m,trace);dest=out/f"{label}-{folder.name}.json"
        if dest.exists():
            assert json.loads(dest.read_text())["video_sha256"]==hashlib.sha256(video.read_bytes()).hexdigest()
        else:
            result=measure(video,WEIGHT,windows(m,obs["anchors"]));dest.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({"pose_cached":folder.name,"CPU_only":True}),flush=True)
if __name__=="__main__":main()
