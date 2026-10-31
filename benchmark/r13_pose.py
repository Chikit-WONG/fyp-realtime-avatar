"""Measure short motion changes in the fixed r13 canvas using a public DWPose model on CPU.

Usage: python -m benchmark.r13_pose --video CLIP.webm --weights MODEL.onnx
       --windows WINDOWS.json --out MEASUREMENTS.json
Windows are named centres in seconds on the original recording clock. Never interpolate occluded wrists.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np

MODEL_SHA="724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"
POINTS={"nose":0,"left_wrist":9,"right_wrist":10}

def detect(net,frame):
    # Same crop as the source canvas render() for the immutable 352x608 test portrait.
    h,w=frame.shape[:2]
    assert (w,h)==(768,896),(w,h)
    height=h-110
    width=round(height*352/608)
    left=(w-width)//2
    avatar=frame[8:8+height,left:left+width].copy()
    # Mask only the source stamp corner in both variants; keep the face, hands and body.
    avatar[:int(np.ceil(height*32/608)),:int(np.ceil(width*32/352))]=0
    factor=384/(height*1.25)
    warp=np.float32([[factor,0,(288-width*factor)/2],[0,factor,(384-height*factor)/2]])
    image=cv2.warpAffine(avatar,warp,(288,384))
    normalized=(image.astype(np.float32)-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    net.setInput(np.ascontiguousarray(normalized.transpose(2,0,1)[None]))
    px,py=net.forward(["simcc_x","simcc_y"])
    result={}
    for name,j in POINTS.items():
        sx=px[0,j];sy=py[0,j]
        result[name]={"x":float((sx.argmax()*.5-warp[0,2])/factor/height),
                      "y":float((sy.argmax()*.5-warp[1,2])/factor/height),
                      "confidence":round(float(min(sx.max(),sy.max())),4)}
    gray=cv2.cvtColor(avatar,cv2.COLOR_BGR2GRAY)
    return result,dict(near_black_fraction=round(float((gray<10).mean()),4),intensity_sd=round(float(gray.std()),2))

def summarize(rows,threshold):
    results={}
    for key in POINTS:
        deltas=[]
        for previous,current in zip(rows,rows[1:]):
            a,b=previous["points"][key],current["points"][key]
            elapsed=current["actual_s"]-previous["actual_s"]
            if min(a["confidence"],b["confidence"])<threshold or not 0<elapsed<=.080:continue
            if min(a["y"],b["y"])<0 or max(a["y"],b["y"])>1:continue
            if min(a["x"],b["x"])<0 or max(a["x"],b["x"])>352/608:continue
            # Only adjacent 20 Hz sampling slots. A failed detection is left missing.
            move=math.hypot(a["x"]-b["x"],a["y"]-b["y"])
            deltas.append((move,current["actual_s"]))
        results[key]=dict(valid_steps=len(deltas),possible_steps=max(0,len(rows)-1),
            peak_fraction_height=round(max(deltas)[0],5) if deltas else None,
            peak_time_s=round(max(deltas)[1],3) if deltas else None,
            p95_fraction_height=round(float(np.percentile([d for d,t in deltas],95)),5) if deltas else None)
    return results

def measure(video,model,windows):
    assert hashlib.sha256(model.read_bytes()).hexdigest()==MODEL_SHA
    cv2.setNumThreads(3)
    net=cv2.dnn.readNetFromONNX(str(model));net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    cap=cv2.VideoCapture(str(video));assert cap.isOpened()
    # Seek once before the earliest window then follow actual video PTS. Do not compare distant frames.
    samples=sorted({round(t,4) for s in windows.values() for t in np.arange(max(0,s-0.75),s+0.751,.05)})
    assert samples
    cap.set(cv2.CAP_PROP_POS_MSEC,max(0,samples[0]-1)*1000)
    measured={};known={}
    ok,frame=cap.read()
    timestamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if ok else None
    previous=None
    for target in samples:
        while ok and timestamp<target:
            previous=(timestamp,frame)
            ok,frame=cap.read()
            timestamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if ok else None
        observation=previous if previous and (not ok or target-previous[0]<=timestamp-target) else ((timestamp,frame) if ok else None)
        if observation is None or abs(observation[0]-target)>.040:continue
        t,im=observation
        if t not in known:
            points,pixels=detect(net,im)
            known[t]=dict(actual_s=round(t,4),points=points,**pixels)
        measured[target]=dict(known[t],sample_s=target)
    cap.release()
    result={}
    for name,s in windows.items():
        requested=[round(t,4) for t in np.arange(max(0,s-.75),s+.751,.05)]
        rows=[measured[t] for t in requested if t in measured]
        result[name]=dict(centre_s=s,requested=len(requested),available=len(rows),rows=rows,metrics=summarize(rows,.35),
            near_black_samples=sum(row["near_black_fraction"]>.98 for row in rows))
    return dict(algorithm="DWPose on recorded avatar crop; displacement divided by avatar image height; 20 Hz sampling, confidence >=0.35",
                model_sha256=MODEL_SHA,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),windows=result)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ("video","weights","windows","out"):cli.add_argument("--"+flag,type=Path,required=True)
    opts=cli.parse_args()
    result=measure(opts.video,opts.weights,json.loads(opts.windows.read_text()))
    opts.out.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
