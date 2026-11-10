"""Blinded post-answer scans covering each full fifteen-second observation."""
from pathlib import Path
import argparse,importlib.util,json,math
import cv2,numpy as np
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent;W=H.parents[1]

def read(p):return json.loads(p.read_text(encoding="utf8"))
def scan(path,bounds):
    cap=cv2.VideoCapture(path);assert cap.isOpened();lo,hi=bounds
    cap.set(cv2.CAP_PROP_POS_MSEC,max(0,lo-.5)*1000)
    rows=[];small=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if t>hi+.02:break
        if t<lo-.05:continue
        roi=im[8:794,156:612];thumb=cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(112,196)).astype(np.float32)
        thumb[:12,:12]=0
        rows.append((t,cv2.resize(roi,(100,172))));small.append(thumb[9:186,8:105])
    cap.release();deltas=[]
    for i in range(1,len(rows)):
        if .005<rows[i][0]-rows[i-1][0]<=.1:deltas.append((float(np.mean(np.abs(small[i]-small[i-1]))/255),i))
    peaks=[]
    for value,i in sorted(deltas,reverse=True):
        if all(abs(rows[i][0]-rows[j][0])>.35 for _,j in peaks):peaks.append((value,i))
        if len(peaks)==3:break
    return rows,peaks

def main(job):
    out=job/"review";calls=read(out/"calls.json");keys=read(out/"full-interval-key.json");report={}
    cv2.setNumThreads(2)
    for phase,order in keys.items():
        sheet=Image.new("RGB",(1060,210*len(order)*2),"#15212d");draw=ImageDraw.Draw(sheet)
        for j,arm in enumerate(order):
            c=calls[arm][phase]
            for k,name in enumerate(("after_normal","after_replacement")):
                y=(2*j+k)*210;draw.text((5,y+2),f"{phase} | {chr(80+j)} | {name} | largest adjacent changes, then full tail",fill="white")
                bounds=c.get("quiet_observations_s",{}).get(name)
                if bounds is None:
                    draw.text((5,y+30),"15-second observation not available",fill="white");continue
                rows,peaks=scan(c["video"],bounds);lo,hi=bounds
                ledger=[]
                for n,(v,i) in enumerate(peaks):
                    for z,idx in enumerate((i-1,i)):
                        x=(2*n+z)*106+5;t,im=rows[idx];sheet.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),(x,y+20));draw.text((x,y+193),f"{t-lo:+.2f}s",fill="white")
                    ledger.append(dict(luma_fraction=v,before=rows[i-1][0],after=rows[i][0]))
                for n,offset in enumerate((0,5,10,15)):
                    t,im=min(rows,key=lambda z:abs(z[0]-lo-offset));x=640+n*105
                    sheet.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),(x,y+20));draw.text((x,y+193),f"{t-lo:+.2f}s",fill="white")
                report.setdefault(arm,{}).setdefault(phase,{})[name]=dict(bounds=bounds,frames=len(rows),peaks=ledger)
        sheet.save(out/f"masked-quiet-{phase}.jpg",quality=95)
    (out/"quiet-visual.json").write_text(json.dumps(report,indent=2)+"\n")
    print('Blinded fifteen-second answer-tail cards saved.')
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("job",type=Path);main(ap.parse_args().job.resolve())
