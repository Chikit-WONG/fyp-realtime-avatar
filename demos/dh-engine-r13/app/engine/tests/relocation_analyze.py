"""Offline source-frame relocation measurements and contact sheets."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image, ImageDraw
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--avatar',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    root=args.directory
    frames=json.loads((root/'frames.json').read_text())
    events=json.loads((root/'events.json').read_text())
    detector=MTCNN(image_size=160,margin=8,post_process=True,device='cpu')
    net=InceptionResnetV1(pretrained=None,classify=True,num_classes=8631).eval()
    net.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
    net.classify=False
    with torch.inference_mode():
        reference=detector(Image.open(args.avatar).convert('RGB'))
        if reference is None:raise ValueError('original face not detected')
        embedding=torch.nn.functional.normalize(net(reference[None]),dim=1)
        measurements=[]
        for row in frames[::8]:
            path=root/'frames'/f"{row['index']:07d}.jpg"
            image=Image.open(path).convert('RGB')
            boxes, _=detector.detect(image)
            face=detector(image)
            if boxes is None or face is None:
                measurements.append({**row,'face_missing':True});continue
            box=boxes[0];w,h=image.size
            vector=torch.nn.functional.normalize(net(face[None]),dim=1)
            measurements.append({**row,'cx':float((box[0]+box[2])/2/w),
                'cy':float((box[1]+box[3])/2/h),'width':float((box[2]-box[0])/w),
                'height':float((box[3]-box[1])/h),'cosine':float((embedding*vector).sum())})
    requests=[e for e in events if e['kind']=='request']
    anchors=[e for e in events if e['kind']=='state' and e['result']['status']=='anchored']
    windows=[]
    if requests:windows.append(('before_move',requests[0]['generated_frames']-60,requests[0]['generated_frames']))
    for e in anchors:
        end=e['result']['end_index']
        windows.append((e['result']['command_id']+'-hold',end+40,end+120))
    gesture=next((e for e in events if e['kind']=='gesture_after_move'),None)
    if gesture:windows.append(('after_gesture',gesture['generated_frames']+80,gesture['generated_frames']+140))
    summary={'method':'MTCNN face box + FaceNet VGGFace2; every eighth source frame; diagnostic only',
             'windows':{},'samples':len(measurements),'missing_faces':sum(bool(r.get('face_missing')) for r in measurements)}
    for label,start,end in windows:
        rows=[r for r in measurements if start<=r['index']<end and not r.get('face_missing')]
        if rows:
            summary['windows'][label]={'first_index':start,'end_index':end,'samples':len(rows),**{
                key:{'median':statistics.median(r[key] for r in rows),
                     'min':min(r[key] for r in rows),'max':max(r[key] for r in rows)}
                for key in ('cx','cy','width','height','cosine')}}
    # Keep the process and settled frames visible together; labels identify
    # actual source records and do not imply target success.
    selected=frames[::max(1,len(frames)//24)][:24]
    sheet=Image.new('RGB',(6*240,4*440),'white');draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(selected):
        image=Image.open(root/'frames'/f"{row['index']:07d}.jpg").convert('RGB')
        image.thumbnail((240,410))
        x,y=(i%6)*240,(i//6)*440
        sheet.paste(image,(x,y));draw.text((x+3,y+414),f"index={row['index']} PTS={row['pts_ms']}ms",fill='black')
    sheet.save(root/'contact-sheet.jpg',quality=92)
    (root/'measurements.json').write_text(json.dumps(measurements,indent=2))
    (root/'visual-summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
