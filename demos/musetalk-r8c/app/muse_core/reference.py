"""B-specific, SHA-bound static crop/mouth mask. No old A eye affine transform."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFilter

SOURCE_SHA='7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550'
CONFIG=dict(schema_version=1,reference_id='official_neutral_B',source_file_sha256=SOURCE_SHA,
    source_size=[1024,1536],output_size=[320,544],bbox=[84,62,210,207],
    mouth_ellipse=[136,169,34,28],feather_radius=1.5,
    geometry_review='agent_manual_B_geometry; actual_model_mask_quality_pending',
    silence_mouth_closed_reviewed=False)


def prepare(path):
    path=Path(path);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('B reference changed; do not reuse this ROI')
    original=Image.open(path).convert('RGB')
    if list(original.size)!=CONFIG['source_size']:raise ValueError('B reference dimensions differ')
    rgb=original.resize(tuple(CONFIG['output_size']),Image.Resampling.LANCZOS)
    mask=Image.new('L',rgb.size,0);draw=ImageDraw.Draw(mask)
    x,y,rx,ry=CONFIG['mouth_ellipse'];draw.ellipse((x-rx,y-ry,x+rx,y+ry),fill=255)
    mask=mask.filter(ImageFilter.GaussianBlur(CONFIG['feather_radius']))
    values=np.array(mask);x1,y1,x2,y2=CONFIG['bbox'];outside=values.copy();outside[y1:y2,x1:x2]=0
    if np.any(outside):raise ValueError('Mouth mask crosses reviewed face bbox')
    return np.asarray(rgb)[:,:,::-1].copy(),values


def write_review(path,out):
    out=Path(out);out.mkdir(exist_ok=False,parents=True)
    source,mask=prepare(path);rgb=Image.fromarray(source[:,:,::-1]);overlay=rgb.convert('RGBA')
    tint=Image.new('RGBA',rgb.size,(255,0,0,0));tint.putalpha(Image.fromarray(mask//3))
    overlay=Image.alpha_composite(overlay,tint);draw=ImageDraw.Draw(overlay)
    draw.rectangle(CONFIG['bbox'],outline=(0,255,0,255),width=1)
    rgb.save(out/'B-static-320x544.png');Image.fromarray(mask).save(out/'B-mouth-mask.png');overlay.convert('RGB').save(out/'B-ROI-review.png')
    record={**CONFIG,'source_pixel_sha256':hashlib.sha256(source.tobytes()).hexdigest(),
        'mask_pixel_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),
        'scope':'Only B-specific spatial ROI preparation. No MuseTalk inference, face detector, generated closure or quality approval.'}
    (out/'B-reference.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8',newline='\n')
    return record
