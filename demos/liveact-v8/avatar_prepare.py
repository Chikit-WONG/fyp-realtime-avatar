"""Fixed-avatar alignment, hash-bound to the explicitly inspected portrait."""
import hashlib,json
import cv2
import numpy as np

def prepare(root):
    path=root/'assets/avatar.png'
    config=json.loads((root/'deployment/avatar_alignment.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=config['sha256']:
        raise ValueError('Avatar changed: review face alignment before GPU inference')
    image=cv2.imread(str(path));h,w=image.shape[:2]
    if (w,h)!=(config['width'],config['height']):raise ValueError('Avatar dimensions changed')
    left,right=np.asarray(config['eyes'],dtype=np.float32)
    dx,dy=right-left
    if not min(w,h)*.10<np.linalg.norm(right-left)<min(w,h)*.60:
        raise ValueError('Implausible eye distance')
    source=np.asarray([left,right,left+[-dy,dx]],dtype=np.float32)
    target=np.asarray([[76,80],[180,80],[76,184]],dtype=np.float32)
    transform=cv2.getAffineTransform(source,target)
    crop=cv2.warpAffine(image,transform,(256,256),borderMode=cv2.BORDER_REFLECT_101)
    inverse=cv2.invertAffineTransform(transform)
    mask=np.zeros((256,256),np.float32)
    cv2.ellipse(mask,(128,182),(78,65),0,0,360,1,-1)
    mask=cv2.GaussianBlur(mask,(31,31),0)
    full_mask=cv2.warpAffine(mask,inverse,(w,h))[...,None]
    return image,crop,inverse,full_mask,config

def composite(image,face,inverse,mask):
    h,w=image.shape[:2]
    generated=cv2.warpAffine(face,inverse,(w,h))
    return (generated*mask+image*(1-mask)).clip(0,255).astype('uint8')
