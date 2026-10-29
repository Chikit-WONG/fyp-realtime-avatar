"""Explicit CPU dependency/cache gate; never downloads or allocates a GPU."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
CORE_SOURCES=('musetalk/models/vae.py','musetalk/models/unet.py','musetalk/utils/audio_processor.py')
SOURCE_SHA256={'musetalk/models/vae.py':'6ecde3f4417178d8a9de5ed6045e2a4832efa65189b10b0672cab68efe529d32',
    'musetalk/models/unet.py':'05d5dadfde2e726b61d8387a4876336d4dcacc696636e8dcfec69863ce819256',
    'musetalk/utils/audio_processor.py':'b7b62f3daa99678576138bf581a6394a10d346571a2530a760d1299ffd622b81'}
DEPENDENCIES=('numpy','PIL','scipy','soundfile','torch','torchvision','cv2','diffusers','transformers','einops')


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def inspect(model_root,source_root,*,rehash=False,imports=False):
    manifest=json.loads((HERE/'weights.json').read_text());rows=[]
    for expected in manifest['files']:
        path=model_root/expected['path']
        if not path.is_file() or path.is_symlink() or path.stat().st_size!=expected['size']:
            raise ValueError('Missing or changed cached core file: '+expected['path'])
        row=dict(path=expected['path'],size=path.stat().st_size)
        if rehash:
            row['sha256']=digest(path)
            if row['sha256']!=expected['sha256']:raise ValueError('Cached core weight SHA differs: '+expected['path'])
        rows.append(row)
    sources=[]
    for name in CORE_SOURCES:
        path=source_root/name
        if not path.is_file() or path.is_symlink():raise ValueError('Missing official core source: '+name)
        actual=digest(path)
        if actual!=SOURCE_SHA256[name]:raise ValueError('Official core source bytes differ from reviewed cache: '+name)
        sources.append(dict(path=name,sha256=actual))
    versions={}
    if imports:
        # Must be launched in the actual target Conda before the GPU phase.
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU import gate requires explicitly empty CUDA_VISIBLE_DEVICES')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        for name in DEPENDENCIES:
            module=importlib.import_module(name);versions[name]=str(getattr(module,'__version__','available'))
        import torch
        if torch.cuda.is_initialized():raise ValueError('CPU preflight unexpectedly initialized CUDA')
        sys.path.insert(0,str(source_root))
        for name in ('musetalk.models.vae','musetalk.models.unet','musetalk.utils.audio_processor'):importlib.import_module(name)
        if torch.cuda.is_initialized():raise ValueError('Core imports unexpectedly initialized CUDA')
    return dict(schema_version=1,model_root=str(model_root),source_root=str(source_root),weights=rows,
        sources=sources,fresh_weight_sha256_verified=rehash,target_cpu_imports_verified=imports,
        dependency_versions=versions,python_prefix=sys.prefix,gpu_used=False,
        scope='Core inference only. No DWPose, S3FD, face-parser, TensorFlow or training packages are imported. This is not a GPU/model-quality pass.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-root',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--rehash',action='store_true');p.add_argument('--imports',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.out.is_symlink():raise ValueError('Use a new preflight output')
    value=inspect(a.model_root,a.source_root,rehash=a.rehash,imports=a.imports)
    a.out.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(out=str(a.out),fresh_weight_sha256_verified=a.rehash,target_cpu_imports_verified=a.imports,gpu_used=False)))


if __name__=='__main__':main()
