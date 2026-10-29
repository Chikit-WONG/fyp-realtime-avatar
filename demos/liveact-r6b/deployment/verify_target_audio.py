"""Job-bound CPU-only exact decoder/resampler gate in the actual native Conda."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import wave

from audio_snapshot import (KEY,MODE,SnapshotState,SnapshotError,pcm16_to_tensor,prepare_plan_audio)
from patch_demo import DEMO_SHA256,transform_demo_source

AUDIO_SHA256='66ed1a15d83c8cbbd83aaa5e99f001857d806c18972c4c79924e53b12d737405'


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--job-id',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--audio-features',type=Path,required=True)
    parser.add_argument('--demo',type=Path,required=True);args=parser.parse_args()
    root=args.root
    assert root==Path(os.environ['FYP_MANUAL_ROOT']) and root.name=='fyp-liveact-r6b-experience-20261025-r8'
    assert args.job_id==os.environ['SLURM_JOB_ID'] and re.fullmatch('[1-9][0-9]*',args.job_id)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    out=root/'results'/args.job_id
    assert args.out==out/'audio-snapshot-equivalence.json' and out.is_dir() and not out.is_symlink()
    assert not args.out.exists()
    manifest=json.loads((root/'deployment-manifest.json').read_text())
    assert manifest['root']==str(root)
    entries={x['path']:x['sha256'] for x in manifest['files']}
    assert sha(json.dumps(entries,sort_keys=True,separators=(',',':')).encode())==manifest['payload_sha256']
    assert manifest['payload_sha256']==os.environ['FYP_MANUAL_PAYLOAD_SHA256']
    modules={}
    for name in ('audio_snapshot.py','patch_demo.py','verify_target_audio.py'):
        path=root/'deployment'/name
        assert path.is_file() and not path.is_symlink()
        modules[name]=sha(path.read_bytes());assert entries['deployment/'+name]==modules[name]
    assert args.audio_features==Path('/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3/deployment/audio_features.py')
    assert args.demo==args.audio_features.parents[1]/'source/LiveAct/demo.py'
    assert sha(args.audio_features.read_bytes())==AUDIO_SHA256 and sha(args.demo.read_bytes())==DEMO_SHA256
    prefix=Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs/liveact')
    assert Path(os.environ['FYP_CONDA_ROOT'])/'liveact'==prefix
    assert Path(sys.prefix).resolve()==prefix and Path(sys.base_prefix).resolve()==prefix
    assert Path(sys.executable).resolve().is_relative_to(prefix) and (prefix/'conda-meta/history').is_file()
    import numpy as np
    import torch
    import torchaudio
    assert not torch.cuda.is_initialized()
    values=np.arange(-32768,32768,dtype='<i2');pcm=values.tobytes()
    raw=io.BytesIO()
    with wave.open(raw,'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(48000);f.writeframes(pcm)
    reference,rate=torchaudio.load(io.BytesIO(raw.getvalue()),normalize=True)
    candidate,rate2=pcm16_to_tensor(pcm)
    assert rate==rate2==48000 and reference.device.type==candidate.device.type=='cpu'
    equal=torch.equal(reference,candidate);error=(reference-candidate).abs().max().item()
    assert equal and error==0
    spec=importlib.util.spec_from_file_location('pinned_original_audio_features',args.audio_features)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original_resampled,resample_rate=module.resample_audio_features(reference,48000,20)
    memory_resampled,resample_rate2=module.resample_audio_features(candidate,48000,20)
    resample_equal=torch.equal(original_resampled,memory_resampled)
    resample_error=(original_resampled-memory_resampled).abs().max().item()
    assert resample_rate==resample_rate2==16000 and resample_equal and resample_error==0
    transformed=transform_demo_source(args.demo.read_bytes())  # Full AST inversion and hash gate.
    bad_rejected=False
    try:prepare_plan_audio({},SnapshotState('a'*32,'b'*64,'c'*64,180,'initial.wav'))
    except SnapshotError:bad_rejected=True
    assert bad_rejected and not torch.cuda.is_initialized()
    report={'schema_version':1,'job_id':args.job_id,'root':str(root),'hostname':socket.gethostname(),
        'payload_sha256':manifest['payload_sha256'],'source_sha256':modules,
        'passed':True,'gpu_used':False,'torch_cuda_initialized':False,
        'torch_version':torch.__version__,'torchaudio_version':torchaudio.__version__,
        'conda_prefix':str(prefix),'transformed_demo_sha256':sha(transformed),
        'tensor_equal':equal,'max_abs_error':error,'tensor_shape':list(candidate.shape),
        'tensor_sha256':sha(candidate.numpy().tobytes()),'normalization':'PCM16 /32768.0 float32, mono48k',
        'resample_equal':resample_equal,'resample_max_abs_error':resample_error,
        'resample_shape':list(memory_resampled.shape),'resample_sha256':sha(memory_resampled.numpy().tobytes()),
        'original_audio_features_sha256':AUDIO_SHA256,'original_demo_sha256':DEMO_SHA256,
        'initial_branch_unchanged':True,'nonstream_branch_unchanged':True,
        'bad_snapshot_rejected_without_fallback':bad_rejected,'finished_epoch':time.time(),
        'scope':'Actual Conda CPU exact-equivalence gate; not an inference speed or video-quality result'}
    with args.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps({'job_id':args.job_id,'passed':True,'gpu_used':False,'out':str(args.out)}))


if __name__=='__main__':main()
