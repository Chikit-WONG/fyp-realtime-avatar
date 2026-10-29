"""Pad only encoder input; playable PCM and emitted frame count stay unchanged."""
import subprocess
import numpy as np
import torch

def resample_audio_features(audio,sr,fps):
    mono=audio.mean(dim=0).float().numpy()
    if mono.size==0 or not np.isfinite(mono).all():raise ValueError('Invalid speech samples')
    # ffmpeg atempo can discard extremely short input on flush. Wav2vec's
    # convolution also requires a nonempty receptive field.
    mono=np.pad(mono,(0,max(0,int(sr*.25)-mono.size)))
    result=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(sr),'-ac','1','-i','pipe:0',
        '-af',f'atempo={25/fps}','-ar','16000','-ac','1','-f','f32le','pipe:1'],
        input=mono.astype('<f4').tobytes(),capture_output=True,check=True)
    samples=np.frombuffer(result.stdout,dtype='<f4').copy()
    samples=np.pad(samples,(0,max(0,1600-len(samples))))
    return torch.from_numpy(samples).unsqueeze(0)*3.0,16000
