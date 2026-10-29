import os,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(root/'envs/liveact/bin')+os.pathsep+os.environ['PATH']
from audio_features import resample_audio_features
for count in (1,160,480,1600,16000):
    samples,rate=resample_audio_features(torch.zeros(1,count),16000,20)
    assert rate==16000 and samples.shape[1]>=1600 and torch.isfinite(samples).all()
    print('short audio input',count,'encoder samples',samples.shape[1])
print('Actual ffmpeg short audio boundary checks passed')
