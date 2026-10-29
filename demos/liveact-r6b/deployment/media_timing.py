"""Public LiveAct VAE block lengths: first 6 latents -> 21 frames, then 32."""
import math

def frame_count(duration,fps):return max(1,math.ceil(duration*fps-1e-8))

def chunks_for_audio(duration,fps,first_latents=6,next_latents=8,stride=4):
    first=(first_latents-1)*stride+1
    return 1+math.ceil(max(0,frame_count(duration,fps)-first)/(next_latents*stride))
