"""Exercise the r13 transport's real queue and the optional patch with CPU frames and PCM."""
import asyncio
import io
import json
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from engine.media import PcmAudioTrack,AvatarVideoTrack,SessionTransport

class Socket:
    async def send_text(self,payload):
        pass

async def trial(enabled, events, seconds=4):
    env={"DH_LIVEACT_PLAYBACK_PACING":"1","DH_AUDIO_INTERRUPT_MODE":"boundary","DH_AUDIO_INTERRUPT_FADE_MS":"100",
         "FYP_SHORT_INTERRUPT_TAIL":str(int(enabled))}
    with patch.dict(os.environ,env):
        audio=PcmAudioTrack()
        audio.put(np.full(48000*seconds,10000,dtype=np.int16).tobytes(),48000)
        import engine.media
        poster=Path(engine.media.__file__).resolve().parent/"assets/avatar.jpeg"
        video=AvatarVideoTrack(poster,clock=lambda:audio.position,audio=audio)
        image=io.BytesIO()
        Image.new("RGB",(32,32),"blue").save(image,format="JPEG")
        picture=image.getvalue()
        for i in range(81):video.put_jpeg(picture,i*50,i)
        video.begin_turn(0);video.start_speech(0)
        assert video._tick()
        transport=SessionTransport(Socket(),audio,video)
        transport._lead=.05
        duration=[]
        for event in events:
            transport._stop_speech({"type":event})
            duration.append(round(audio.queued*1000))
        tail=audio._buffer.copy()
        return {"events":events,"enabled":enabled,"queued_ms":duration,"tail_last_sample":int(tail[-1]) if len(tail) else None}

async def main():
    base=await trial(False,["interrupt"])
    fast=await trial(True,["interrupt","interrupt","cut_audio"])
    later=await trial(True,["cut_audio","interrupt","cut_audio"])
    ending=await trial(True,["cut_audio"])
    legacy=await trial(False,["cut_audio"])
    assert base["queued_ms"][0]>2000
    assert all(x<=80 for x in fast["queued_ms"]) and fast["tail_last_sample"]==0
    assert later["queued_ms"][0]>2000 and max(later["queued_ms"][1:])<=80
    assert ending["queued_ms"]==legacy["queued_ms"]
    print(json.dumps({"passed":True,"gpu_used":False,"scope":"Synthetic PCM and source pictures, actual r13 transport",
                      "cases":[base,fast,later,ending,legacy]}))

if __name__=="__main__":asyncio.run(main())
