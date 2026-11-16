import os
from types import SimpleNamespace
from engine import app,avatar_actions as actions,media
arm=os.environ['FYP_R13_ARM']
assert arm in ('A','V','W')
assert os.environ['DH_ACTION_RELEASE_STAGES']=='1'
assert [p['stages'] for p in actions.plan_phases(SimpleNamespace(STEADY_CHUNK_SEC=.8),actions.GESTURES['think'])]==[2,1]
assert hasattr(actions,'resolve_reply_motion')==False
assert not hasattr(media,'owned_avatar')
if arm in ("V","W"):
    
    import asyncio,io,json,os
    from unittest.mock import AsyncMock,patch
    import numpy as np
    from PIL import Image
    from pathlib import Path
    from engine import media
    async def exercise(short):
     env={"DH_LIVEACT_PLAYBACK_PACING":"1","DH_AUDIO_INTERRUPT_MODE":"boundary",
          "FYP_SHORT_INTERRUPT_TAIL":str(int(short))}
     with patch.dict(os.environ,env):
      audio=media.PcmAudioTrack();video=media.AvatarVideoTrack(Path(media.__file__).parent/"assets/avatar.jpeg",
                                                              clock=lambda:audio.position,audio=audio)
      transport=media.SessionTransport(AsyncMock(),audio,video,interruption_only=True)
      assert transport._interruption_only and transport.idle_pacer
      image=io.BytesIO();Image.new("RGB",(32,32),"blue").save(image,format="JPEG")
      video.set_run_id("cpu-acoustic-cut")
      for i in range(81):video.put_jpeg(image.getvalue(),i*50,i)
      video._spoken_once=True;video.set_continuous_handoff(False)
      video.begin_turn(0);video.start_speech(0);assert video._tick()
      audio.put(np.full(48000*4,10000,dtype=np.int16).tobytes(),48000)
      transport._reply_committed=True;transport._lead=.05
      async def event(kind):
       await transport.send_text(json.dumps(dict(type=kind,turn_seq=2,idle_from_ms=4100)))
       return round(audio.queued*1000)
      first=await event("interrupt")
      assert video._continuous_handoff and transport.idle_pacer is not None
      later=[await event(kind) for kind in ("cut_audio","interrupt","avatar_stopped")]
      if short:
       assert 0<first<=80 and all(v<=first for v in later)
       assert not len(audio._buffer) or audio._buffer[-1]==0
      else:assert first>2000
      return dict(first_retained_audio_ms=first,after_later_notifications_ms=later,
                  video_interrupt_handoff=True)
    async def main():
     before=await exercise(False);after=await exercise(True)
     print(json.dumps(dict(passed=True,before=before,after=after,entry="SessionTransport.send_text",
                           synthetic_pcm=True,real_gpu_generation=False)))
    asyncio.run(main())
import json
worker_env=json.loads(os.environ['DH_CPU_WORKER_ENV_JSON'])
assert worker_env['LIVEACT_PLAYBACK_REWIND_JOURNAL_HOST']==('1' if arm=='W' else '0')
assert worker_env['LIVEACT_PLAYBACK_REWIND_JOURNAL_MB']==('32768' if arm=='W' else '8192')
print("FYP_TRANSITION_CONTRACT_OK",arm)
