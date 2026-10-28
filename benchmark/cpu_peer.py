"""Synthetic WebRTC peer for transport calibration only; no avatar/model result."""
import argparse,asyncio,math,time
from fractions import Fraction
import av,numpy as np
from aiortc import RTCPeerConnection,RTCSessionDescription,MediaStreamTrack
from fastapi import FastAPI,Request

def create_app():
    app=FastAPI();peers=set()
    class State:
        def __init__(self):self.last_voice=0;self.respond_until=0;self.armed=False;self.frames_in=0
    class Audio(MediaStreamTrack):
        kind='audio'
        def __init__(self,state):super().__init__();self.state=state;self.start=time.monotonic();self.index=0
        async def recv(self):
            await asyncio.sleep(max(0,self.start+self.index/24000-time.monotonic()))
            now=time.monotonic();s=self.state
            # Five seconds leave enough audio to interrupt after the client's
            # two-second trigger. This duration is calibration-only.
            if s.armed and now-s.last_voice>.2:s.respond_until=now+5;s.armed=False
            samples=np.arange(self.index,self.index+480)
            signal=.15*np.sin(2*np.pi*440*samples/24000) if now<s.respond_until else np.zeros(480)
            frame=av.AudioFrame.from_ndarray((signal*32767).astype(np.int16)[None],format='s16',layout='mono');frame.sample_rate=24000;frame.pts=self.index;frame.time_base=Fraction(1,24000);self.index+=480;return frame
    class Video(MediaStreamTrack):
        kind='video'
        def __init__(self,state):super().__init__();self.state=state;self.start=time.monotonic();self.index=0
        async def recv(self):
            await asyncio.sleep(max(0,self.start+self.index/25-time.monotonic()))
            import cv2
            frame=np.zeros((360,640,3),np.uint8);frame[:]=(25,55,85)
            x=(self.index*7)%560;frame[100:180,x:x+80]=(50,220,100)
            cv2.putText(frame,'CPU ONLY - NOT AVATAR',(20,45),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            cv2.putText(frame,f'Frame {self.index} | Video input {self.state.frames_in}',(20,300),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
            result=av.VideoFrame.from_ndarray(frame,format='rgb24');result.pts=self.index*3600;result.time_base=Fraction(1,90000);self.index+=1;return result
    async def consume(track,state):
        try:
            while True:
                frame=await track.recv()
                if track.kind=='audio':
                    data=frame.to_ndarray();scale=32768 if np.issubdtype(data.dtype,np.integer) else 1
                    if np.sqrt(np.mean((data.astype(np.float32)/scale)**2))>.02:state.last_voice=time.monotonic();state.armed=True;state.respond_until=0
                else:state.frames_in+=1
        except Exception:pass
    @app.post('/webrtc/offer')
    async def offer(request:Request):
        data=await request.json();pc=RTCPeerConnection();peers.add(pc);state=State();tasks=[]
        @pc.on('track')
        def track(track):tasks.append(asyncio.create_task(consume(track,state)))
        @pc.on('datachannel')
        def datachannel(channel):
            @channel.on('message')
            def message(message):
                if channel.readyState=='open':channel.send('{"type":"calibration_only","model_loaded":false}')
        @pc.on('connectionstatechange')
        async def connection():
            if pc.connectionState in ('closed','failed'):
                for task in tasks:task.cancel()
                peers.discard(pc)
                if pc.connectionState=='failed':await pc.close()
        await pc.setRemoteDescription(RTCSessionDescription(sdp=data['sdp'],type=data['type']))
        pc.addTrack(Audio(state));pc.addTrack(Video(state));await pc.setLocalDescription(await pc.createAnswer())
        return {'sdp':pc.localDescription.sdp,'type':pc.localDescription.type}
    @app.on_event('shutdown')
    async def shutdown():await asyncio.gather(*(pc.close() for pc in list(peers)))
    return app
def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18381);args=p.parse_args()
    import uvicorn
    uvicorn.run(create_app(),host='127.0.0.1',port=args.port)
if __name__=='__main__':main()
