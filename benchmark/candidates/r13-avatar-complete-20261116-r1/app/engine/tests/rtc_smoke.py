"""Real aiortc loopback smoke check for a running mock gateway."""
from __future__ import annotations

import asyncio
import json
import sys
from fractions import Fraction

import numpy as np
import websockets
from aiortc import AudioStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame


class Microphone(AudioStreamTrack):
    def __init__(self) -> None:
        super().__init__()
        self.pts = 0

    async def recv(self) -> AudioFrame:
        await asyncio.sleep(0.02)
        frame = AudioFrame.from_ndarray(np.zeros((1, 960), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 48_000
        frame.pts = self.pts
        frame.time_base = Fraction(1, 48_000)
        self.pts += 960
        return frame


async def gathering_complete(peer: RTCPeerConnection) -> None:
    if peer.iceGatheringState == "complete":
        return
    ready = asyncio.Event()

    @peer.on("icegatheringstatechange")
    def changed() -> None:
        if peer.iceGatheringState == "complete":
            ready.set()

    await asyncio.wait_for(ready.wait(), timeout=15)


async def main() -> None:
    peer = None
    received = {}
    try:
        url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:18080/ws"
        async with websockets.connect(url) as socket:
            hello = json.loads(await socket.recv())
            assert hello["type"] == "hello"
            servers = [RTCIceServer(**server) for server in hello.get("ice_servers", [])]
            peer = RTCPeerConnection(RTCConfiguration(iceServers=servers))

            @peer.on("track")
            def track_available(track) -> None:
                received[track.kind] = asyncio.create_task(track.recv())

            peer.addTrack(Microphone())
            peer.addTransceiver("video", direction="recvonly")
            await peer.setLocalDescription(await peer.createOffer())
            await gathering_complete(peer)
            await socket.send(json.dumps({"type": "offer", "sdp": peer.localDescription.sdp}))
            while peer.remoteDescription is None:
                message = json.loads(await socket.recv())
                if message.get("type") == "answer":
                    await peer.setRemoteDescription(RTCSessionDescription(message["sdp"], "answer"))
            deadline = asyncio.get_running_loop().time() + 15
            while set(received) != {"audio", "video"}:
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError(f"missing remote tracks: {set(received)}")
                await asyncio.sleep(0.05)
            audio, video = await asyncio.gather(received["audio"], received["video"])
            assert audio.sample_rate == 48_000
            assert video.height > video.width
            print(f"received audio={audio.sample_rate}Hz video={video.width}x{video.height}")
    finally:
        if peer is not None:
            await peer.close()


if __name__ == "__main__":
    asyncio.run(main())
