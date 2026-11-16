"""Local synthetic calibration using gateway tracks/fanout, never a model worker."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import io
import logging
from pathlib import Path

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
import numpy as np
from PIL import Image
import uvicorn

from engine.fanout import Fanout
from engine.media import AvatarVideoTrack, PcmAudioTrack
from .calibrate_joint_capture import reference


def make_tracks(lead_ms):
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(Path(__file__).resolve().parents[2] / 'assets/avatar.jpeg',
                             clock=lambda: audio.position, audio=audio)
    video.set_run_id('capture-calibration')
    for index in range(160):
        data = io.BytesIO()
        image = np.full((608, 352, 3), 40 + index % 150, dtype=np.uint8)
        Image.fromarray(image).save(data, format='JPEG')
        # Actual AvatarVideoTrack stamps each selected source when DH_AV_TRACE=1.
        video.put_jpeg(data.getvalue(), index * 50, index)
    video.begin_turn(0)
    video.start_speech(lead_ms / 1000)
    audio.put(reference().tobytes(), 16000)
    return audio, video


def application(lead_ms):
    peers = set()
    resources = []

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await asyncio.gather(*(peer.close() for peer in peers))
        await asyncio.gather(*(fanout.close() for fanout in resources))

    app = FastAPI(lifespan=lifespan)

    @app.post('/offer')
    async def offer(request: Request):
        if peers:
            raise HTTPException(status_code=409, detail='Only one calibration peer is allowed')
        payload = await request.json()
        peer = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        peers.add(peer)
        audio, video = make_tracks(lead_ms)
        fanouts = [Fanout(audio), Fanout(video)]
        resources.extend(fanouts)
        for fanout in fanouts:
            peer.addTrack(fanout.subscribe())
        await peer.setRemoteDescription(RTCSessionDescription(sdp=payload['sdp'], type=payload['type']))
        await peer.setLocalDescription(await peer.createAnswer())
        return dict(sdp=peer.localDescription.sdp, type=peer.localDescription.type)

    @app.get('/')
    async def index():
        return HTMLResponse('<!doctype html><title>Native capture calibration</title>')

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18089)
    parser.add_argument('--lead-ms', type=float, default=0)
    parser.add_argument('--duration-sec', type=float, default=30,
                        help='Bound the standalone diagnostic server lifetime')
    args = parser.parse_args()
    if not 0 <= args.lead_ms <= 200:
        parser.error('lead must be in [0, 200]ms')
    if not 15 <= args.duration_sec <= 120:
        parser.error('duration must be in [15, 120] seconds')
    # No external addresses, models, gateway sessions, or runtime monkeypatches.
    logging.basicConfig(level=logging.INFO)
    async def run():
        server = uvicorn.Server(uvicorn.Config(application(args.lead_ms), host='127.0.0.1',
                                               port=args.port, log_level='warning'))
        task = asyncio.create_task(server.serve())
        try:
            await asyncio.wait_for(asyncio.shield(task), args.duration_sec)
        except asyncio.TimeoutError:
            server.should_exit = True
            await task
    asyncio.run(run())


if __name__ == '__main__':
    main()
