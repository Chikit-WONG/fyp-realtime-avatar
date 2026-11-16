"""Real-worker relocation replay. Run against an isolated worker only."""
from __future__ import annotations
import argparse
import asyncio
import audioop
import hashlib
import json
import logging
from pathlib import Path
import time
import wave

import engine
from engine import agent_shot, avatar_scene
from engine.tests.motion_eval.replay import upload_avatar
from server.avatar.live import AvatarLive, AvatarUnavailable
from server.avatar.liveact_client import LiveActClient, FRAME_HEADER, FRAME_HEADER_SIZE, FRAME_END_INDEX


def pcm24(path):
    with wave.open(str(path), 'rb') as wav:
        raw = wav.readframes(wav.getnframes())
        width, channels, rate = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
    if width != 2:
        raw = audioop.lin2lin(raw, width, 2)
    if channels == 2:
        raw = audioop.tomono(raw, 2, .5, .5)
    elif channels != 1:
        raise ValueError('audio must be mono or stereo')
    return audioop.ratecv(raw, 2, 1, rate, 24000, None)[0] if rate != 24000 else raw


async def run(args):
    # Same installed visual policy as the gateway, with no LLM/ASR service needed.
    import engine.app  # noqa: F401
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'frames').mkdir()
    events, records = [], []
    origin = time.monotonic()
    def note(kind, **fields):
        item = {'kind': kind, 'at': time.monotonic()-origin, **fields}
        events.append(item)
        (out / 'events.json').write_text(json.dumps(events, indent=2))
        logging.info('%s', item)
    async def send_json(message):
        if message.get('type') not in {'avatar_chunk', 'avatar_audio'}:
            note('gateway', message=message)
    async def send_bytes(record):
        if len(record) < FRAME_HEADER_SIZE:
            return
        _, index, pts, *_ = FRAME_HEADER.unpack_from(record, 0)
        if index == FRAME_END_INDEX:
            return
        jpeg = record[FRAME_HEADER_SIZE:]
        (out / 'frames' / f'{index:07d}.jpg').write_bytes(jpeg)
        records.append({'index': int(index), 'pts_ms': int(pts), 'at': time.monotonic()-origin,
                        'sha256': hashlib.sha256(jpeg).hexdigest()})
    async def playback():
        note('audio_playback_start')
    avatar = args.avatar_id or await upload_avatar(args.url, args.avatar)
    client = LiveActClient(args.url, avatar, variant='V', resolution=args.resolution,
        stage1_audio_frames=29, chunk_schedule='1,2,4')
    live = AvatarLive(client, sr=24000, fps=20, sid='relocation-validation',
        send_json=send_json, send_bytes=send_bytes, on_playback_start=playback)
    original_wait = live.wait_until_warm
    async def warm():
        deadline = time.monotonic()+args.warm_timeout
        while True:
            try:
                return await original_wait()
            except AvatarUnavailable:
                if not live.alive or time.monotonic()>deadline:
                    raise
    live.wait_until_warm = warm
    async def wait_frames(count, timeout=180):
        target = live.video_frames + count
        deadline = time.monotonic()+timeout
        while live.video_frames < target:
            if not live.alive or time.monotonic()>deadline:
                raise RuntimeError(f'frame generation stopped: {live.video_frames}/{target}')
            await asyncio.sleep(.1)
    async def move(key, target, description):
        packet = {'type':'avatar_relocate', 'command_id':key, 'target_id':target,
                  'transition': {'description':description, 'duration_ms':4000}}
        note('request', packet=packet, generated_frames=live.video_frames)
        result = await avatar_scene.command(live, packet)
        note('accepted', result=result)
        assert await avatar_scene.command(live, packet) == result
        try:
            await avatar_scene.command(live, {**packet,'command_id':key+'-busy'})
        except ValueError as exc:
            assert str(exc)=='relocation is busy'
            note('busy_rejected', command_id=key)
        else:
            raise AssertionError('overlapping move was accepted')
        previous = None
        deadline = time.monotonic()+180
        while True:
            result = await avatar_scene.command(live, {'type':'avatar_relocation_status','relocation_id':key})
            if result != previous:
                note('state', result=result, generated_frames=live.video_frames)
                previous = result
            if result['status']=='anchored':
                return result
            if result['status'] in {'failed','unknown','cancelled'} or time.monotonic()>deadline:
                raise RuntimeError(f'relocation did not anchor: {result}')
            await asyncio.sleep(.2)
    report = {'avatar_id':avatar, 'worker_url':args.url, 'resolution':args.resolution, 'moves':[]}
    try:
        await live.ensure_started()
        await live.wait_until_warm()
        report['run_id'] = live.run_id
        note('warm', run_id=live.run_id)
        await wait_frames(60)
        for target, description in [
            ('further_back', 'The same person is seated further back in the same room, smaller in frame, facing the camera.'),
            ('screen_right', 'The same person stays seated on the right side of the frame, facing the camera, with open space on the left.'),
            ('dh_agent.reanchor_reference', 'Return gradually to the original front-facing composition while preserving the established environment.')]:
            await avatar_scene.command(live, {'type':'avatar_target','target_id':target,'description':description})
        if args.transient_shot:
            statuses = []
            async def shot_status(payload):
                statuses.append(payload)
                note('shot_status', payload=payload, generated_frames=live.video_frames)
            result = await agent_shot.command(live, {
                'type': 'agent.shot_intent', 'command_id': 'transient-pan-right',
                'preset': 'pan_right', 'reason': 'variety',
            }, shot_status)
            note('shot_accepted', result=result, generated_frames=live.video_frames)
            await asyncio.wait_for(live._dh_agent_shot.monitor_task, 180)
            await wait_frames(80)
            report['shot_statuses'] = statuses
            report['final_visual_state'] = agent_shot.visual_state(live)
            report['scene_current'] = avatar_scene.state(live).current
            report['functional_commands_passed'] = (
                statuses[-1]['status'] == 'anchored'
                and statuses[-1]['preset'] == 'front'
                and report['final_visual_state']['preset'] == 'front'
                and report['scene_current'] == ''
            )
        elif args.idle_only:
            await wait_frames(60)
            report["functional_commands_passed"] = True
        elif args.cancel_after_prepare_log:
            packet = {'type': 'avatar_relocate', 'command_id': 'cancel-preparation',
                'target_id': 'further_back', 'transition': {
                    'description': 'Slowly sit a little further back and settle there.',
                    'duration_ms': 800}}
            await avatar_scene.command(live, packet)
            current = live._dh_scene
            deadline = time.monotonic() + 60
            with args.cancel_after_prepare_log.open(errors='replace') as worker_log:
                while True:
                    lines = worker_log.readlines()
                    found = next((line.strip() for line in lines
                        if f'[ShotPrepareSlice] run={live.run_id} ' in line
                        and 'ready=False' in line), None)
                    if found:
                        report['preparation_slice'] = found
                        note('close_during_preparation', slice=found)
                        break
                    if time.monotonic() > deadline or not live.alive:
                        raise RuntimeError('did not observe an in-progress preparation')
                    await asyncio.sleep(.02)
            await live.close()
            report['cancelled_request'] = avatar_scene.public(current.requests['cancel-preparation'])
            assert report['cancelled_request']['status'] == 'cancelled'
            assert live._dh_scene is None
            report['functional_commands_passed'] = True
        else:
            speech = pcm24(args.voice)
            (out/'speech.pcm').write_bytes(speech)
            q = asyncio.Queue()
            await live.begin_turn(q)
            await live.feed(speech)
            await q.put(speech)
            await q.put(None)
            await live.end_turn()
            note('speech_fed', seconds=len(speech)/48000, generated_frames=live.video_frames)
            report['moves'].append(await move('move-back','further_back',
                'Slowly sit a little further back from the camera and settle there, keeping the same clothes and room.'))
            await wait_frames(140)
            report['moves'].append(await move('move-right','screen_right',
                'Gently shift the seated body to the right side of the frame and settle there.'))
            await wait_frames(160)
            # A gesture must return to the current shot, rather than the original frame.
            from engine import avatar_actions
            await avatar_actions.perform(live, 'wave')
            note('gesture_after_move', generated_frames=live.video_frames)
            await wait_frames(140)
            if args.reanchor:
                report['moves'].append(await move('reanchor-reference',
                    'dh_agent.reanchor_reference',
                    'Gradually return to the original front-facing composition and settle there.'))
                await wait_frames(140)
            report['functional_commands_passed'] = True
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        try:
            await live.close()
        except Exception as exc:
            report['cleanup_error'] = repr(exc)
        try:
            for _ in range(100):
                response = await client.client.get(f'{args.url}/api/runs/{live.run_id or report.get("run_id")}/status.json')
                report['worker_terminal'] = response.json()
                if report['worker_terminal'].get('status') in {'completed', 'cancelled', 'failed'}:
                    break
                await asyncio.sleep(.1)
            report['worker_terminal_ok'] = report['worker_terminal'].get('status') in {'completed', 'cancelled'}
            if args.cancel_after_prepare_log:
                attempted_commit = any(f"[ShotRebase] run={report['run_id']} " in line
                    for line in args.cancel_after_prepare_log.read_text(errors='replace').splitlines())
                report['no_anchor_after_cancel'] = not attempted_commit
                report['worker_terminal_ok'] = (report['worker_terminal'].get('status') == 'cancelled'
                                                and not attempted_commit)
            if not report['worker_terminal_ok']:
                report['functional_commands_passed'] = False
                report['error'] = 'Worker did not finish cleanly'
        except Exception as exc:
            report['worker_status_error'] = repr(exc)
        await client.aclose()
        report['frame_count'] = len(records)
        report['unique_indices'] = len({r['index'] for r in records})
        report['pts_exact'] = all(r['pts_ms']==r['index']*50 for r in records)
        report['continuous_indices'] = all(b['index']==a['index']+1 for a,b in zip(records,records[1:]))
        gaps = sorted(b['at']-a['at'] for a,b in zip(records,records[1:]))
        report['source_arrival_max_gap_ms'] = max(gaps, default=0)*1000
        (out/'frames.json').write_text(json.dumps(records, indent=2))
        (out/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    if not report.get("functional_commands_passed"):
        raise RuntimeError(report.get("error", "relocation replay failed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--avatar', type=Path, default=Path('engine/assets/avatar.jpeg'))
    parser.add_argument('--avatar-id')
    parser.add_argument('--voice', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', default='352x608')
    parser.add_argument('--warm-timeout', type=float, default=900)
    parser.add_argument('--idle-only', action='store_true', help='Verify a fresh idle run after cancellation')
    parser.add_argument('--transient-shot', action='store_true',
                        help='Verify one automatic move-hold-return excursion')
    parser.add_argument('--reanchor', action='store_true', help='Also verify stable-frame plus original-reference reanchoring')
    parser.add_argument('--cancel-after-prepare-log', type=Path, help='Isolated worker log to fence a real preparation cancellation')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(args))

if __name__=='__main__':
    main()
