import asyncio
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import time
import types

import httpx
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
import argparse
parser = argparse.ArgumentParser(description='Generate isolated old/new hair prompt comparisons.')
parser.add_argument('--worker', default='http://127.0.0.1:15010')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--baseline', default='1772a854f0b4f9b6547094ff21788cdfc78468bc')
parser.add_argument('--listen-transition', action='store_true', help='Compare resting prompts after a raised-hand cue, without a dedicated release phase.')
parser.add_argument('--action-stages', type=int, default=2)
parser.add_argument('--cases', nargs='+', choices=('cheek', 'hair', 'rest'), default=['cheek', 'hair', 'rest'])
parser.add_argument('--review-only', action='store_true')
args = parser.parse_args()
OUT = args.output
OUT.mkdir(exist_ok=True)
old = types.ModuleType('old_prompts')
exec(subprocess.check_output(['git', 'show', args.baseline + ':engine/listen_style.py'], cwd=ROOT), old.__dict__)
spec = importlib.util.spec_from_file_location('new_prompts', ROOT / 'engine/listen_style.py')
new = importlib.util.module_from_spec(spec)
spec.loader.exec_module(new)
# Keep the control prompt unprefixed after the candidate becomes the default.
new.REST_PROMPT = new.REST_PROMPT.removeprefix(getattr(new, 'LISTEN_HAND_CONTINUITY', '\0'))
TRANSITION_PROMPT = (
    'Continue naturally from the current pose. If a hand or arm is raised, '
    'smoothly finish lowering it along a continuous path until it rests. '
    'Otherwise, keep the hands in their current resting position. '
    'Do not raise the hands again. '
    + new.REST_PROMPT
)
HEADER = struct.Struct('!4sIIHHI')
BASE = args.worker.rstrip('/')

async def main():
    results = []
    async with httpx.AsyncClient(base_url=BASE, timeout=180) as c:
        async def post(url, **kwargs):
            r = await c.post(url, **kwargs)
            if r.is_error:
                raise RuntimeError((url, r.status_code, r.text[:800]))
            return r.json()
        for seed in (42, 43):
            for version, prompts in (('old', old), ('new', new)):
                prep = await post('/api/preparations', json=dict(
                    avatar_id='5572bfe34f57c93c00697444', mask_revision=0,
                    variant='V', resolution='352x608', chunk_schedule='1,2,4',
                    prompt=new.REST_PROMPT, seed=seed))
                for _ in range(2400):
                    p = (await c.get('/api/preparations/' + prep['preparation_id'])).json()
                    if p.get('status') == 'ready':
                        break
                    if p.get('status') == 'failed':
                        raise RuntimeError(p)
                    await asyncio.sleep(.1)
                else:
                    raise TimeoutError('prepare')
                for side in (args.cases if args.listen_transition else ('left', 'right')):
                    name = f'{version}-{side}-{seed}'
                    directory = OUT / name
                    directory.mkdir(exist_ok=True)
                    run = await post('/api/runs', data=dict(
                        avatar_id='5572bfe34f57c93c00697444', mask_revision='0',
                        variant='V', resolution='352x608', chunk_schedule='1,2,4', seed=str(seed),
                        prompt=new.REST_PROMPT, browser_audio_mode='visual_only',
                        first_frame_audio_mode='legacy-muted', streaming_audio='true',
                        stream_stage1_audio_frames='29', identity_method='off',
                        identity_gain='0.05', identity_mix='0.75'))
                    run_id = run['run_id']
                    path = '/api/runs/' + run_id
                    frames = []
                    async def collect():
                        async with c.stream('GET', path + '/frames?after=-1', timeout=None) as r:
                            r.raise_for_status()
                            buf = bytearray()
                            async for chunk in r.aiter_bytes():
                                buf.extend(chunk)
                                while len(buf) >= HEADER.size:
                                    magic, index, pts, w, h, size = HEADER.unpack_from(buf)
                                    assert magic == b'AVF1'
                                    if index == 0xffffffff:
                                        return
                                    if len(buf) < HEADER.size + size:
                                        break
                                    jpeg = bytes(buf[HEADER.size:HEADER.size+size])
                                    del buf[:HEADER.size+size]
                                    assert index == len(frames), (index,len(frames))
                                    assert pts == index * 50, (index, pts)
                                    (directory / f'{index:04}.jpg').write_bytes(jpeg)
                                    frames.append(dict(index=index, pts_ms=pts))
                    task = asyncio.create_task(collect())
                    async def wait_count(count):
                        for _ in range(1200):
                            if task.done():
                                await task
                                raise RuntimeError('frame stream ended')
                            if len(frames) >= count:
                                return
                            await asyncio.sleep(.05)
                        raise TimeoutError((name, count, len(frames)))
                    async def feed(seconds):
                        return await post(path+'/audio', content=b'\0' * int(24000*2*seconds),
                            headers={'Content-Type':'application/octet-stream','X-Audio-Sample-Rate':'24000'})
                    try:
                        await feed(3)
                        await wait_count(41)
                        start = len(frames)
                        if args.listen_transition:
                            cue = {'cheek': new.CHEEK_CUE, 'hair': new.HAIR_CUE_LEFT, 'rest': new.REST_PROMPT}[side]
                        else:
                            cue = getattr(prompts, 'HAIR_CUE_' + side.upper())
                        release, stages = prompts.HOST_CUE_RELEASES.get(cue, (new.REST_PROMPT, 1))
                        command = str(time.time_ns())
                        payload = dict(prompt=cue, command_id=command, phases=[dict(prompt=cue, stages=1),
                            dict(prompt=release, stages=stages)], after=new.REST_PROMPT)
                        if args.listen_transition:
                            payload = dict(prompt=cue, command_id=command,
                                phases=[dict(prompt=cue, stages=args.action_stages)],
                                after=new.REST_PROMPT if version == 'old' else TRANSITION_PROMPT)
                        await post(path+'/prompt', json=payload)
                        await feed(8)
                        states = []
                        for _ in range(1200):
                            state = (await c.get(path+'/prompt-plan')).json()
                            if not states or state != states[-1]:
                                states.append(state)
                            if state.get('command_id') == command and state.get('terminal'):
                                break
                            await asyncio.sleep(.05)
                        else:
                            raise TimeoutError('plan')
                        end = state['end_index']
                        await wait_count(end+64)
                        result = dict(name=name, run_id=run_id, seed=seed, start=start,
                            end=end, frames=len(frames), payload=payload, states=states)
                        (directory/'result.json').write_text(json.dumps(result,indent=2))
                        (directory/'frames.json').write_text(json.dumps(frames))
                        choices = list(range(max(0,start-8),min(end+64,len(frames)),4))
                        cols = 8
                        sheet = Image.new('RGB', (cols*176, ((len(choices)+cols-1)//cols)*326), 'white')
                        draw = ImageDraw.Draw(sheet)
                        for n,i in enumerate(choices):
                            pic = Image.open(directory/f'{i:04}.jpg').convert('RGB')
                            pic.thumbnail((176,304))
                            x,y=(n%cols)*176,(n//cols)*326
                            sheet.paste(pic,(x,y+22))
                            draw.text((x+2,y+3),f'{name} #{i}',fill='black')
                        sheet.save(OUT/(name+'.jpg'))
                        results.append(result)
                        (OUT/'results.json').write_text(json.dumps(results,indent=2))
                        print(json.dumps({k:result[k] for k in ('name','run_id','start','end','frames')}),flush=True)
                    finally:
                        await post(path+'/cancel')
                        task.cancel()
                        await asyncio.gather(task,return_exceptions=True)
                    await asyncio.sleep(1)

def review():
    """Render every transition frame, not just sparse motion thumbnails."""
    import hashlib
    results = json.loads((OUT / 'results.json').read_text())
    report = []
    for original in results:
        if not original['name'].startswith('old-'):
            continue
        candidate = next(r for r in results if r['name'] == original['name'].replace('old-', 'new-', 1))
        boundary = original['states'][-1]['first_index']
        assert candidate['states'][-1]['first_index'] == boundary
        directories = [OUT / r['name'] for r in (original, candidate)]
        equal = all(
            hashlib.sha256((directories[0] / f'{i:04}.jpg').read_bytes()).digest()
            == hashlib.sha256((directories[1] / f'{i:04}.jpg').read_bytes()).digest()
            for i in range(boundary)
        )
        choices = range(boundary - 4, boundary + 28)
        sheet = Image.new('RGB', (8 * 128, 8 * 244), 'white')
        draw = ImageDraw.Draw(sheet)
        for version, directory in enumerate(directories):
            for n, i in enumerate(choices):
                pic = Image.open(directory / f'{i:04}.jpg').convert('RGB')
                pic.thumbnail((128, 222))
                x, y = n % 8 * 128, (version * 4 + n // 8) * 244
                sheet.paste(pic, (x, y + 22))
                draw.text((x + 2, y + 3), f'{"old" if version == 0 else "new"} #{i}', fill='black')
        sheet.save(OUT / (original['name'][4:] + '-dense.jpg'))
        report.append(dict(case=original['name'][4:], boundary=boundary, identical_prefix=equal))
    (OUT / 'review.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    if args.review_only:
        review()
    else:
        asyncio.run(main())
