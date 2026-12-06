#!/usr/bin/env python3
"""Repeat uploaded-audio V requests and measure encoded FPS against server wall time."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

from validate_chunk_gpu import HttpClient, collect_run_events, file_sha256, wait_ready, write_json


def summarize_run(events, video):
    frames = int(video['nb_frames'])
    elapsed = (events[-1]['emitted_epoch_ms'] - events[0]['emitted_epoch_ms']) / 1000
    if elapsed <= 0 or frames <= 0:
        raise ValueError('Expected positive frame count and server elapsed time')
    # The planner may generate a final block that the encoder trims to audio
    # duration. Do not count those unencoded frames as delivered throughput.
    total = 0
    steady = []
    for event in events:
        if event['event'] == 'chunk':
            total += event['frames']
            if event.get('role') == 'steady' and total <= frames:
                steady.append(event)
    steady_fps = None
    if len(steady) > 1:
        seconds = (steady[-1]['emitted_epoch_ms'] - steady[0]['emitted_epoch_ms']) / 1000
        steady_fps = sum(e['frames'] for e in steady[1:]) / seconds
    return {'encoded_frames': frames, 'server_seconds': elapsed,
            'generation_fps': frames / elapsed, 'steady_delivered_fps': steady_fps,
            'video': video}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--measured-runs', type=int, default=3)
    args = parser.parse_args()
    if args.measured_runs < 1:
        parser.error('--measured-runs must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = HttpClient(args.base_url)
    health = client.json('GET', '/api/health')
    if health['engine_resolution'] != [416, 720]:
        parser.error('Select a service running at 416x720')
    uploaded = client.upload('/api/avatars', 'image', args.image)
    avatar = wait_ready(client, uploaded['status_url'], 3600, 1, wrapper='avatar')
    audio = client.upload('/api/audios', 'audio', args.audio)['audio']
    params = {'avatar_id': avatar['avatar_id'], 'mask_revision': avatar['revision'],
              'variant': 'V', 'resolution': '416x720', 'seed': 42,
              'prompt': 'A person is speaking naturally to the camera',
              'first_frame_audio_mode': 'legacy-muted', 'chunk_schedule': [1, 2, 4],
              'identity': {'method': 'off'}}
    prepared = client.json('POST', '/api/preparations', params)
    wait_ready(client, prepared['status_url'], 3600, 1)
    rows = []
    for index in range(args.measured_runs + 1):
        folder = args.output_dir / f'run{index}'
        folder.mkdir()
        run = client.json('POST', '/api/runs', {**params, 'audio_id': audio['audio_id'],
                                              'browser_audio_mode': 'visual_only'})
        events = collect_run_events(client, run['run_id'], folder, 3600, 1)
        for name in ('video.mp4', 'first-frame.jpg', 'config.json', 'metrics.json'):
            client.download(f"/api/runs/{run['run_id']}/{name}", folder / name)
        streams = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,duration,nb_frames,r_frame_rate', '-of', 'json',
            str(folder / 'video.mp4')], text=True))['streams']
        video = streams[0]
        if (video['width'], video['height']) != (416, 720):
            raise ValueError('Encoded video changed resolution')
        row = summarize_run(events, video)
        row.update(run_id=run['run_id'], warmup=index == 0)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(args.output_dir / 'benchmark.json', {
        'image_sha256': file_sha256(args.image), 'audio_sha256': file_sha256(args.audio),
        'definition': 'Encoded frames / server queued-to-terminal wall time; excludes uploads/preparation. Run0 excluded.',
        'runs': rows, 'mean_generation_fps': statistics.mean(r['generation_fps'] for r in rows[1:]),
    })


if __name__ == '__main__':
    main()
