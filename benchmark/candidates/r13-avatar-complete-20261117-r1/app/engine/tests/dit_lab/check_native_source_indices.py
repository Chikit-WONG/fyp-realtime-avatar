"""Audit browser video callbacks against unique source and native emitted records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zlib


def check(frames, events, *, require_agora_send=False):
    sources = {}
    codes = {}
    emitted = Counter()
    agora_sent = Counter()
    for event in events:
        if event['stage'] == 'source':
            key = event['run'], event['index']
            assert key not in sources, 'duplicate source record'
            assert event['pts_ms'] == event['index'] * 50, 'source PTS changed'
            sources[key] = event['pts_ms']
            codes.setdefault(zlib.crc32(event['run'].encode()) & 65535, set()).add(event['run'])
        elif event['stage'] == 'emitted':
            key = event['run'], event['index']
            emitted[key] += 1
            assert abs(event['source_pts_ms'] - event['index'] * 50) < 1e-6, 'emitted source PTS changed'
        elif event['stage'] == 'agora_send':
            assert event['send_code'] == 0, 'Agora rejected a frame'
            agora_sent[event['run'], event['index']] += 1
    if require_agora_send:
        assert agora_sent, 'no Agora send records'
        assert all(count == 1 for count in agora_sent.values()), 'Agora sent a source record twice'
    assert all(len(runs) == 1 for runs in codes.values()), 'ambiguous run marker'
    assert frames, 'no browser frames'
    seen = set()
    for frame in frames:
        marker = frame.get('marker')
        assert marker, 'unreadable browser marker'
        runs = codes.get(marker['runCode'], set())
        assert len(runs) == 1, 'unknown browser run'
        key = next(iter(runs)), marker['index']
        assert key not in seen, 'browser repeated a source record'
        assert key in sources and emitted[key] == 1, 'browser frame lacks one source/emission'
        if require_agora_send:
            assert agora_sent[key] == 1, 'browser frame lacks one Agora send'
        seen.add(key)
    result = dict(browser_frames=len(frames), unique_source_records=len(seen),
                matched_source_and_emission=True, source_pts_step_ms=50)
    if require_agora_send:
        result['agora_sends_verified'] = True
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--engine-log', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    events = [json.loads(line.partition('avtrace ')[2]) for line in args.engine_log.read_text().splitlines() if 'avtrace ' in line]
    result = check(json.loads(args.frames.read_text()), events)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
