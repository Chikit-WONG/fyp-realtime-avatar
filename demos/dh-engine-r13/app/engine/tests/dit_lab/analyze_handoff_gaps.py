"""Attribute observed handoff gaps without treating discarded mouths as safe."""
from collections import Counter
import argparse
import json
from pathlib import Path
import zlib

from engine.tests.dit_lab.check_native_source_indices import check


def analyze(frames, events):
    check(frames, events)
    sources, sends, drops, runs = {}, {}, {}, {}
    for event in events:
        stage = event['stage']
        if stage not in {'source', 'emitted', 'frame_discard'}:
            continue
        key = event['run'], event['index']
        runs[zlib.crc32(event['run'].encode()) & 65535] = event['run']
        if stage == 'source':
            sources[key] = event
        elif stage == 'emitted':
            sends[key] = event
        else:
            drops.setdefault(key, []).append(event)
    results = []
    for left, right in zip(frames, frames[1:]):
        a, b = left['marker'], right['marker']
        if a['runCode'] != b['runCode']:
            continue  # A reset/run switch is not an in-stream handoff.
        gap = right['atMs'] - left['atMs']
        if gap <= 100.1 and b['index'] == a['index'] + 1:
            continue
        run = runs[a['runCode']]
        before, after = sends[run, a['index']], sends[run, b['index']]
        missing = range(a['index'] + 1, b['index'])
        known = [sources[run, index] for index in missing if (run, index) in sources]
        discarded = [event for index in missing for event in drops.get((run, index), [])]
        results.append(dict(
            run=run, from_index=a['index'], to_index=b['index'],
            browser_gap_ms=gap,
            presented_increment=(right['presentedFrames'] - left['presentedFrames']
                                 if 'presentedFrames' in left and 'presentedFrames' in right else None),
            emitted_gap_ms=(after['mono_ns'] - before['mono_ns']) / 1e6,
            skipped_indices=len(missing), known_source_indices=len(known),
            skipped_indices_with_emission=sum((run, index) in sends for index in missing),
            unique_discarded_indices=len({event['index'] for event in discarded}),
            discard_events_by_reason=dict(Counter(event['reason'] for event in discarded)),
            known_sources_before_last_emit=sum(event['mono_ns'] <= before['mono_ns'] for event in known),
            next_source_after_last_emit_ms=(sources[run, b['index']]['mono_ns'] - before['mono_ns']) / 1e6,
            next_source_to_emit_ms=(after['mono_ns'] - sources[run, b['index']]['mono_ns']) / 1e6,
            content_safety='not_verified',
        ))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', type=Path, required=True)
    parser.add_argument('--engine-log', type=Path, required=True)
    args = parser.parse_args()
    browser = json.loads(args.browser.read_text())
    events = [json.loads(line.partition('avtrace ')[2])
              for line in args.engine_log.read_text().splitlines() if 'avtrace ' in line]
    print(json.dumps(analyze(browser['frames'], events), ensure_ascii=False, indent=2))
