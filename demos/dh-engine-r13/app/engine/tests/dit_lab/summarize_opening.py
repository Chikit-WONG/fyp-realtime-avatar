"""Join opening gate timestamps with browser audio and unique AVF1 records."""
import argparse
import json
from pathlib import Path
import statistics
import zlib

from .check_native_source_indices import check


def summarize(root):
    browser = json.loads((root / 'browser.json').read_text())
    events = [json.loads(l.partition('avtrace ')[2]) for l in (root / 'engine.log').read_text().splitlines()
              if 'avtrace ' in l]
    identity = check(browser['frames'], events, require_agora_send=browser.get('transport') == 'agora')
    assert not browser['errors'], browser['errors']
    asr = [e for e in browser['events'] if e['type'] == 'asr_final']
    assert len(asr) == 1, 'expected one complete input/reply'
    replies = [e.get('text', '') for e in browser['events'] if e['type'] == 'llm_done']
    assert len(replies) == 1 and replies[0].strip(), 'expected one complete LLM reply'
    releases = [e for e in events if e['stage'] == 'pcm_release']
    assert len(releases) == 1, 'expected one playback opening'
    release = releases[0]
    turn = release['turn']
    opened = next(e for e in events if e['stage'] == 'playback_open' and e['turn'] == turn)
    first_pcm = next(e for e in events if e['stage'] == 'pcm_first_received' and e['turn'] == turn)
    gates = [e for e in events if e['stage'] == 'pcm_gate' and e['turn'] == turn]
    emitted = {(zlib.crc32(e['run'].encode()) & 65535, e['index']): e
               for e in events if e['stage'] == 'emitted'}
    reply_frames = [f for f in browser['frames'] if
                    emitted[f['marker']['runCode'], f['marker']['index']].get('turn') == turn]
    assert reply_frames, 'no actual reply video'
    end = browser['input']['end']
    assert asr[0]['at'] >= end, 'input was committed before it finished'
    assert not any(browser['input']['start'] <= a['at'] < end and a['rms'] >= .01
                   for a in browser['audio']), 'reply audio leaked before input finished'
    audible = [a for a in browser['audio'] if a['at'] >= end and a['rms'] >= .01]
    assert audible, 'no audible reply'
    starts = [e for e in browser['events'] if e['type'] == 'avatar_audio_start' and e['at'] > end]
    metrics = [e for e in browser['events'] if e['type'] == 'metrics']
    commits = [e for e in browser['events'] if e['type'] == 'action' and e.get('name') == 'COMMIT']
    last_metrics = metrics[-1] if metrics else {}
    # Use only adjacent callbacks within the reply; do not bridge speech/idle boundaries.
    gaps = [b['atMs'] - a['atMs'] for a, b in zip(reply_frames, reply_frames[1:])]
    all_gaps = [b['atMs'] - a['atMs'] for a, b in zip(browser['frames'], browser['frames'][1:])]
    all_span = browser['frames'][-1]['atMs'] - browser['frames'][0]['atMs']
    gap_p95 = lambda values: (statistics.quantiles(values, n=100, method='inclusive')[94]
                              if len(values) > 1 else max(values, default=0))
    sources = [e for e in events if e['stage'] == 'source' and e['run'] == opened['run']
               and e['pts_ms'] >= opened['offset_ms']]
    mouth = next(e for e in sources if e['pts_ms'] >= opened['offset_ms'] + opened['lookahead_ms'] - .001)
    stage_batches = []
    for e in sources:
        if not stage_batches or (e['mono_ns'] - stage_batches[-1]['last_ns']) / 1e6 > 30:
            stage_batches.append(dict(first_pts_ms=e['pts_ms'], first_ns=e['mono_ns'], last_ns=e['mono_ns'], frames=1))
        else:
            stage_batches[-1]['last_ns'] = e['mono_ns'];stage_batches[-1]['frames'] += 1
    return dict(
        label=root.name, asr=asr[0].get('text'), reply=replies[0], identity=identity,
        end_to_browser_audio_ms=round(audible[0]['at'] - end, 1),
        end_to_browser_commit_ms=round(commits[0]['at'] - end, 1) if commits else None,
        server_speech_end_to_commit_ms=last_metrics.get('speech_end_to_commit_ms'),
        server_commit_to_raw_pcm_ms=last_metrics.get('commit_to_first_audio_ms'),
        server_commit_to_first_chunk_ms=last_metrics.get('commit_to_first_chunk_ms'),
        speculative_hit=last_metrics.get('speculative_hit'),
        speculative_prefeeds=[{k:v for k,v in e.items() if k not in ('stage','mono_ns')}
                              for e in events if e['stage'] == 'spec_prefeed'],
        end_to_browser_reply_video_ms=round(reply_frames[0]['atMs'] - end, 1),
        end_to_avatar_audio_start_ms=round(starts[0]['at'] - end, 1) if starts else None,
        open_to_gateway_pcm_ms=round((first_pcm['mono_ns'] - opened['mono_ns']) / 1e6, 1),
        gateway_pcm_to_release_ms=round((release['mono_ns'] - first_pcm['mono_ns']) / 1e6, 1),
        open_to_first_mouth_ms=round((sources[0]['mono_ns'] - opened['mono_ns']) / 1e6, 1),
        open_to_lookahead_mouth_ms=round((mouth['mono_ns'] - opened['mono_ns']) / 1e6, 1),
        gate_transitions=[dict(reason=e['reason'], elapsed_ms=round(e['elapsed_ms'], 1)) for e in gates],
        first_source_batches=[dict(frames=e['frames'], first_pts_ms=e['first_pts_ms'],
                                   open_to_arrival_ms=round((e['first_ns'] - opened['mono_ns']) / 1e6, 1))
                              for e in stage_batches[:4]],
        reply_video_frames=len(reply_frames), reply_video_gaps_over_100ms=sum(g > 100.1 for g in gaps),
        reply_video_max_gap_ms=round(max(gaps, default=0), 1),
        reply_video_gap_p95_ms=round(gap_p95(gaps), 1),
        all_video_gaps_over_100ms=sum(g > 100.1 for g in all_gaps),
        all_video_max_gap_ms=round(max(all_gaps, default=0), 1), metrics=metrics,
        all_video_gap_p95_ms=round(gap_p95(all_gaps), 1),
        observed_video_fps=round(len(all_gaps) * 1000 / all_span, 3) if all_span > 0 else 0,
        scope=browser['scope'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = [summarize(root) for root in args.runs]
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(json.dumps({k:v for k,v in row.items() if k not in ('metrics', 'scope')}, ensure_ascii=False))
    print('browser audio median ms:', statistics.median(row['end_to_browser_audio_ms'] for row in rows))


if __name__ == '__main__':
    main()
