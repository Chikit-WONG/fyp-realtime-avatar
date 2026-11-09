"""Independent raw-LF/session correspondence for the immutable 806963 export."""
import collections
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

J = Path(sys.argv[1]).resolve()
R = J / 'review'
P = J.parents[2]
sys.path.insert(0, str(P / 'fyp-realtime-avatar'))
from benchmark.r13_handoff import align, frame_time

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(name, data):
    (R / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def key(e):
    return json.dumps(e, sort_keys=True, separators=(',', ':'))

def parse(path):
    raw = path.read_bytes()
    events = []
    decoder = json.JSONDecoder()
    for lf, line in enumerate(raw.split(b'\n'), 1):
        text = line.decode('utf8', 'replace')
        if 'avtrace ' in text:
            e, _ = decoder.raw_decode(text.split('avtrace ', 1)[1])
        elif 'gesture history offer:' in text or 'playback rewind applied:' in text:
            marker = 'gesture history offer:' if 'gesture history offer:' in text else 'playback rewind applied:'
            detail, _ = decoder.raw_decode(text.split(marker, 1)[1].lstrip())
            e = dict(stage='gesture_history_offer' if marker.startswith('gesture') else 'playback_rewind_ack', wall=text[:23], detail=detail)
        else:
            continue
        events.append(dict(raw_LF=lf, event=e))
    return raw, events

calls = read(R / 'calls.json')
metrics = read(R / 'metrics.json')
assert (R / 'blind-observations.json').exists()
result = {}
for step in sorted(J.glob('step-*')):
    arm = step.name.rsplit('-', 1)[-1]
    raw, rows = parse(step / 'private-diagnostics/engine.log')
    trace = [json.loads(x) for x in gzip.decompress((step / 'trace.jsonl.gz').read_bytes()).split(b'\n') if x.strip()]
    assert [r['event'] for r in rows] == trace, ('raw LF trace differs from export', arm)
    sid = 0
    sessions = collections.defaultdict(list)
    by_key = collections.defaultdict(list)
    for order, row in enumerate(rows):
        if row['event']['stage'] == 'run_switch':
            sid += 1
        row.update(order=order, session=sid)
        sessions[sid].append(row)
        by_key[key(row['event'])].append(row)

    def ref(e):
        if e is None:
            return None
        e = {k: v for k, v in e.items() if k != 'trace_LF'}
        matches = by_key[key(e)]
        assert len(matches) == 1, ('ambiguous original event', arm, e)
        return matches[0]

    mapped = {}
    changes = {}
    phase_sessions = {}
    fourth = {}
    for phase, c in calls[arm].items():
        browser = read(Path(c['metrics_file']))
        joined, _ = align(browser['frames'], trace)
        origin = metrics[arm][phase]['recording_origin_ms']
        ids = sorted({ref(e)['session'] for _, e in joined if e})
        assert len(ids) == 1, (arm, phase, ids)
        phase_sessions[phase] = ids[0]
        mapped[phase] = joined
        transitions = []
        for (f0, e0), (f1, e1) in zip(joined, joined[1:]):
            if not e0 or not e1:
                continue
            if e0['run'] != e1['run'] or e0['generation'] != e1['generation']:
                transitions.append(dict(before=ref(e0), after=ref(e1), start_ms=frame_time(f0)-origin, end_ms=frame_time(f1)-origin, callback_gap_ms=f1['t_ms']-f0['t_ms'], same_run=e0['run']==e1['run']))
        unknown = [dict(frame=f, recording_ms=frame_time(f)-origin, exact_identity_verified=False) for f,e in joined if e is None]
        changes[phase] = dict(session=ids[0], all_generation_or_run_transitions=transitions, unknown_callbacks=unknown)
        if len(c['turns']) == 4:
            turn = c['turns'][3]
            # turn input times are page-clock milliseconds; compare on that same clock.
            from_recording = turn['input_start_ms'] - origin
            gaps = read(R / 'full-call-audit.json')[arm][phase]['events']
            fourth[phase] = dict(input_page_ms=turn['input_start_ms'], recording_origin_ms=origin, input_recording_ms=from_recording, turn=turn, gaps_after_input=[g for g in gaps if g['end_ms'] >= from_recording])

    ordinary = read(R / 'ordinary-pcm-proof.json')[arm]
    ordinary_records = []
    for o in ordinary['occurrences']:
        start = ref(o['start']); admit = ref(o['admit']); begin = ref(o['original_begin']); opened = ref(o['playback_open']); reserve = ref(o['preceding_original_reserve_ready'])
        scope = sessions[start['session']]
        assert all(r is not None and r['session'] == start['session'] for r in (admit, begin, opened, reserve))
        assert start['order'] <= reserve['order'] < admit['order'] < opened['order'] < begin['order']
        assert admit['event']['buffered_pcm_bytes'] == begin['event']['pcm_bytes']
        assert admit['event']['run'] == start['event']['run'] and admit['event']['generation'] == start['event']['generation']
        emissions = [ref(e) for e in o['pre_admit_emitted']]
        assert all(e['session'] == start['session'] for e in emissions)
        ordinary_records.append(dict(occurrence=o['occurrence'], start=start, reserve=reserve, admit=admit, playback_open=opened, original_begin=begin, wait_ms=o['wait_to_admit_ms'], emitted_count=len(emissions), first_emitted=emissions[:1], last_emitted=emissions[-1:], below_minimum=o['below_minimum_admission'], complete=o['actual_branch_complete'], PCM_content_dump_present=False))

    inventory = []
    for i, row in enumerate(rows):
        e = row['event']
        if e['stage'] != 'fyp_idle_ready_inventory':
            continue
        scope = sessions[row['session']]
        before = [r for r in scope if r['order'] < i]
        after = [r for r in scope if r['order'] > i]
        source_gen, worker_gen = e['source_generation'], e['generation']
        window = next(r for r in reversed(before) if r['event']['stage']=='listen_window' and r['event'].get('run')==e['run'] and r['event'].get('generation')==worker_gen and abs(r['event'].get('required',-1)*1000-e['target_ms'])<1e-6)
        selected = next(r for r in reversed(before) if r['event']['stage']=='selected' and r['event'].get('run')==e['run'] and r['event'].get('generation')==source_gen and r['event'].get('index')==e['drawn'])
        admission = next(r for r in after if r['event']['stage']=='idle_admission' and r['event'].get('run')==e['run'])
        assert abs(admission['event']['target_ms']-e['target_ms'])<1e-6
        enclosing = [o for o in ordinary_records if o['start']['session']==row['session'] and o['start']['order']<i<o['admit']['order']]
        assert len(enclosing)==1
        ordinary_wait = enclosing[0]
        assert ordinary_wait['start']['event']['generation']==source_gen
        native = next((r for r in reversed(before) if r['event']['stage']=='video_presented' and r['event'].get('run')==e['run']),None)
        states = [r for r in scope if r['event']['stage']=='handoff_reserve_state' and row['order']<r['order']<ordinary_wait['admit']['order']]
        matching_state = next((r for r in states if r['event'].get('same_pacer') and r['event'].get('display')=='listen' and not r['event'].get('pending') and r['event'].get('retiring') is None and abs(r['event'].get('budget_ms',-1)-e['ready_inventory_ms'])<1e-6 and abs(r['event'].get('drawn',-1)*1000-e['drawn']*50)<1e-6),None)
        assert 0<=e['ready_inventory_ms']<e['cursor_span_ms'] and e['target_ms']>e['fed_ms'] and e['reserve_ms']==1200
        # Source guard uses exact declared-window sample arithmetic; logs lack actual PCM dump.
        samples=math.ceil(e['target_ms']*24-1e-7)-round(e['fed_ms']*24)
        inventory.append(dict(occurrence=len(inventory)+1,phase=next(k for k,v in phase_sessions.items() if v==row['session']),marker=row,announced_window=window,selected=selected,actual_admission=admission,latest_native=native,matching_raw_reserve_snapshot=matching_state,ordinary_occurrence=ordinary_wait['occurrence'],original_reserve_ready=ordinary_wait['reserve'],ordinary_admit=ordinary_wait['admit'],expected_silence_samples=samples,content_directly_verified=False,source_and_worker_generations_separate=True,raw_correspondence_verified=True))

    tails=[]
    for o in read(R/'natural-tail-proof.json')[arm]['occurrences']:
        start=ref(o['start']); finish=ref(o['finish']); st=start['event']; scope=sessions[start['session']]
        emitted=[ref(e) for e in o['emitted']]
        assert all(r['session']==start['session'] for r in emitted+[finish])
        assert [r['event']['index'] for r in emitted]==list(range(st['first_index'],st['last_index']+1))
        native=[r for r in scope if r['event']['stage']=='video_presented' and r['event'].get('run')==st['run'] and r['event'].get('index')==st['last_index'] and r['order']>emitted[-1]['order']]
        later=next((r for r in scope if r['event']['stage']=='video_presented' and r['event'].get('run')==st['run'] and r['event'].get('index',-1)>=st['last_index'] and r['order']>emitted[-1]['order']),None)
        sources=[r for r in scope if r['event']['stage']=='source' and r['event'].get('run')==st['run'] and r['event'].get('generation')==st['generation'] and st['first_index']<=r['event'].get('index',-1)<=st['last_index'] and r['order']<finish['order']]
        tails.append(dict(start=start,finish=finish,source_arrivals=sources,emitted=emitted,exact_terminal_native=native[:1],later_at_or_above=later,browser_exact_indices=o['browser_tail_indices_observed'],phase=next(k for k,v in phase_sessions.items() if v==start['session']),scope='Raw same-session source/generation ordering. Drained is sending; later feedback is not an exact-terminal substitute.'))

    owned=[]
    for o in read(R/'presented-terminal-proof.json')[arm]['completion_records']:
        complete=ref(o['complete']);gate=ref(o['gate_starts'][0]);scope=sessions[complete['session']];e=complete['event']
        adopt=[r for r in scope if r['event']['stage']=='fyp_owned_release_adopted' and r['event'].get('run')==e['run'] and str(r['event'].get('release_id'))==str(e['command_id']) and r['order']<complete['order']]
        assert len(adopt)==1 and gate['session']==complete['session']
        # Gate-start is logged immediately before adopted. Require feedback
        # after both records rather than inventing the opposite log order.
        after_both=max(gate['order'],adopt[0]['order'])
        native=[r for r in scope if r['event']['stage']=='video_presented' and r['event'].get('run')==e['run'] and r['event'].get('index')==e['end_index']-1 and after_both<r['order']<complete['order']]
        em=[r for r in scope if r['event']['stage']=='emitted' and r['event'].get('run')==e['run'] and r['event'].get('generation')==e['generation'] and r['event'].get('index')==e['end_index']-1 and after_both<r['order']<complete['order']]
        owned.append(dict(adopt=adopt,gate=gate,complete=complete,exact_required_native=native,exact_required_same_generation_emitted=em,reported_strictly_observed=o['strictly_observed'],phase=next(k for k,v in phase_sessions.items() if v==complete['session'])))

    result[arm]=dict(engine_sha256=hashlib.sha256(raw).hexdigest(),engine_NUL_bytes=raw.count(b'\0'),raw_trace_count=len(rows),exported_trace_equal_including_derived_offer_ACK=True,phase_sessions=phase_sessions,session_boundaries=[dict(session=s,first_raw_LF=v[0]['raw_LF'],last_raw_LF=v[-1]['raw_LF']) for s,v in sessions.items()],ordinary=ordinary_records,idle_inventory=inventory,natural_tails=tails,owned=owned,whole_call_boundaries=changes,fourth_ordinary=fourth,scope='Original byte LF lines, with explicit run_switch sessions; worker and source generations stay distinct. Pointer owner identity is enforced by bound source, not a direct pointer dump. PCM samples are source-derived expectations, not a GPU content observation. No source identity invented for unmatched callbacks.')
write('raw-session-correspondence.json',result)
print(json.dumps({a:dict(raw_events=d['raw_trace_count'],sessions=d['phase_sessions'],ordinary=len(d['ordinary']),inventory=len(d['idle_inventory']),natural=len(d['natural_tails']),owned_exact=[bool(o['exact_required_native'] and o['exact_required_same_generation_emitted']) for o in d['owned']]) for a,d in result.items()}))
