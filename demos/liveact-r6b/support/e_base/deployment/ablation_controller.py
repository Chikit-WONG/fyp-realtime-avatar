"""Fixed experiment schedule, browser watchdog and conservative allocation guard.

Never allocates resources. Runs only inside the caller's bounded Slurm job.
The browser performs real ASR/LLM/TTS/rendering turns; frozen audio is only an
input microphone fixture, and the separate quality replay is never called E2E.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import uuid
import wave

PROMPTS = [
    ('p01', '请用一句话介绍你自己。'),
    ('p02', '请用一句话解释什么是人工智能。'),
    ('p03', '请用一句话推荐一种早餐。'),
    ('p04', '请用一句话鼓励正在复习的同学。'),
    ('p05', '请用两句话介绍广州的天气。'),
    ('p06', '请用两句话解释为什么要运动。'),
    ('p07', '请用两句话介绍图书馆的作用。'),
    ('p08', '请用两句话给出学习英语的建议。'),
    ('p09', '请用三句话介绍怎样安排周末。'),
    ('p10', '请用三句话介绍做小组项目的步骤。'),
]
ARMS = {
    'e': ('cudnn_norm', 'app_e', 'early_chunks', .55),
    'g': ('cudnn_norm', 'app', 'validated_stream', .55),
}
PROTOCOL_AMENDMENT = '2026-10-22-e-candidate-r3'
MAXIMUM_JOB_SECONDS = 100 * 60
PRIOR_JOBS = [
    {'run_id':'746116','elapsed_allocation_s':1909,'gpu_cny':3.818,'included_in_primary_analysis':False},
    {'run_id':'746190','elapsed_allocation_s':9994,'gpu_cny':19.988,'included_in_primary_analysis':False},
]
PRIOR_ROUND_SECONDS = sum(job['elapsed_allocation_s'] for job in PRIOR_JOBS)
QUALITY_ARMS = ('e', 'g')
# Four deterministic candidate boundary cases run in the already-warm g-r1
# block. They are separate acceptance evidence, never ordinary latency samples.
BOUNDARY_ARMS = ('g',)
BOUNDARY_ALLOWANCE_PER_ARM_S = 360
QUALITY_ALLOWANCE_PER_ARM_S = 90
# Job 746116's first non-smoke block took this long from prepare to ready.
# Use the observed cost plus 15% before this fresh run has restart evidence.
INITIAL_RESTART_OBSERVATION_S = 224.01700687408447
INITIAL_RESTART_ALLOWANCE_S = INITIAL_RESTART_OBSERVATION_S * 1.15


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.controller-tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def schedule():
    blocks = [('smoke-r0-g', 'g', 0, 'smoke')]
    # Both versions are remeasured in one new allocation, with reversed order.
    for round_no, order in enumerate([['e','g'], ['g','e']], 1):
        blocks += [(f'main-r{round_no}-{arm}', arm, round_no, 'main') for arm in order]
    result=[]
    for block_id, arm, round_no, stage in blocks:
        trials=[]
        for i,(prompt_id,text) in enumerate([PROMPTS[0],PROMPTS[-1]] if stage=='smoke' else PROMPTS):
            for mode in ('text','simulated_microphone_vad'):
                seed=42000+round_no*100+i*2+(mode!='text')
                trials.append({'trial_id':f'{block_id}-{prompt_id}-'+('text' if mode=='text' else 'voice'),
                    'prompt_id':prompt_id,'text':text,'input_mode':mode,'round':round_no,
                    'seed':seed,'temperature':0.0})
        random.Random(20261022+round_no).shuffle(trials)
        backend,gateway,admission,buffer=ARMS[arm]
        result.append({'block_id':block_id,'arm':arm,'stage':stage,'round':round_no,
            'backend':backend,'gateway_module':gateway,'audio_admission':admission,
            'first_buffer_s':buffer,'trials':trials})
    return result


def wav(pcm, rate):
    out=io.BytesIO()
    with wave.open(out,'wb') as audio:
        audio.setparams((1,2,rate,0,'NONE','not compressed'))
        audio.writeframes(pcm)
    return out.getvalue()


def prepare_fixtures(root):
    import httpx
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd
    target=root/'fixtures/ablation'
    manifest=target/'manifest.json'
    if manifest.exists():
        data=read(manifest)
        assert data['prompts']==[list(p) for p in PROMPTS]
        for entry in data['fixtures']:
            assert hashlib.sha256((target/entry['path']).read_bytes()).hexdigest()==entry['sha256']
        print('Verified frozen microphone fixtures',flush=True)
        return
    target.mkdir(parents=True,exist_ok=False)
    entries=[]
    with httpx.Client(timeout=120) as client:
        for i,(prompt_id,text) in enumerate(PROMPTS):
            response=client.post('http://127.0.0.1:19501/tts',json={'text':text,'seed':91000+i})
            response.raise_for_status()
            with wave.open(io.BytesIO(response.content),'rb') as audio:
                assert audio.getnchannels()==1 and audio.getsampwidth()==2
                rate=audio.getframerate()
                samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype(np.float32)/32768
            divisor=gcd(rate,16000)
            samples=resample_poly(samples,16000//divisor,rate//divisor)
            active=np.flatnonzero(np.abs(samples)>.003)
            assert len(active)>1600,'Speech fixture contains insufficient active audio'
            # Known input endpoint is measured in samples, not inferred from a
            # browser quiet timer. Fixed leading 300ms and trailing 1000ms.
            samples=samples[max(0,int(active[0])-4800):int(active[-1])+1]
            samples=np.concatenate([samples,np.zeros(16000,dtype=np.float32)])
            pcm=(np.clip(samples,-1,1)*32767).astype('<i2')
            last=int(np.flatnonzero(np.abs(pcm.astype(np.float32)/32768)>.003)[-1])
            assert len(pcm)/16000<20,'Fixture exceeds intended short-utterance range'
            raw=wav(pcm.tobytes(),16000)
            (target/f'{prompt_id}.wav').write_bytes(raw)
            entries.append({'prompt_id':prompt_id,'path':f'{prompt_id}.wav','text':text,
                'sample_rate':16000,'last_speech_sample':last,'sample_count':len(pcm),
                'endpoint_annotation':'pcm_abs_gt_0.003','sha256':hashlib.sha256(raw).hexdigest(),
                'duration_s':len(pcm)/16000,'seed':91000+i,'source':'fixed CosyVoice synthesis; simulated microphone input'})
            print(json.dumps({'fixture':prompt_id,'duration_s':len(pcm)/16000}),flush=True)
    atomic(manifest,{'schema_version':1,'prompts':PROMPTS,'fixtures':entries,
        'endpoint_definition':'zero-based inclusive last sample above absolute PCM amplitude 0.003; not a manually annotated phonetic endpoint',
        'created_epoch':time.time()})


def initial(root, output, job):
    path=output/'experiment-plan.json'
    if path.exists():return read(path)
    pose=(root/'fixtures/frozen/pose.jpg').read_bytes()
    began=float(os.environ.get('FYP_JOB_STARTED_EPOCH',time.time()))
    maximum=int(os.environ.get('FYP_JOB_LIMIT_SECONDS',str(MAXIMUM_JOB_SECONDS)))
    assert 0<maximum<=MAXIMUM_JOB_SECONDS,'Candidate allocation cannot exceed 100 minutes'
    prior_seconds=int(os.environ.get('FYP_PRIOR_ROUND_SECONDS',str(PRIOR_ROUND_SECONDS)))
    if prior_seconds<PRIOR_ROUND_SECONDS or prior_seconds+maximum>18000:
        raise ValueError('Prior allocations plus candidate reservation would exceed CNY36')
    if str(job) in {prior['run_id'] for prior in PRIOR_JOBS}:
        raise ValueError('Prior job cannot become the new candidate experiment')
    plan={'schema_version':1,'run_id':job,'created_epoch':time.time(),'job_started_epoch':began,
        'maximum_seconds':maximum,'maximum_gpu_cny':maximum*3*2.4/3600,
        'round_budget_cny':36,'prior_jobs':[dict(prior) for prior in PRIOR_JOBS],
        'prior_round_seconds':prior_seconds,'prior_gpu_cny':prior_seconds*3*2.4/3600,
        'maximum_total_gpu_cny':(prior_seconds+maximum)*3*2.4/3600,
        'gpu_count':3,'rate_cny_per_gpu_hour':2.4,
        'design':{'protocol_amendment':PROTOCOL_AMENDMENT,'main_rounds':2,'control_rounds':0,
          'prompts':10,'input_modes':['text','simulated_microphone_vad'],
          'arms':['e','g'],'smoke_arm':'g','trials_per_arm_per_modality':20,
          'main_trials':80,'secondary_trials':0,'formal_trials':80,'smoke_trials':4,'total_trials':84,
          'main_blocks':4,'control_blocks':0,'smoke_blocks':1,'total_blocks':5,
          'quality_arms':list(QUALITY_ARMS),'quality_cases':['short','pause_long'],
          'boundary_scope':'separate acceptance evidence; excluded from 80 formal latency trials'},
        'blocks':schedule(),'pose_image':base64.b64encode(pose).decode(),
        'pose_sha256':hashlib.sha256(pose).hexdigest(),
        'common':{'idle_policy':'disabled_fixed_pose','size':[320,544],'fps':20,'steps':3,
          'render_seed':42,'llm_temperature':0.0,'voice_mode':'simulated_microphone_vad',
          'main_trials':80,'secondary_trials':0,'smoke_trials':4}}
    atomic(path,plan)
    return plan


def remaining(plan):
    return plan['maximum_seconds']-(time.time()-plan['job_started_epoch'])


def browser_rows(output):
    """Read durable telemetry, including failures; never replace it with ACKs."""
    path=output.parent/('browser-metrics-'+output.name+'.jsonl')
    if not path.exists():return []
    rows=[]
    for number,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():continue
        value=json.loads(line)
        if not isinstance(value,dict):raise ValueError(f'Invalid browser telemetry row {number}')
        if value.get('run_id')==output.name:rows.append(value)
    return rows


def ack_valid(value,block):
    expected={trial['trial_id'] for trial in block['trials']}
    supplied=value.get('completed_trial_ids',[])
    return (value.get('event')=='complete' and value.get('block_id')==block['block_id']
        and isinstance(supplied,list) and len(supplied)==len(set(supplied))
        and set(supplied)==expected and value.get('trial_count')==len(expected))


def finite_positive(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0


def measurement_issues(row):
    issues=[]
    if row.get('outcome')!='complete' or row.get('timed_out'):issues.append('not_successful')
    if (row.get('page_visibility_at_start')!='visible' or row.get('page_visibility_at_end')!='visible'
            or row.get('hidden_during_turn') or row.get('hidden_during_input')):issues.append('not_continuously_visible')
    if row.get('audio_context_state_at_end')!='running' or row.get('audio_context_not_running_during_turn'):
        issues.append('audio_context_not_running')
    required=['first_non_silent_audio_output_estimated_s','first_frame_draw_s','both_media_ready_s','elapsed_s']
    if row.get('input_mode')=='simulated_microphone_vad':
        required+=['speech_end_to_first_non_silent_audio_estimated_s','speech_end_to_first_frame_draw_s','speech_end_to_both_media_ready_s']
    if any(not finite_positive(row.get(key)) for key in required):issues.append('missing_e2e_measurement')
    if all(finite_positive(row.get(key)) for key in required[:3]):
        if abs(row['both_media_ready_s']-max(row['first_non_silent_audio_output_estimated_s'],row['first_frame_draw_s']))>1e-6:
            issues.append('inconsistent_both_ready')
    return issues


def validate_block(output,block,rows=None,require_clean=False):
    ack=read(output/'blocks'/block['block_id']/'browser-ack.json')
    if not ack_valid(ack,block):raise ValueError('Invalid completed block receipt: '+block['block_id'])
    rows=browser_rows(output) if rows is None else rows
    matching=[row for row in rows if row.get('block_id')==block['block_id']]
    expected={trial['trial_id']:trial for trial in block['trials']}
    ids=[row.get('trial_id') for row in matching]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected):
        raise ValueError('Browser rows missing, duplicate or unexpected: '+block['block_id'])
    failed=0;issues={}
    for row in matching:
        trial=expected[row['trial_id']]
        for key in ('prompt_id','input_mode','seed','temperature','round'):
            if row.get(key)!=trial.get(key):raise ValueError('Browser trial mismatch: '+row['trial_id']+' '+key)
        if row.get('arm')!=block['arm'] or row.get('backend')!=block['backend']:
            raise ValueError('Browser arm mismatch: '+row['trial_id'])
        if row.get('outcome')!='complete':failed+=1
        found=measurement_issues(row)
        if found:issues[row['trial_id']]=found
        folder=output/'blocks'/block['block_id']/'trials'/row['trial_id']
        # Explicit fixture/VAD failure can happen before the server sees a turn.
        # Every completed server turn must have real saved media and metadata.
        if row.get('outcome')=='complete':
            if not (folder/'metadata.json').is_file() or not (folder/'media.ndjson').is_file():
                raise ValueError('Completed trial has no native evidence: '+row['trial_id'])
            native=read(folder/'metadata.json')
            if (native.get('outcome')!='complete' or native.get('trial_id')!=row['trial_id']
                    or native.get('prompt_id')!=trial['prompt_id'] or native.get('seed')!=trial['seed']
                    or not finite_positive(native.get('renderer_frames'))
                    or not finite_positive(native.get('renderer_pcm_samples'))
                    or (folder/'media.ndjson').stat().st_size==0):
                raise ValueError('Completed native evidence mismatch: '+row['trial_id'])
    if ack.get('failed_trial_count')!=failed:raise ValueError('Browser failure count differs from durable rows')
    if require_clean and (failed or issues):raise ValueError('Smoke requires four valid successful visible E2E turns')
    return {'block_id':block['block_id'],'trials':len(matching),'failed_trials':failed,
            'invalid_e2e_trials':issues,'valid_e2e_trials':len(matching)-len(issues),'rows':matching}


def rolling_projection(output,plan):
    """Forecast all remaining work from actual modality/stage durations.

The first process warmup is cold, so it is not extrapolated to every restart.
Before this run has restart evidence, use job 746116's observed 224.017-second
non-smoke preparation plus 15% (257.620 seconds) for every pending block.
Then use this run's observed mean plus 15%, with a 60-second floor and teardown.
"""
    rows=browser_rows(output);groups={};warm_starts=[];completed=[];pending=[]
    for block in plan['blocks']:
        folder=output/'blocks'/block['block_id']
        if not (folder/'browser-ack.json').exists():pending.append(block);continue
        check=validate_block(output,block,rows,require_clean=block['stage']=='smoke')
        start=read(folder/'browser-started.json')['time'];end=read(folder/'browser-ack.json')['time']
        if end<=start:raise ValueError('Invalid browser block duration')
        costs=[]
        for row in check['rows']:
            duration=max(0,float(row.get('elapsed_s',0)))
            if row.get('input_mode')=='simulated_microphone_vad' and finite_positive(row.get('fixture_sample_rate')):
                duration+=(row.get('input_speech_end_sample',0)+1)/row['fixture_sample_rate']+max(0,row.get('vad_endpoint_delay_s',0))
            costs.append(duration)
        overhead=max(0,(end-start)-sum(costs))/len(costs)
        for row,cost in zip(check['rows'],costs):
            groups.setdefault((block['stage'],row['input_mode']),[]).append(cost+overhead)
        timing=folder/'controller-timing.json'
        if block['stage']!='smoke' and timing.exists():
            value=read(timing);duration=value['ready_epoch']-value['prepared_epoch']
            if duration>0:warm_starts.append(duration)
        completed.append(block)
    if not completed:return None
    # Use a larger margin while there are only four smoke observations.
    margin=1.35 if len(completed)<3 else 1.20
    expected_trials_s=0;rates={}
    for block in pending:
        for trial in block['trials']:
            key=(block['stage'],trial['input_mode'])
            samples=groups.get(key) or groups.get(('main',key[1])) or groups.get(('smoke',key[1]))
            if not samples:raise ValueError('No measured modality duration for projection')
            mean=statistics.mean(samples);rates['/'.join(key)]=mean
            expected_trials_s+=mean
    restart_s=max(60,statistics.mean(warm_starts)*1.15) if warm_starts else INITIAL_RESTART_ALLOWANCE_S
    missing_quality=sum(not (output/'quality'/arm/'complete.json').exists() for arm in QUALITY_ARMS)
    missing_boundary=sum(not boundary_completed(output,arm) for arm in BOUNDARY_ARMS)
    estimate=(expected_trials_s*margin+len(pending)*(restart_s+20)+missing_quality*QUALITY_ALLOWANCE_PER_ARM_S
              +missing_boundary*BOUNDARY_ALLOWANCE_PER_ARM_S+120)
    available=remaining(plan)
    return {'elapsed_allocation_s':time.time()-plan['job_started_epoch'],
        'completed_blocks':len(completed),'remaining_blocks':len(pending),
        'remaining_trials':sum(len(b['trials']) for b in pending),'mean_trial_wall_s_by_stage_modality':rates,
        'trial_margin':margin,'warm_restart_observations_s':warm_starts,'restart_allowance_s':restart_s,
        'restart_allowance_source':'current_run_observed_mean_plus_15_percent' if warm_starts else 'diagnostic_746116_224.017s_plus_15_percent',
        'teardown_allowance_per_block_s':20,'remaining_quality_arms':missing_quality,
        'quality_allowance_per_arm_s':QUALITY_ALLOWANCE_PER_ARM_S,
        'remaining_boundary_arms':missing_boundary,'boundary_allowance_per_arm_s':BOUNDARY_ALLOWANCE_PER_ARM_S,
        'remaining_seconds_estimate':estimate,'remaining_reserved_seconds':available,
        'fits_reservation':estimate<=available,'method':'actual block wall time allocated across observed modality durations; all planned trials retained'}


def boundary_completed(output,arm):
    try:
        value=read(output/'boundary'/arm/'complete.json')
        return (value.get('status')=='passed' and value.get('arm')==arm
                and str(value.get('job_id',value.get('run_id')))==output.name)
    except (OSError,ValueError,AttributeError):
        return False


def validate_quality(output):
    for arm in QUALITY_ARMS:
        folder=output/'quality'/arm
        completion=read(folder/'complete.json')
        if completion.get('arm')!=arm or set(completion.get('cases',[]))!={'short','pause_long'}:
            raise ValueError('Incomplete quality cases: '+arm)
        for name in ('short','pause_long'):
            case=folder/name;result=read(case/'result.json')
            if (result.get('interrupted') or not isinstance(result.get('done'),dict)
                    or result['done'].get('cancelled') or not finite_positive(result.get('frames'))
                    or not finite_positive(result.get('audio_s')) or not (case/'reply.wav').is_file()
                    or len(list((case/'frames').glob('*.jpg')))!=result['frames']):
                raise ValueError('Incomplete quality media: '+arm+'/'+name)


def require_boundary(output):
    for arm in BOUNDARY_ARMS:
        if not boundary_completed(output,arm):
            raise ValueError('Missing or unsuccessful matching boundary receipt: '+arm)


def finish_validation(output,plan):
    rows=browser_rows(output)
    expected={trial['trial_id'] for block in plan['blocks'] for trial in block['trials']}
    if len(rows)!=len(expected) or {row.get('trial_id') for row in rows}!=expected:
        raise ValueError('Experiment browser rows not exactly the declared trial set')
    blocks=[validate_block(output,block,rows,require_clean=block['stage']=='smoke') for block in plan['blocks']]
    validate_quality(output)
    require_boundary(output)
    return {'time':time.time(),'blocks':len(blocks),'trials':len(rows),
        'failed_trials':sum(b['failed_trials'] for b in blocks),
        'valid_e2e_trials':sum(b['valid_e2e_trials'] for b in blocks),
        'invalid_e2e_trials':{k:v for b in blocks for k,v in b['invalid_e2e_trials'].items()},
        'quality_arms':len(QUALITY_ARMS),'quality_clips':len(QUALITY_ARMS)*2,
        'boundary_status':'matching_passed_receipt_verified',
        'scope':'all declared latency attempts and fixed PCM media accounted for; failures retained; separate boundary receipt passed; individual boundary evidence and human quality assessments still required'}


def status(output, block, plan):
    ack=output/'blocks'/block['block_id']/'browser-ack.json'
    if ack.exists():
        value=read(ack)
        if not ack_valid(value,block):return 'failed'
        if block['stage']=='smoke':
            try:validate_block(output,block,require_clean=True)
            except (ValueError,OSError,KeyError):return 'failed'
        return 'complete'
    state=read(output/'ablation-state.json')
    started=state.get('ready_epoch',time.time())
    if remaining(plan)<120 or time.time()-started>1800:
        return 'failed'
    heartbeat=output/'browser-heartbeat.json'
    if heartbeat.exists():
        latest=read(heartbeat).get('time',0)
        if time.time()-max(started,latest)>300:return 'failed'
    elif time.time()-started>300:return 'failed'
    return 'running'


def quality(root, output, block):
    """Frozen PCM and pose render-only control; never included in E2E results."""
    import httpx
    sys.path.insert(0,str(root))
    from benchmark_ab import Capture, wav_pcm
    arm=block['arm']
    dest=output/'quality'/arm
    if dest.exists():
        assert (dest/'complete.json').exists(),'Incomplete quality output needs review'
        print('Quality already collected',flush=True)
        return
    dest.mkdir(parents=True)
    fixture=root/'fixtures/frozen'
    raw=(fixture/'render.wav').read_bytes()
    pcm,rate=wav_pcm(raw)
    long_pcm=pcm+bytes(rate*2)+pcm
    assert len(long_pcm)/(rate*2)<30
    records=[]
    with httpx.Client(timeout=180) as client:
        for label,audio in [('short',raw),('pause_long',wav(long_pcm,rate))]:
            task=uuid.uuid4().hex
            cap=Capture(label,.55)
            try:
                response=client.post('http://127.0.0.1:19600/fyp/render',files={
                    'audio':('fixture.wav',audio,'audio/wav'),
                    'image':('pose.jpg',(fixture/'pose.jpg').read_bytes(),'image/jpeg'),
                    'identity':('avatar.png',(fixture/'avatar.png').read_bytes(),'image/png')},
                    data={'task_id':task,'streaming':'0','edits':'[]','prompt':'人物面对镜头，自然说话，保持外观和背景一致。',
                          **({'validated_stream':'1'} if arm=='g' else {})})
                response.raise_for_status()
                with client.stream('GET','http://127.0.0.1:19600/fyp/chunks/'+task) as stream:
                    stream.raise_for_status()
                    for line in stream.iter_lines():
                        if line.strip():cap.add(json.loads(line))
                cap.finished=time.monotonic()
                record=cap.save(dest,source=(fixture/'pose.jpg').read_bytes(),encode_video=False)
                record['input_wav_sha256']=hashlib.sha256(audio).hexdigest()
                record['scope']='fixed PCM render-only quality/attribution control; excluded from E2E'
                record['validated_stream_renderer']=arm=='g'
                atomic(dest/label/'result.json',record)
                records.append(record)
            finally:
                client.post('http://127.0.0.1:19600/fyp/cancel/'+task)
    atomic(dest/'complete.json',{'arm':arm,'block_id':block['block_id'],'cases':[r['name'] for r in records]})
    print('Frozen quality clips saved: '+arm,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare-fixtures','next-block','ready','status','quality','boundary-check','finish'])
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('LIVEACT_ROOT','.')))
    parser.add_argument('--job-id',default=os.environ.get('SLURM_JOB_ID'))
    parser.add_argument('--block-id')
    args=parser.parse_args()
    assert args.job_id and args.job_id.isdigit()
    root=args.root.resolve();output=root/'results'/args.job_id
    if args.command=='prepare-fixtures':
        prepare_fixtures(root);return 0
    plan=initial(root,output,args.job_id)
    blocks=plan['blocks']
    if args.command=='next-block':
        projection=rolling_projection(output,plan)
        if projection:
            atomic(output/'rolling-budget-projection.json',projection)
            atomic(output/'budget-projections'/f"after-{projection['completed_blocks']:02d}-blocks.json",projection)
            if not projection['fits_reservation']:
                atomic(output/'ablation-state.json',{'schema_version':1,'run_id':args.job_id,'phase':'budget_stop',
                    'reason':'remaining declared experiment no longer fits current allocation; no samples silently dropped',
                    'projection':projection})
                raise RuntimeError('Projected remaining work exceeds current bounded allocation; preserve evidence and request review')
        for block in blocks:
            ack=output/'blocks'/block['block_id']/'browser-ack.json'
            if ack.exists():
                assert ack_valid(read(ack),block),'Previous browser block receipt invalid; preserve evidence and stop'
                continue
            if remaining(plan)<600:raise RuntimeError('Insufficient reserved GPU time for another block; stop before budget ceiling')
            state={**block,'schema_version':1,'run_id':args.job_id,'phase':'warming',
                'pose_image':plan['pose_image'],'idle_policy':'disabled_fixed_pose','prepared_epoch':time.time()}
            atomic(output/'ablation-state.json',state)
            print('\t'.join([block['block_id'],block['backend'],block['gateway_module'],block['audio_admission'],str(block['first_buffer_s'])]))
            return 0
        atomic(output/'ablation-state.json',{'schema_version':1,'run_id':args.job_id,'phase':'complete'})
        return 3
    block=next((b for b in blocks if b['block_id']==args.block_id),None)
    if args.command=='finish':
        atomic(output/'experiment.complete.json',finish_validation(output,plan))
        return 0
    if args.command=='boundary-check':
        assert args.block_id=='main-r1-g','Boundary check requires the warmed candidate round-one block'
        require_boundary(output)
        print('Matching passed candidate boundary receipt verified',flush=True)
        return 0
    assert block is not None,'Unknown block'
    if args.command=='ready':
        state=read(output/'ablation-state.json')
        assert state['block_id']==args.block_id and state['phase']=='warming'
        state.update(phase='ready',ready_epoch=time.time())
        atomic(output/'ablation-state.json',state)
        atomic(output/'blocks'/block['block_id']/'controller-timing.json',
            {key:state[key] for key in ('block_id','prepared_epoch','ready_epoch')})
    elif args.command=='status':
        value=status(output,block,plan)
        if value=='complete' and block['stage']=='smoke':
            projection=rolling_projection(output,plan)
            atomic(output/'smoke-budget-projection.json',projection)
            if not projection['fits_reservation']:value='failed'
        print(value)
    elif args.command=='quality':
        if remaining(plan)<600:
            raise RuntimeError('Insufficient reserved time for quality captures and cleanup')
        quality(root,output,block)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
