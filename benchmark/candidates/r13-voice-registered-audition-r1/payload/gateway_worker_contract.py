"""Two real Conda interpreters, real HTTP, upstream client and Flask admission.

CPU-only: mask lookup and completion are stubs; model execution is excluded.
The upstream preparation handler and optimization policy remain unchanged.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace


def worker(root):
    sys.path.insert(0, '/opt/liveact')
    from flask import Flask, jsonify
    from werkzeug.serving import make_server
    from liveact_experiments.web_api import ExperimentApi
    from liveact_experiments.flex_plan import resolve_chunk_plan
    from liveact_experiments.variants import get_variant
    from liveact_experiments.optimization_policy import validate_run

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    policy_env = json.loads(os.environ['DH_CPU_WORKER_ENV_JSON'])
    queued, statuses = [], {}

    def submit(params):
        queued.append(params)
        (root/'queued.json').write_text(json.dumps(queued))
        variant = get_variant(params['variant'])
        try:
            validate_run(variant, resolve_chunk_plan(params['chunk_schedule'], variant), policy_env)
            statuses[params['preparation_id']] = {'status':'ready','cpu_stub_completion_only':True}
        except ValueError as exc:
            statuses[params['preparation_id']] = {'status':'failed','error':str(exc)}

    api = ExperimentApi(root=root/'runs', gallery_root=root/'gallery',
                        mask_model_dir=root/'unused-no-model', engine_resolution=(352,608),
                        engine_world_size=1, submit_run=lambda _: None,
                        submit_preparation=submit, default_chunk_schedule=(1,2,4))
    record = SimpleNamespace(status='ready', revision=1,
                             original_path=str(root/'fake-avatar'), edited_mask_path=str(root/'fake-mask'))
    api.mask_manager.get = lambda _: record
    app = Flask(__name__)
    app.register_blueprint(api.blueprint())

    # This CPU-only worker exercises the production read endpoint and gateway observer.
    from liveact_experiments.events import RunRecord
    run = 'v-cpu-owned-prompt-state'
    folder = api.root/run; folder.mkdir()
    rec = RunRecord(run,folder,'V',(352,608),status='running');api.runs.add(rec)
    plan = dict(command_id='101',terminal=False,stage_index=707,first_index=5793,end_index=5801)
    memory = hasattr(api, 'begin_prompt_state')
    if memory:
        api.begin_prompt_state(run);api.publish_prompt_state(run,plan)
    (folder/'stream_prompt_state.json').write_text('{')
    @app.post('/_cpu-plan-terminal')
    def cpu_terminal():
        assert memory
        api.publish_prompt_state(run,dict(plan,terminal=True,stage_index=710,first_index=5833,end_index=5841))
        return jsonify(ok=True)

    @app.get('/api/preparations/<ident>')
    def completed(ident):
        return jsonify(preparation_id=ident, **statuses[ident])

    server = make_server('127.0.0.1', 0, app)
    server.timeout = .2
    (root/'port.json').write_text(json.dumps({'port':server.server_port,'pid':os.getpid(),
                                             'worker_prefix':sys.prefix}))
    started = time.monotonic()
    try:
        while time.monotonic()-started < 80 and not (root/'stop').exists():
            server.handle_request()
    finally:
        server.server_close()
        api._frame_encoder.shutdown(wait=True)


def gateway():
    import asyncio
    import hashlib
    import httpx
    from server.config import Config
    from server.avatar.liveact_client import LiveActClient

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    cfg = Config().models
    assert (cfg.liveact_resolution, cfg.liveact_chunk_schedule, cfg.liveact_variant) == ('352x608','1,2,4','V')
    voice = Path('/cache/chatterbox-voices/spk_bcec238c7c9543fe')
    assert hashlib.sha256((voice/'reference.wav').read_bytes()).hexdigest() == 'cd9a9b499f346fc95b6d67daec7ef0bf8ecddfde019b264d0fc955679eae1b14'
    meta = json.loads((voice/'metadata.json').read_text())
    assert meta['id'] == 'spk_bcec238c7c9543fe' and meta['prompt_text'].strip() and meta['duration'] == 3.48
    default = Path('/data/models/chatterbox-20260921/reference/reference_female_50_60_clean.wav')
    assert hashlib.sha256(default.read_bytes()).hexdigest() == 'ec4804f2c4a8d5df6e6c797dfca443ca8915aa5033c2cbfea9ecb9aa448a5360'
    script = '/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261111-r1/payload/gateway_worker_contract.py'
    worker_python = '/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1/conda/liveact/bin/python'
    with tempfile.TemporaryDirectory(prefix='dh-r6-contract-', dir='/state') as directory:
        root = Path(directory)
        with (root/'server.log').open('wb') as log:
            child = subprocess.Popen([worker_python,'-u','-B',script,'--worker',str(root)],
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                until = time.monotonic()+165
                while not (root/'port.json').exists():
                    assert child.poll() is None, (root/'server.log').read_text(errors='replace')[-2000:]
                    assert time.monotonic() < until, 'CPU-only worker startup timeout'
                    time.sleep(.1)
                info = json.loads((root/'port.json').read_text())
                assert info['worker_prefix'].endswith('/conda/liveact') and info['pid'] == child.pid

                async def probe(resolution, schedule):
                    client = LiveActClient('http://127.0.0.1:'+str(info['port']), 'cpu-avatar', 1, 'V',
                                           resolution=resolution, chunk_schedule=schedule)
                    try:
                        return await client.prepare()
                    finally:
                        await client.client.aclose()

                try:
                    asyncio.run(probe('256x416','1,2'))
                except httpx.HTTPStatusError as exc:
                    assert exc.response.status_code == 400
                    assert exc.response.json()['error'] == 'this process serves 352x608'
                else:
                    raise AssertionError('Old resolution must be refused by actual route')
                try:
                    asyncio.run(probe('352x608','1,2'))
                except RuntimeError as exc:
                    assert 'full-phase warmup' in str(exc)
                else:
                    raise AssertionError('Old schedule must fail actual worker policy')
                result = asyncio.run(probe(cfg.liveact_resolution,cfg.liveact_chunk_schedule))
                assert result['status'] == 'ready' and result['cpu_stub_completion_only']
                new = json.loads((root/'queued.json').read_text())[-1]
                assert new['resolution'] == [352,608] and new['chunk_schedule'] == [1,2,4]

                async def prompt_observation():
                    from engine import playback_rewind as rewind
                    from engine import avatar_actions
                    from unittest.mock import patch
                    from engine import avatar_scene
                    from engine.playback_feedback import NativePlaybackFeedback
                    import struct
                    base_url='http://127.0.0.1:'+str(info['port'])
                    client=LiveActClient(base_url,'cpu-avatar',1,'V',resolution='352x608',chunk_schedule='1,2,4')
                    old_state=(('cpu-session','v-cpu-owned-prompt-state'),100,9999999999.)
                    live=SimpleNamespace(sid='cpu-session',run_id='v-cpu-owned-prompt-state',alive=True,_closed=False,
                        _dh_gesture=old_state,_dh_gesture_dispatched=old_state,_dh_release_owner=old_state,
                        _dh_release_hold=True,_pending_action='',_dh_gesture_lock=asyncio.Lock(),video_frames=5793,
                        client=client,_dh_idle_pacer=None)
                    strict=os.environ.get('DH_OWNED_RELEASE_PRESENTED','0')=='1'
                    video=SimpleNamespace(_drawn=5792,_drawn_run_id=live.run_id,_source_run_id=live.run_id,
                        _drawn_generation=1,_source_generation=2,fps=20.,_trace_identity_by_pts={},_source_pts_by_identity={})
                    pacer=SimpleNamespace(video=video,presented=None)
                    live._dh_idle_pacer=pacer;live._rewind_generation=2
                    async def encoded(codec):return SimpleNamespace(timestamp=5840*4500)
                    async def packet(data):pass
                    async def text(data):pass
                    sender=SimpleNamespace(_ssrc=42,_next_encoded_frame=encoded,transport=SimpleNamespace(_send_rtp=packet))
                    feedback=NativePlaybackFeedback(sender,video,SimpleNamespace(send_text=text),pacer)
                    finished=[]
                    async def finish(**kwargs):finished.append(kwargs)
                    live.finish=finish
                    async def old_observer():await asyncio.Event().wait()
                    old=asyncio.create_task(old_observer());live._dh_gesture_task=old;await asyncio.sleep(0)
                    try:
                        with patch.object(avatar_scene,'busy',lambda _:False),patch.object(avatar_scene,'cue_busy',lambda _:False):
                            await rewind.adopt_owned_release(live,old_state,dict(version=1,command_id='100',release_id='101'))
                            task=live._dh_gesture_task
                            res=await client.client.get(base_url+'/api/runs/v-cpu-owned-prompt-state/prompt-plan')
                            expected_memory=os.environ['DH_CPU_EXPECT_PROMPT_MEMORY']=='1'
                            assert (res.status_code==200)==expected_memory, (res.status_code,expected_memory)
                            if res.status_code==409:
                                try:await task
                                except httpx.HTTPStatusError as exc:assert exc.response.status_code==409
                                else:raise AssertionError('baseline must fail closed on unreadable plan')
                                assert finished==[dict(force_cancel=True)]
                                return dict(memory=False,baseline_409_fail_closed=True)
                            assert res.status_code==200 and res.json()['state_transport']=='owner-memory-v1'
                            assert not res.json()['terminal'] and not task.done()
                            terminal=await client.client.post(base_url+'/_cpu-plan-terminal');terminal.raise_for_status()
                            await asyncio.sleep(.15)
                            assert not task.done() and live._dh_release_hold, 'terminal metadata alone cannot release ungenerated frames'
                            live.video_frames=5841
                            if strict:
                                await asyncio.sleep(.2)
                                assert not task.done() and live._dh_release_hold, 'generated boundary is not a presentation receipt'
                                video._drawn=5840;video._drawn_generation=2
                                video._source_pts_by_identity[(live.run_id,5840)]=292.
                                video._trace_identity_by_pts[5840*4500]=(live.run_id,5840)
                                await sender._next_encoded_frame(None)
                                await sender.transport._send_rtp(struct.pack('!BBHII',128,96,1,987654321,42)+b'x')
                                assert not feedback.acknowledge(987654322)
                                await asyncio.sleep(.2)
                                assert not task.done() and live._dh_release_hold, 'emission is not presentation'
                                assert feedback.acknowledge(987654321)
                            await asyncio.wait_for(task,3)
                            assert not finished and not live._dh_release_hold
                            return dict(memory=True,actual_gateway_observer=True,terminal_and_generated_boundary_required=True,
                                native_presented_boundary_required=strict,production_native_RTP_mapper=True,
                                test_scope='Actual worker HTTP and gateway observer with synthetic RTP packets; not browser or physical display',
                                invalid_disk_ignored_in_favor_of_exact_owner_snapshot=True)
                    finally:
                        for t in (old,getattr(live,'_dh_gesture_task',None)):
                            if t and not t.done():t.cancel();await asyncio.gather(t,return_exceptions=True)
                        await feedback.close()
                        await client.client.aclose()
                if os.environ.get('DH_CPU_OWNED_PROMPT_STATE_CHECK')=='1':
                    prompt_result=asyncio.run(prompt_observation())
                    print('PROMPT_STATE_REAL_HTTP '+json.dumps(prompt_result),flush=True)
                else:
                    print('PROMPT_STATE_OBSERVER_NOT_APPLICABLE_LEGACY_ARM',flush=True)
            finally:
                (root/'stop').write_text('CPU protocol check finished\n')
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)
    print(json.dumps({'gateway_worker_contract':True,'real_HTTP_two_actual_conda_prefixes':True,
                      'old_resolution_rejected':True,'old_schedule_rejected_by_worker_policy':True,
                      'corrected_request_admitted':True,'both_authorized_voice_refs_verified':True,
                      'gpu_used':False,'real_model_or_video_inference':False}))


if sys.argv[1:2] == ['--worker']:
    worker(Path(sys.argv[2]))
else:
    gateway()
