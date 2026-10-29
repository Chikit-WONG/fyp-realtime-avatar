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
    script = '/data/user/ckwong627/workdir/fyp-dh-engine-sr2-ab-20261026-r1/payload/gateway_worker_contract.py'
    worker_python = '/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1/conda/liveact/bin/python'
    with tempfile.TemporaryDirectory(prefix='dh-r6-contract-', dir='/state') as directory:
        root = Path(directory)
        with (root/'server.log').open('wb') as log:
            child = subprocess.Popen([worker_python,'-u','-B',script,'--worker',str(root)],
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                until = time.monotonic()+25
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
