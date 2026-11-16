"""CPU-only HTTP contracts: no model import, GPU, or real avatar preparation."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import Flask

from liveact_experiments.web_api import ExperimentApi


@pytest.fixture
def service(tmp_path, monkeypatch):
    submitted, preparations = [], []
    api = ExperimentApi(
        root=tmp_path / "runs",
        gallery_root=tmp_path / "gallery",
        mask_model_dir=tmp_path / "unused-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=submitted.append,
        submit_preparation=preparations.append,
    )
    avatar = tmp_path / "avatar.png"
    mask = tmp_path / "mask.png"
    avatar.write_bytes(b"fake-avatar")
    mask.write_bytes(b"fake-mask")
    record = SimpleNamespace(
        status="ready", revision=1, prepare_ms=0.0,
        original_path=str(avatar), edited_mask_path=str(mask),
        to_dict=lambda: {"avatar_id": "test-avatar", "revision": 1},
    )
    monkeypatch.setattr(api.mask_manager, "get", lambda _: record)
    app = Flask(__name__)
    app.register_blueprint(api.blueprint())
    yield app.test_client(), api, submitted, preparations
    api._frame_encoder.shutdown(wait=True)


def run_payload(**updates):
    return {
        "avatar_id": "test-avatar", "mask_revision": 1,
        "variant": "V", "resolution": "256x416", "streaming_audio": True,
        **updates,
    }


@pytest.mark.parametrize("schedule, canonical, plan_name", [
    ([1, 2, 2, 2], [1, 2], "flex-v1-1-2"),
    ("1, 2, 4, 4", [1, 2, 4], "flex-v1-1-2-4"),
    ("1, 1, 2, 4, 4", [1, 1, 2, 4], "flex-v1-1-1-2-4-4-2-4"),
    ("[1,5,2,2]", [1, 5, 2], "micro_steady2"),
])
def test_run_resolves_schedule_once_and_persists_it(service, schedule, canonical, plan_name):
    client, api, submitted, _ = service
    response = client.post("/api/runs", json=run_payload(chunk_schedule=schedule))
    assert response.status_code == 202, response.get_json()
    accepted = response.get_json()
    assert accepted["chunk_schedule"] == canonical
    assert accepted["chunk_plan"] == plan_name
    assert submitted[0]["chunk_schedule"] == canonical
    config = json.loads((api.root / accepted["run_id"] / "config.json").read_text())
    assert config["chunk_schedule"] == canonical
    assert config["chunk_plan"]["name"] == plan_name
    assert config["effective_execution"]["denoise_steps"] == 2
    assert config["effective_execution"]["precompute_steps"] == (1 if canonical == [1, 5, 2] else 0)
    assert api.runs.require(accepted["run_id"]).variant == "V"


def test_service_default_and_explicit_override_are_independent(service):
    client, api, submitted, _ = service
    api.default_chunk_schedule = (1, 2, 4)
    capabilities = client.get("/api/chunk-schedules").get_json()
    assert capabilities["default_chunk_schedule"] == [1, 2, 4]
    assert capabilities["repeat_last"] is True
    assert capabilities["presets"][0]["output_frames"] == [1, 20, 8]
    assert capabilities["presets"][-1]["chunk_schedule"] == [1, 1, 2, 4]
    assert client.post("/api/runs", json=run_payload()).status_code == 202
    assert client.post("/api/runs", json=run_payload(chunk_schedule=[1, 5, 2])).status_code == 202
    assert [item["chunk_schedule"] for item in submitted] == [[1, 2, 4], [1, 5, 2]]


def test_omitted_variant_uses_v_and_service_schedule_in_preparation_and_run(service):
    client, api, submitted, preparations = service
    api.default_chunk_schedule = (1, 2)
    payload = run_payload()
    del payload["variant"]
    assert client.post("/api/preparations", json=payload).status_code == 202
    assert client.post("/api/runs", json=payload).status_code == 202
    for queued in [preparations[0], submitted[0]]:
        assert queued["variant"] == "V"
        assert queued["chunk_schedule"] == [1, 2]


@pytest.mark.parametrize("variant", ["A", "F"])
def test_explicit_legacy_variant_does_not_inherit_v_service_schedule(service, variant):
    client, api, submitted, preparations = service
    api.default_chunk_schedule = (1, 2, 4)
    payload = run_payload(variant=variant)
    assert client.post("/api/preparations", json=payload).status_code == 202
    assert client.post("/api/runs", json=payload).status_code == 202
    for queued in [preparations[0], submitted[0]]:
        assert queued["variant"] == variant
        assert queued["chunk_schedule"] is None


@pytest.mark.parametrize("schedule", [
    [], [1, 0], [1, -2], [1, True], [1, 2.5], [1, 3],
    "1,,2", "wrong", "1,2,4,2", {"values": [1, 2]},
])
def test_invalid_schedule_is_rejected_before_queue_or_run_artifacts(service, schedule):
    client, api, submitted, _ = service
    response = client.post("/api/runs", json=run_payload(chunk_schedule=schedule))
    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"]
    assert submitted == []
    assert not list(api.root.glob("v-*"))


def test_schedule_validation_also_applies_to_preparation(service):
    client, _, _, preparations = service
    response = client.post("/api/preparations", json=run_payload(chunk_schedule=[1, 2, 4, 4]))
    assert response.status_code == 202
    assert response.get_json()["chunk_schedule"] == [1, 2, 4]
    assert preparations[0]["chunk_schedule"] == [1, 2, 4]
    invalid = client.post("/api/preparations", json=run_payload(chunk_schedule=[1, 3]))
    assert invalid.status_code == 400
    assert len(preparations) == 1


@pytest.mark.parametrize("updates", [{"variant": "I"}, {"variant": "A"}, {"variant": "R"}])
def test_schedule_is_v_only(service, updates):
    client, _, submitted, _ = service
    response = client.post("/api/runs", json=run_payload(chunk_schedule=[1, 2], **updates))
    assert response.status_code == 400
    assert "variant V" in response.get_json()["error"]
    assert not submitted


def test_multi_rank_worker_rejects_v_schedule(service):
    client, api, submitted, _ = service
    api.engine_world_size = 2
    response = client.post("/api/runs", json=run_payload(chunk_schedule=[1, 2]))
    assert response.status_code == 400
    assert "single Wan rank" in response.get_json()["error"]
    assert not submitted


def test_flexible_schedule_rejects_first_frame_audio_diagnostics_before_queue(service):
    client, api, submitted, _ = service
    response = client.post("/api/runs", json=run_payload(
        chunk_schedule=[1, 2, 4], first_frame_audio_mode="unmuted-single",
    ))
    assert response.status_code == 400
    assert "first_frame_audio_mode=legacy-muted" in response.get_json()["error"]
    assert not submitted
    assert not list(api.root.glob("v-*"))
    legacy = client.post("/api/runs", json=run_payload(
        chunk_schedule=[1, 5, 2], first_frame_audio_mode="unmuted-single",
    ))
    assert legacy.status_code == 202


def test_non_v_without_override_preserves_legacy_plan(service):
    client, _, submitted, _ = service
    response = client.post("/api/runs", json=run_payload(variant="A"))
    assert response.status_code == 202
    assert response.get_json()["chunk_plan"] == "native"
    assert submitted[0]["chunk_schedule"] is None


def test_multipart_audio_accepts_csv_schedule(service):
    client, _, submitted, _ = service
    payload = run_payload(streaming_audio="false", chunk_schedule="1,2,2")
    payload["audio"] = (io.BytesIO(b"fake-audio"), "audio.wav")
    response = client.post("/api/runs", data=payload, content_type="multipart/form-data")
    assert response.status_code == 202, response.get_json()
    assert submitted[0]["chunk_schedule"] == [1, 2]
    assert Path(submitted[0]["audio_path"]).read_bytes() == b"fake-audio"


def test_readonly_validation_endpoints_expose_frozen_config_and_event_cursor(service):
    client, api, _, _ = service
    accepted = client.post("/api/runs", json=run_payload(chunk_schedule=[1, 2])).get_json()
    run_id = accepted["run_id"]
    assert client.get(f"/api/runs/{run_id}/config.json").get_json()["chunk_schedule"] == [1, 2]
    assert client.get(f"/api/runs/{run_id}/status.json").get_json()["status"] == "queued"
    first = client.get(f"/api/runs/{run_id}/events.json").get_json()
    assert [event["event"] for event in first["events"]] == ["queued"]
    api.publish(run_id, "cancelled")
    later = client.get(f"/api/runs/{run_id}/events.json?after=1").get_json()
    assert [event["event"] for event in later["events"]] == ["cancelled"]
    assert later["terminal"] is True
    assert client.get(f"/api/runs/{run_id}/events.json?after=-1").status_code == 400
    assert client.get("/api/runs/unknown/events.json").status_code == 404
    assert client.get("/api/health").get_json()["queued_or_live_runs"] == 0


def test_audio_truncate_never_rewinds_before_consumed_boundary(service):
    client, api, _, _ = service
    accepted = client.post("/api/runs", json=run_payload()).get_json()
    run_id = accepted["run_id"]
    record = api.runs.require(run_id)
    pcm = record.directory / "stream_audio.pcm"
    sample_rate = 24000
    pcm.write_bytes(b"\0\0" * sample_rate * 3)
    api._stream_consumed_until[run_id] = 2.0

    response = client.post(
        f"/api/runs/{run_id}/audio/truncate",
        json={"keep_seconds": 0.5, "use_consumed_boundary": True},
    )

    assert response.status_code == 200
    assert response.get_json()["keep_seconds"] == 2.0
    assert pcm.stat().st_size == 2 * sample_rate * 2
    assert api._stream_rewind_bytes[run_id] == pcm.stat().st_size


@pytest.mark.parametrize("payload", [[], None, "bad"])
def test_non_object_json_is_a_client_error(service, payload):
    client, _, submitted, _ = service
    response = client.post("/api/runs", data=json.dumps(payload), content_type="application/json")
    assert response.status_code == 400
    assert not submitted


@pytest.mark.parametrize('enabled', [False, True])
def test_anchor_requires_worker_opt_in_and_is_cleared_by_ordinary_truncate(service, monkeypatch, enabled):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1' if enabled else '0')
    client, api, submitted, _ = service
    response = client.post('/api/runs', json=run_payload())
    run_id = response.get_json()['run_id']
    client.post(f'/api/runs/{run_id}/audio', data=b'\x01\x00' * 24000)
    response = client.post(f'/api/runs/{run_id}/audio/truncate',
                           json={'keep_seconds': 1, 'kv_anchor_frame': 10})
    assert response.status_code == 200
    assert response.get_json()['kv_anchor_accepted'] is enabled
    assert api._stream_kv_anchor.get(run_id) == (12 if enabled else None)
    response = client.post(f'/api/runs/{run_id}/audio/truncate', json={'keep_seconds': 0})
    assert response.status_code == 200
    assert run_id not in api._stream_kv_anchor


def test_invalid_anchor_does_not_truncate_audio(service, monkeypatch):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1')
    client, api, submitted, _ = service
    run_id = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    client.post(f'/api/runs/{run_id}/audio', data=b'\x01\x00' * 24000)
    path = api.runs.require(run_id).directory / 'stream_audio.pcm'
    before = path.read_bytes()
    response = client.post(f'/api/runs/{run_id}/audio/truncate',
                           json={'keep_seconds': 0, 'kv_anchor_frame': 'invalid'})
    assert response.status_code == 409
    assert path.read_bytes() == before


def test_worker_without_rebase_capability_rejects_anchor(service, monkeypatch):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1')
    client, api, _, _ = service
    api.kv_anchor_rebase_supported = False
    run_id = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    response = client.post(f'/api/runs/{run_id}/audio/truncate',
                           json={'keep_seconds': 0, 'kv_anchor_frame': 10})
    assert response.status_code == 200
    assert response.get_json()['kv_anchor_accepted'] is False
    assert run_id not in api._stream_kv_anchor


@pytest.mark.parametrize('consumed,expected', [(6.25, 124), (6.65, 132), (None, 136)])
def test_proposal_confirms_the_same_retained_latent_for_player_and_worker(service, monkeypatch, consumed, expected):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1')
    client, api, _, _ = service
    run_id = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    client.post(f'/api/runs/{run_id}/audio', data=b'\x01\x00' * 24000 * 8)
    if consumed is not None:
        api._stream_consumed_until[run_id] = consumed
    response = client.post(f'/api/runs/{run_id}/audio/truncate', json={
        'keep_seconds': 6.05, 'use_consumed_boundary': True, 'fallback_keep_seconds': 6.85,
        'kv_anchor_proposal': {'frame': 136, 'min_frame': 120, 'preferred_frame': 120}})
    assert response.status_code == 200
    result = response.get_json()
    assert result['kv_anchor_accepted'] is True
    assert result['kv_anchor_frame'] == expected == api._stream_kv_anchor[run_id]
    assert expected % 4 == 0
    # The exact cut precedes the first new PCM sample; neither side waits for
    # a guessed, still-future latent after speech has begun.
    assert expected / 20 < result['total_audio_seconds']


@pytest.mark.parametrize('proposal', [{}, {'frame': 4}, 'bad',
                                      {'frame': 100, 'min_frame': 120, 'preferred_frame': 120}])
def test_invalid_proposal_is_rejected_before_pcm_is_changed(service, monkeypatch, proposal):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1')
    client, api, _, _ = service
    run_id = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    client.post(f'/api/runs/{run_id}/audio', data=b'\x01\x00' * 24000)
    path = api.runs.require(run_id).directory / 'stream_audio.pcm'
    before = path.read_bytes()
    response = client.post(f'/api/runs/{run_id}/audio/truncate',
                           json={'keep_seconds': 0, 'kv_anchor_proposal': proposal})
    assert response.status_code == 409
    assert path.read_bytes() == before


def test_anchor_cannot_rewind_consumed_pcm_when_exact_boundary_flag_is_false(service, monkeypatch):
    monkeypatch.setenv('LIVEACT_KV_ANCHOR_REBASE', '1')
    client, api, _, _ = service
    run_id = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    client.post(f'/api/runs/{run_id}/audio', data=b'\x01\x00' * 24000 * 8)
    api._stream_consumed_until[run_id] = 7.05
    response = client.post(f'/api/runs/{run_id}/audio/truncate', json={
        'keep_seconds': 6.25, 'use_consumed_boundary': False,
        'kv_anchor_proposal': {'frame': 144, 'min_frame': 120, 'preferred_frame': 120}})
    assert response.status_code == 200
    result = response.get_json()
    assert result['total_audio_seconds'] == pytest.approx(7.05)
    assert result['kv_anchor_frame'] == 140


def test_playback_rewind_requires_resident_state_before_mutating_pcm(service):
    client,api,_,_=service
    accepted=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()
    run=accepted['run_id']
    path=api.runs.require(run).directory/'stream_audio.pcm'
    before=path.read_bytes()
    result=client.post(f'/api/runs/{run}/audio/rewind/prepare',json={'minimum_frame':1,'preferred_frame':20})
    assert result.status_code==409 and result.get_json()['accepted'] is False
    result=client.post(f'/api/runs/{run}/audio/rewind/commit',json={'token':'stale','played_frame':0,'prompt':'listen'})
    assert result.status_code==409
    assert path.read_bytes()==before


def test_stale_playback_rewind_token_cannot_append_silence(service):
    import threading
    client,api,_,_=service
    accepted=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()
    run=accepted['run_id'];path=api.runs.require(run).directory/'stream_audio.pcm'
    before=path.read_bytes()
    class Controller:
        lock=threading.RLock()
        def validate(self,*args):raise ValueError('stale reservation')
    api._playback_rewinds[run]=Controller()
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json={'token':'stale','played_frame':0,'prompt':'listen'})
    assert response.status_code==409 and not response.get_json()['fatal']
    assert path.read_bytes()==before


def _rewind_controller():
    import threading
    from collections import OrderedDict
    from liveact_experiments.playback_rewind import Controller
    class Bank:
        lock=threading.RLock()
        entries=OrderedDict((i,SimpleNamespace(stage=i,first_frame=f,metadata={'eligible':True}))
                            for i,f in [(10,20),(11,36),(12,52)])
        def boundaries(self):return tuple((i,e.first_frame) for i,e in self.entries.items())
    return Controller(Bank())


def test_rewind_capabilities_report_actual_run_owner_not_just_environment(service):
    client, api, _, _ = service
    run = client.post('/api/runs', json=run_payload(chunk_schedule=[1,2,4])).get_json()['run_id']
    path = f'/api/runs/{run}/audio/rewind/capabilities'
    response = client.get(path)
    assert response.status_code == 200 and response.get_json()['supported'] is False
    controller = _rewind_controller()
    controller.audio_wait_poll = True
    api._playback_rewinds[run] = controller
    assert client.get(path).get_json() == dict(supported=True, audio_wait_poll=True)


def test_head_offer_requires_enabled_fresh_exact_phase(service, monkeypatch):
    import time
    client,api,_,_=service
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()['run_id']
    c=_rewind_controller();api._playback_rewinds[run]=c
    c.head_wait=dict(index=11,first_frame=36,end_frame=44,prompt='full condition beyond sixty characters '*4,
        producer_ready=True,decoder_idle=True,generation=0,observed=time.monotonic())
    uri=f'/api/runs/{run}/audio/rewind/prepare'
    body=dict(minimum_frame=21,preferred_frame=22,mode='opening',head_only=True)
    monkeypatch.setenv('LIVEACT_HEAD_AUDIO_REPLACE','0')
    assert client.post(uri,json=body).status_code==409
    monkeypatch.setenv('LIVEACT_HEAD_AUDIO_REPLACE','1')
    offer=client.post(uri,json=body)
    assert offer.status_code==200 and offer.get_json()['head_prompt']==c.head_wait['prompt']
    assert offer.get_json()['first_frame']==36 and offer.get_json()['head_frames']==8
    c.head_wait['observed']-=1
    assert client.post(uri,json=body).status_code==409


def _idle_interrupt_run(service,monkeypatch):
    import time
    client,api,_,_=service
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4],stream_audio_sample_rate=24000)).get_json()['run_id']
    path=api.runs.require(run).directory/'stream_audio.pcm'
    path.write_bytes(b'\x01\x00'*67200)
    c=_rewind_controller();c.audio_wait_poll=True
    c.head_wait=dict(index=12,first_frame=52,end_frame=68,required_audio_sec=3.8,
        producer_ready=True,decoder_idle=True,decoder_pending=False,finite=False,
        generation=0,observed=time.monotonic())
    api._playback_rewinds[run]=c
    monkeypatch.setenv('LIVEACT_IDLE_INTERRUPT_REWIND','1')
    return client,run,path,c


def test_idle_interrupt_can_reserve_latest_boundary_without_mutating_pcm(service,monkeypatch):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    before=path.read_bytes()
    body=dict(minimum_frame=37,preferred_frame=52,mode='interrupt')
    uri=f'/api/runs/{run}/audio/rewind/prepare'
    assert client.post(uri,json=body).status_code==409  # Legacy excludes latest checkpoint.
    offer=client.post(uri,json=dict(body,idle_boundary=True))
    assert offer.status_code==200
    assert offer.get_json()['idle_boundary_supported'] and offer.get_json()['first_frame']==52
    assert path.read_bytes()==before


@pytest.mark.parametrize('fault',['off','funded','busy','finite','wrong_mode'])
def test_idle_interrupt_commit_rechecks_before_legacy_prepad(service,monkeypatch,fault):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    offer=c.offer(37,52,allow_inflight=True)
    mode='interrupt'
    if fault=='off':monkeypatch.setenv('LIVEACT_IDLE_INTERRUPT_REWIND','0')
    elif fault=='funded':path.write_bytes(bytes(round(3.8*24000)*2))
    elif fault=='busy':c.head_wait['decoder_idle']=False
    elif fault=='finite':c.head_wait['finite']=True
    elif fault=='wrong_mode':mode='opening'
    before=path.read_bytes()
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
        token=offer['token'],played_frame=37,prompt='listen',mode=mode,idle_boundary=True))
    assert response.status_code==409 and not response.get_json()['fatal']
    assert path.read_bytes()==before and c.pending is None


@pytest.mark.parametrize('fault',['off','wrong_mode','head','idle','no_poll','finished','stale','crossed'])
def test_queued_interrupt_restart_rejects_before_pcm_mutation(service,monkeypatch,fault):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    offer=c.offer(37,52,allow_inflight=True)
    body=dict(token=offer['token'],played_frame=37,prompt='listen',mode='interrupt',interrupt_restart=True)
    if fault=='off':monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','0')
    elif fault=='wrong_mode':body['mode']='opening'
    elif fault=='head':body['head_only']=True
    elif fault=='idle':body['idle_boundary']=True
    elif fault=='no_poll':c.audio_wait_poll=False
    elif fault=='finished':path.with_name('stream_audio.done').touch()
    elif fault=='stale':body['token']='stale'
    elif fault=='crossed':body['played_frame']=52
    before=path.read_bytes()
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json=body)
    assert response.status_code==409 and not response.get_json()['fatal']
    assert path.read_bytes()==before and c.pending is None


def test_queued_restart_can_wait_for_busy_owner_without_funding_old_window(service,monkeypatch):
    import threading,time
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    # Unlike the idle-only protocol, an in-flight stage is allowed to finish
    # before its owning thread applies the full paired undo transaction.
    c.head_wait=None;path.write_bytes(bytes(round(4.*24000)*2));before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',interrupt_restart=True))
    assert offer.status_code==200 and offer.get_json()['interrupt_restart_frames']==8
    assert offer.get_json()['interrupt_restart_supported'] is True
    assert path.read_bytes()==before
    responses=[]
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
                token=offer.get_json()['token'],played_frame=37,prompt='listen',mode='interrupt',interrupt_restart=True)))
    thread=threading.Thread(target=send);thread.start();deadline=time.monotonic()+2
    while c.pending is None and time.monotonic()<deadline:time.sleep(.005)
    job=c.take()
    try:
        assert job is not None and job.interrupt_restart and not job.idle_boundary
        assert job.stage==12 and path.read_bytes()==before
    finally:
        if job is not None:c.complete(job,dict(accepted=True,interrupt_restart=True,keep_seconds=2.6,total_audio_seconds=2.6))
        thread.join(2)
    assert not thread.is_alive() and responses[0].status_code==200


def test_idle_interrupt_waits_for_owner_without_adding_old_pcm(service,monkeypatch):
    import threading,time
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',idle_boundary=True)).get_json()
    responses=[]
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
                token=offer['token'],played_frame=37,prompt='listen',mode='interrupt',idle_boundary=True)))
    thread=threading.Thread(target=send);thread.start()
    deadline=time.monotonic()+2
    while c.pending is None and time.monotonic()<deadline:time.sleep(.005)
    job=c.take()
    assert job is not None
    try:
        assert job.idle_boundary and job.idle_wait_index==12 and job.mode=='interrupt'
        assert path.read_bytes()==before
    finally:
        c.complete(job,dict(accepted=True,idle_boundary=True,keep_seconds=2.6,total_audio_seconds=2.6))
        thread.join(2)
    assert not thread.is_alive() and responses[0].status_code==200


@pytest.mark.parametrize('mode,enabled', [('interrupt','1'),('opening','0')])
def test_invalid_head_commit_cannot_prepad_old_pcm(service,monkeypatch,mode,enabled):
    client,api,_,_=service
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()['run_id']
    c=_rewind_controller();api._playback_rewinds[run]=c
    offer=c.offer(21,30,allow_inflight=True)
    path=api.runs.require(run).directory/'stream_audio.pcm';before=path.read_bytes()
    monkeypatch.setenv('LIVEACT_HEAD_AUDIO_REPLACE',enabled)
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
        token=offer['token'],played_frame=21,prompt='same',mode=mode,head_only=True))
    assert response.status_code==409 and path.read_bytes()==before and c.pending is None


def test_prompt_change_invalidates_reserved_rewind_before_audio_mutation(service):
    client,api,_,_=service
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()['run_id']
    api._playback_rewinds[run]=_rewind_controller()
    path=api.runs.require(run).directory/'stream_audio.pcm'
    before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json={'minimum_frame':21,'preferred_frame':30}).get_json()
    assert client.post(f'/api/runs/{run}/prompt',json={'prompt':'new listen'}).status_code==200
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json={'token':offer['token'],'played_frame':21,'prompt':'listen'})
    assert response.status_code==409 and not response.get_json()['fatal']
    assert path.read_bytes()==before


def test_committed_rewind_waits_for_owner_thread_and_protects_prompt(service):
    import threading,time
    client,api,_,_=service
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4])).get_json()['run_id']
    c=_rewind_controller();api._playback_rewinds[run]=c
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json={'minimum_frame':21,'preferred_frame':30}).get_json()
    responses=[]
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit',json={'token':offer['token'],'played_frame':21,'prompt':'listen'}))
    thread=threading.Thread(target=send);thread.start()
    deadline=time.monotonic()+2
    while c.pending is None and time.monotonic()<deadline:time.sleep(.005)
    job=c.take()
    assert job is not None and job.prompt=='listen'
    assert client.post(f'/api/runs/{run}/prompt',json={'prompt':'conflict'}).status_code==409
    c.complete(job,{'accepted':True,'first_frame':36,'generation':1})
    thread.join(2)
    assert not thread.is_alive() and responses[0].status_code==200
    assert responses[0].get_json()['first_frame']==36


@pytest.mark.parametrize('mode,polls,append_silence', [('opening',True,False),
    ('opening',False,True), ('interrupt',True,True)])
def test_polling_opening_does_not_append_old_silence_before_commit(service, mode, polls, append_silence):
    import threading, time
    client, api, _, _ = service
    run = client.post('/api/runs', json=run_payload(chunk_schedule=[1,2,4], stream_audio_sample_rate=24000)).get_json()['run_id']
    path = api.runs.require(run).directory/'stream_audio.pcm'
    before = b'\x01\x00' * 45600  # 1.9s: enough for the 1.8s reserved cut.
    path.write_bytes(before)
    api._stream_consumed_until[run] = 1.6
    controller = _rewind_controller()
    controller.audio_wait_poll = polls
    api._playback_rewinds[run] = controller
    offer = client.post(f'/api/runs/{run}/audio/rewind/prepare', json=dict(
        minimum_frame=21, preferred_frame=30, mode=mode)).get_json()
    responses = []
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit', json=dict(
                token=offer['token'], played_frame=21, prompt='speak', mode=mode)))
    thread = threading.Thread(target=send)
    thread.start()
    deadline = time.monotonic()+2
    while controller.pending is None and time.monotonic() < deadline:
        time.sleep(.005)
    job = controller.take()
    assert job is not None
    try:
        if append_silence:
            assert path.read_bytes().startswith(before) and path.stat().st_size > len(before)
        else:
            assert path.read_bytes() == before
    finally:
        controller.complete(job, dict(accepted=True, first_frame=36, generation=1))
        thread.join(2)
    assert not thread.is_alive() and responses[0].status_code == 200


def test_runtime_plan_deepcopy_keeps_independent_rollback_schedule():
    import copy
    from liveact_experiments.flex_plan import RuntimeFlexChunkPlan, FlexChunkPlan
    plan = RuntimeFlexChunkPlan(FlexChunkPlan((1, 2, 4)))
    plan.stage(10)
    plan.request_burst((2, 2))
    saved = copy.deepcopy(plan)
    assert saved._counts == plan._counts and saved._burst == plan._burst
    plan.stage(11)
    assert len(saved._counts) == 11 and len(plan._counts) == 12
    assert saved._burst == [2, 2]
    assert saved.preview_stage(11) == saved.stage(11)


def test_opening_schedule_keeps_source_prefix_and_uses_warmed_short_mouth():
    from liveact_experiments.flex_plan import RuntimeFlexChunkPlan,FlexChunkPlan
    from liveact_experiments.playback_rewind import restore_opening_plan
    plan=RuntimeFlexChunkPlan(FlexChunkPlan((1,2,4)))
    plan.stage(15)
    restored=restore_opening_plan(plan,12)
    assert restored.generated_before(12)==plan.generated_before(12)
    assert restored.stage(12).output_frames.start==plan.stage(12).output_frames.start
    assert restored.stage(12).latent_count==2
    assert len(plan._counts)==16
