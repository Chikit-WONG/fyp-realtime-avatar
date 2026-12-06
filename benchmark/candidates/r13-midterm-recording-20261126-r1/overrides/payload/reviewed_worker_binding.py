BINDINGS={'sources': {'demo.py': '50a625e8a5ede8dd6de12eb158b8224fe46c9a31ee8b4c53a0f82d6c5a3676f3', 'host_step_trace.py': '0ea56e924f1ad3292fe53355f67383f55e348e200fb9d4c0ec5f8d1ca91dec68', 'pipeline_vae_worker.py': '08df5ffe57daa2234138be64dedeb28f3df2769a1af896a05f07df43249cb59b', 'boundary_trace.py': 'c96e35b916a1af579034465b68eb69ff4b72dc6de1bb167d882df5411dc2080f'}, 'marker': "                        if stream_prompt_path and release_spec is None:\n                            result['plain_rest_sha256'] = hashlib.sha256(job.prompt.encode()).hexdigest()\n", 'ay_sha': 'b66ca6e143ad91329bb151556c22c52477d29563ac2522acefa55059a956ebb5', 'ax_sha': '596c66c4485c4962f611ec7d70346a85dcf00882dd8c85e8afbbea192d68345f'}
OLD='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261116-r3'

import ast,hashlib,json,sys
from pathlib import Path
P=Path('/opt/liveact')
def digest(raw):return hashlib.sha256(raw).hexdigest()
def previous_demo(raw):
    assert digest(raw)=='6d6791e411eb8d7c28ae268f20aa3eec22b623e95d024c638f241c8f5745729a'
    ast.parse(raw)
    for current,previous in [(b'                rewind_main.prepare_host_buffers(rewind_impl.cache_view(self.kv_cache, (0,)), tokens_per_latent)\n', b''), (b"                        result['owned_action'] = dict(owned_action, release_stages=release_spec['phases'][-1]['stages'],\n                                                      historical_command=state['prompt_hold'].command_id)\n                        if owned_action['version'] == 2:\n                            result['owned_action']['hold_stages'] = (\n                                release_spec['stages'] if release_spec.get('hold_for_instruction') else 0)\n", b"                        result['owned_action'] = dict(owned_action, release_stages=release_spec['stages'],historical_command=state['prompt_hold'].command_id)\n")]:
        assert raw.count(current)==1
        raw=raw.replace(current,previous,1)
    assert digest(raw)==BINDINGS['sources']['demo.py']
    return raw
def test_actual_readonly_container_source_bindings():
    old=Path(OLD)/'revisions/AY'
    manifest=json.loads((old/'manifest.json').read_bytes())['files']
    for name in ['demo.py','pipeline_vae_worker.py','boundary_trace.py']:
        raw=(P/name).read_bytes()
        if name=='demo.py':raw=previous_demo(raw)
        assert digest(raw)==BINDINGS['sources'][name];ast.parse(raw)
        if name=='demo.py':
            assert raw.count(BINDINGS['marker'].encode())==1
            raw=raw.replace(BINDINGS['marker'].encode(),b'')
        origin='worker-demo-V.py' if name=='demo.py' else name
        assert digest(raw)==manifest[origin] and raw==(old/origin).read_bytes()
    assert 'pipeline_vae_worker.py' in (P/'demo.py').read_text()
def test_actual_container_worker_helper_source_and_reverse():
    sys.path.insert(0,OLD+'/payload')
    from host_step_reversal import RemoveObserver
    raw=previous_demo((P/'demo.py').read_bytes());assert digest(raw)==BINDINGS['sources']['demo.py']
    assert raw.count(BINDINGS['marker'].encode())==1
    ay=raw.replace(BINDINGS['marker'].encode(),b'');assert digest(ay)==BINDINGS['ay_sha']
    helper=(P/'host_step_trace.py').read_bytes();assert digest(helper)==BINDINGS['sources']['host_step_trace.py'];ast.parse(helper)
    ax=(Path(OLD)/'revisions/AX/worker-demo-V.py').read_bytes();assert digest(ax)==BINDINGS['ax_sha']
    assert ast.dump(RemoveObserver().visit(ast.parse(ay)))==ast.dump(ast.parse(ax))
