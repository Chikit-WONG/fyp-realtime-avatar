"""CPU import + protocol regression through the actual frozen container/Conda routes."""
import json,sys,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import runtime_base as b
import window_protocol as protocol

def main():
    label=sys.argv[1]
    r,digest,cfg=protocol.revision(b.S/'revisions',label,qualified=False)
    protocol.features(cfg,json.loads((P/'feature-W.json').read_text()))
    b.ARM=label;job='cpu-revision-'+str(time.time_ns())
    state=b.S/'state'/job/label;state.parent.mkdir();b.init_state(state)
    raw=b.base_command
    def command(role,job,env,gpu=True):
        cmd,host=raw(role,job,env,gpu)
        for i,v in enumerate(cmd):
            if str(P)+'/' in v and ':' in v:
                src=v.split(':',1)[0];name=Path(src).name
                if name in protocol.FILES:cmd[i]=str(r/name)+v[len(src):]
        return cmd,host
    lease=b.net.PortLease();b.PORTS.update(lease.ports);b.RELAY_MIN,b.RELAY_MAX=lease.relay_min,lease.relay_max
    records=[]
    try:
        worker=b.env_for('liveact',['0','1','2'],'127.0.0.1','cpu','cpu');worker.update(cfg['worker']);worker['DH_CPU_REVISION']=label;worker.setdefault('LIVEACT_COLOUR_PHASE_TRACE','0')
        gateway=b.env_for('engine',['0','1','2'],'127.0.0.1','cpu','cpu');gateway.update(cfg['gateway'])
        gateway.update(CUDA_VISIBLE_DEVICES='',DH_CPU_WORKER_ENV_JSON=json.dumps(worker),DH_CPU_OWNED_PROMPT_STATE_CHECK='1',DH_CPU_EXPECT_PROMPT_MEMORY='1' if label in ('AY','AZ') else '0')
        code='from pathlib import Path;import engine.app;exec(compile(Path(\'/data/user/ckwong627/workdir/fyp-r13-colour-observe-20261110-r1/payload/gateway_worker_contract.py\').read_text(),"contract","exec"));print("REVISION_GATEWAY_CPU_OK");import unittest;suite=unittest.defaultTestLoader.discover(\'/data/user/ckwong627/workdir/fyp-r13-colour-observe-20261110-r1/payload\',pattern="test_*endpoint.py");suite.addTests(unittest.defaultTestLoader.discover(\'/data/user/ckwong627/workdir/fyp-r13-colour-observe-20261110-r1/payload\',pattern="test_natural_handoff.py"));suite.addTests(unittest.defaultTestLoader.discover("/data/user/ckwong627/workdir/fyp-r13-colour-observe-20261110-r1/payload",pattern="test_empty_window.py"));result=unittest.TextTestRunner(verbosity=2).run(suite);assert result.wasSuccessful()'
        for role,env,body in [
            ('engine',gateway,[str(b.OLD/'conda/engine/bin/python'),'-B','-c',code]),
            ('liveact',dict(worker,CUDA_VISIBLE_DEVICES='',PYTHONPATH='/opt/liveact'),[str(b.OLD/'conda/liveact/bin/python'),'-B','-m','pytest','-q','-p','no:cacheprovider',
              '/opt/liveact/tests/test_playback_rewind.py','/opt/liveact/tests/test_chunk_schedule_api.py','/opt/liveact/tests/test_rewind_audio_wait.py',str(P/'test_producer_profile.py'),str(P/'test_host_allocator.py'),str(P/'test_prompt_state.py'),str(P/'test_decode_diagnostics.py'),str(P/'test_boundary_probe.py'),str(P/'test_boundary_analysis.py'),str(P/'test_boundary_binding.py'),str(P/'test_post_backend_cases.py'),str(P/'test_host_step_probe.py'),str(P/'test_host_step_binding.py'),str(P/'test_colour_probe.py'),str(P/'test_colour_integrity.py'),str(P/'test_colour_wire.py'),str(P/'test_colour_binding.py')]+
              ([str(P/'test_gesture_history.py')] if cfg['worker']['LIVEACT_GESTURE_REWIND_HISTORY']=='1' else [])+
              ([str(P/'test_coalesced_undo.py')] if 'last_restore_stats' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_resident_undo.py')] if 'device_storage_allowed' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_restart_latency.py')] if 'restore_owned_pair' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_owned_action.py')] if 'owned_action_descriptor' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_cadence.py')] if 'replenish_supported_cadence' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_frame_budget.py')] if 'preview_frame_budget' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_history_span.py')] if 'history_frames=None' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_host_pool.py')] if 'host_pool_bytes=0' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_segmented_host.py')] if 'host_segment_latents=0' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_pageable_history.py')] if 'host_pin_memory=True' in (r/'worker-rewind-V.py').read_text() else [])+
              ([str(P/'test_restart_prime.py')] if 'interrupt_prime_preview' in (r/'worker-rewind-V.py').read_text() else []))]:
            cmd,host=command(role,job,env,False)
            proc=subprocess.run(cmd+body,env=host,capture_output=True,text=True,timeout=360)
            (state/(role+'-cpu.log')).write_text(proc.stdout+'\n'+proc.stderr)
            records.append(dict(role=role,exit=proc.returncode,tail=proc.stdout[-2000:],error=proc.stderr[-1000:]))
            assert proc.returncode==0,records[-1]
        result=dict(label=label,digest=digest,passed=True,gpu_used=False,records=records,epoch=time.time())
        protocol.write(r/'qualified.json',result)
        print(json.dumps(result))
    finally:lease.close()
if __name__=='__main__':main()
