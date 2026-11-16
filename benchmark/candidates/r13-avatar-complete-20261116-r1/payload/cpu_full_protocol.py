"""Actual composed HTTP/RTP/native feedback/VAD; synthetic media and model replies."""
import json,os,secrets,signal,socket,subprocess,sys,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c,runtime_base as b,process_owner as owner
assert not os.environ.get('SLURM_JOB_ID') and not (c.ROOT/'payload/job-binding.json').exists()
job='cpu-full-webrtc-r3';state=c.ROOT/'state'/job/'full';state.parent.mkdir();b.init_state(state)
lease=b.net.PortLease();ip=socket.gethostbyname(socket.gethostname());user='cpu-'+secrets.token_hex(6);secret=secrets.token_urlsafe(24)
env=b.env_for('engine',['','',''],ip,user,secret)
env.update(CUDA_VISIBLE_DEVICES='',CAL_TURN_USER=user,CAL_TURN_CREDENTIAL=secret,TEST_ENGINE_PORT=str(lease.ports['engine']),TEST_TURN_URL=f"turn:{ip}:{lease.ports['turn']}?transport=tcp",CPU_VAD_PROOF_DIR=str(state),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
conf=state/'cpu-turn.conf';conf.write_text('\n'.join([f'listening-ip={ip}',f'relay-ip={ip}',f"listening-port={lease.ports['turn']}",f'min-port={lease.relay_min}',f'max-port={lease.relay_max}','realm=full-cpu','lt-cred-mech',f'user={user}:{secret}','no-cli','no-tls','no-dtls','no-tcp-relay','relay-threads=1',f'allowed-peer-ip={ip}','denied-peer-ip=0.0.0.0-255.255.255.255','no-multicast-peers','no-stdout-log',f'log-file={state}/turn.log',f'pidfile={state}/turn.pid'])+'\n');conf.chmod(0o600)
children=[];logs=[];result=dict(passed=False,GPU_used=False,avatar_models_loaded=False,CPU_VAD_model_loaded=True)
def interrupted(*_):raise RuntimeError('CPU protocol owner interrupted')
signal.signal(signal.SIGTERM,interrupted)
def launch(name,args,host):
    out=(state/(name+'.stdout.raw')).open('xb');err=(state/(name+'.stderr.raw')).open('xb');logs.extend([out,err])
    process=subprocess.Popen(args,env=host,stdout=out,stderr=err,start_new_session=True);children.append((name,process));return process
try:
    for role,body,extra in [('turn',[str(c.OLD/'turn/root/usr/bin/turnserver'),'-c',str(conf)],{'LD_LIBRARY_PATH':str(c.OLD/'turn/root/usr/lib/x86_64-linux-gnu')}),('engine',[str(c.OLD/'conda/engine/bin/python'),'-B',str(c.ROOT/'payload/cpu_peer.py')],{})]:
        args,host=b.base_command('engine',job,dict(env,**extra),False);assert '--nv' not in args;lease.release(role);launch(role,args+body,host)
    until=time.monotonic()+150
    while time.monotonic()<until:
        assert all(p.poll() is None for n,p in children)
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(lease.ports['engine'])+'/healthz',timeout=2) as response:
                if json.load(response)['calibration']:break
        except OSError:time.sleep(.3)
    else:raise TimeoutError('CPU peer readiness')
    browser=launch('browser',['bash',str(c.ROOT/'payload/run_cpu_browser.sh'),str(state),str(lease.ports['engine'])],dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none'))
    browser.wait(timeout=720);assert browser.returncode==0,'actual browser CPU flow failed; raw logs retained'
    value=c.read(state/'browser-result.json');assert value['all_cases_passed'] and len(value['sessions'])==4
    proofs={}
    for prefix in ('vad','presented','natural','ordinary','inventory'):
        until=time.monotonic()+8
        while len(list(state.glob('cpu-'+prefix+'-*.json')))<4 and time.monotonic()<until:time.sleep(.1)
        rows=[c.read(p) for p in sorted(state.glob('cpu-'+prefix+'-*.json'))]
        assert len(rows)==4 and all(x['passed'] for x in rows),(prefix,rows)
        proofs[prefix]=rows
    assert all(x['frames']>0 and x['owner']['max_inflight']==1 and not x['owner']['thread_alive'] and x['input_admitted']==0 for x in proofs['vad'])
    for prefix,module,key in [('presented','playback_rewind.py','actual_observer_sha256'),('natural','media.py','actual_media_sha256'),('ordinary','spec_open.py','actual_spec_open_sha256'),('inventory','idle_pacing.py','actual_idle_pacing_sha256')]:
        assert all(x[key]==c.sha(c.ROOT/'app/engine'/module) for x in proofs[prefix]),prefix
    result.update(passed=True,browser=value,protocol_proofs=proofs,scope='Actual full composition HTTP/WebRTC/native feedback, CPU Silero and original PCM/owned/natural-tail guards; synthetic scene/model signals, not avatar performance or visual acceptance')
except BaseException as exc:
    result['error']=repr(exc);raise
finally:
    lease.close();result['cleanup']=owner.cleanup(children,state)
    for log in logs:log.close()
    c.save(state/'cpu-protocol-result.json',result)
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'),all_reaped=result['cleanup']['all_reaped'],state=str(state))),flush=True)
