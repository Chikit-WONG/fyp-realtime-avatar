"""Validate both r13 environments and qualify the exact browser with a CPU-only RTP peer."""
import importlib.util
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

P=Path(__file__).resolve().parent
def load(arm):
    spec=importlib.util.spec_from_file_location("arm_"+arm,P/f"arm_{arm}.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def qualify():
    a=load("A")
    name="qualification-"+str(time.time_ns())
    folder=a.S/"state"/name/"A"
    folder.parent.mkdir()
    a.init_state(folder)
    lease=a.net.PortLease()
    ip=socket.gethostbyname(socket.gethostname())
    user="cpu-"+secrets.token_hex(6);secret=secrets.token_urlsafe(24)
    env={"CUDA_VISIBLE_DEVICES":"","CAL_TURN_USER":user,"CAL_TURN_CREDENTIAL":secret,
         "TEST_ENGINE_PORT":lease.ports["engine"],"TEST_TURN_URL":f"turn:{ip}:{lease.ports['turn']}?transport=tcp","PYTHONPATH":"/app",
         "PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1","DH_VAD_OWNER_THREAD":"1","DH_OWNED_RELEASE_PRESENTED":"1","DH_NATURAL_TAIL_DRAIN":"1","DH_ORDINARY_PCM_DEFER":"1","DH_IDLE_READY_INVENTORY":"1","DH_RESERVE_PHASE_TRACE":"1","DH_ADAPTIVE_LISTEN":"1","DH_LISTEN_MIN_RESERVE_SEC":"1.2","DH_OPENING_DECODER_DEADLINE":"0","DH_LIVEACT_PLAYBACK_PACING":"1","CPU_VAD_PROOF_DIR":str(folder),
         "LD_LIBRARY_PATH":str(a.OLD/"multimedia/root/usr/lib/x86_64-linux-gnu")}
    conf=folder/"qualification-turn.conf"
    conf.write_text("\n".join([f"listening-ip={ip}",f"relay-ip={ip}",f"listening-port={lease.ports['turn']}",f"min-port={lease.relay_min}",f"max-port={lease.relay_max}",
         "realm=handoff-cpu","lt-cred-mech",f"user={user}:{secret}","no-cli","no-tls","no-dtls","no-tcp-relay","relay-threads=1",
         f"allowed-peer-ip={ip}","denied-peer-ip=0.0.0.0-255.255.255.255","no-multicast-peers","no-stdout-log",f"log-file={folder}/turn.log",f"pidfile={folder}/turn.pid"])+"\n")
    conf.chmod(0o600)
    children=[]
    logs=[]
    try:
        for role,body,extra in [
            ("turn",[str(a.OLD/"turn/root/usr/bin/turnserver"),"-c",str(conf)],{"LD_LIBRARY_PATH":str(a.OLD/"turn/root/usr/lib/x86_64-linux-gnu")}),
            ("engine",[str(a.OLD/"conda/engine/bin/python"),"-B",str(P/"cpu_peer.py")],{})]:
            cmd,host=a.base_command("engine",name,dict(env,**extra),gpu=False)
            if role=='engine':
                cmd=cmd[:-1]+[part for filename in ('speaker_filter.py','vad_owner.py','gateway-rewind-V.py','media-T.py','spec_open.py','idle_pacing.py') for part in ('--bind',str(a.S/'revisions/AX'/filename)+':/app/engine/'+('playback_rewind.py' if filename=='gateway-rewind-V.py' else 'media.py' if filename=='media-T.py' else filename)+':ro')]+cmd[-1:]
            lease.release(role)
            log=(folder/(role+".log")).open("xb");logs.append(log)
            children.append(subprocess.Popen(cmd+body,env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        end=time.monotonic()+150
        while time.monotonic()<end:
            assert all(p.poll() is None for p in children),f"CPU process exited; see {folder.name} logs"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{lease.ports['engine']}/healthz",timeout=2) as f:
                    if json.load(f)["calibration"]:break
            except OSError:time.sleep(.5)
        else:raise TimeoutError("CPU peer unavailable")
        with (folder/"browser.log").open("xb") as log:
            proc=subprocess.run(["bash",str(P/"run_browser.sh"),"cpu",str(folder),str(lease.ports["engine"])],timeout=630,stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,f"CPU recording failed; see {folder}/browser.log"
        result=json.loads((folder/"browser-result.json").read_text())
        assert result["all_cases_passed"] and all(s["maps"]>0 and s["stamped"]>0 for s in result["sessions"])
        deadline=time.monotonic()+8
        while len(list(folder.glob('cpu-vad-*.json')))<4 and time.monotonic()<deadline:time.sleep(.1)
        vad=[json.loads(path.read_text()) for path in sorted(folder.glob('cpu-vad-*.json'))]
        assert len(vad)==4 and all(x['passed'] and x['frames']>0 and x['owner']['max_inflight']==1 and not x['owner']['thread_alive'] and x['input_admitted']==0 for x in vad),vad
        deadline=time.monotonic()+8
        while len(list(folder.glob('cpu-presented-*.json')))<4 and time.monotonic()<deadline:time.sleep(.1)
        presented=[json.loads(path.read_text()) for path in sorted(folder.glob('cpu-presented-*.json'))]
        assert len(presented)==4 and all(x['passed'] and x['real_browser_presentation_feedback'] for x in presented),presented
        assert all(x['actual_observer_sha256']==__import__('hashlib').sha256((a.S/'revisions/AX/gateway-rewind-V.py').read_bytes()).hexdigest() for x in presented)
        natural=[json.loads(path.read_text()) for path in sorted(folder.glob('cpu-natural-*.json'))]
        assert len(natural)==4 and all(x['passed'] and x['actual_media_sha256']==__import__('hashlib').sha256((a.S/'revisions/AX/media-T.py').read_bytes()).hexdigest() for x in natural),natural
        ordinary=[json.loads(path.read_text()) for path in sorted(folder.glob('cpu-ordinary-*.json'))]
        assert len(ordinary)==4 and all(x['passed'] and x['PCM_exact'] and x['continued_media_frames']>=2 and x['actual_spec_open_sha256']==__import__('hashlib').sha256((a.S/'revisions/AX/spec_open.py').read_bytes()).hexdigest() for x in ordinary),ordinary
        inventory=[json.loads(path.read_text()) for path in sorted(folder.glob('cpu-inventory-*.json'))]
        assert len(inventory)==4 and all(x['passed'] and x['exact_samples']==9600 and x['continued_media_frames']>=2 and x['gate_waited_for_actual_inventory'] and x['actual_idle_pacing_sha256']==__import__('hashlib').sha256((a.S/'revisions/AX/idle_pacing.py').read_bytes()).hexdigest() for x in inventory),inventory
        return dict(result,real_CPU_inventory_sessions=inventory,real_CPU_ordinary_sessions=ordinary,real_CPU_natural_sessions=natural,real_CPU_presented_sessions=presented,passed=True,gpu_used=False,real_CPU_VAD_sessions=vad,root=str(folder),payload_sha256=a.source_check())
    finally:
        lease.close()
        for p in children:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p in children:
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
        for f in logs:f.close()
        conf.unlink(missing_ok=True)
        (folder/"cpu-end.json").write_text(json.dumps(dict(gpu_used=False,all_reaped=all(p.poll() is not None for p in children))))

def main():
    assert not (P/"job-binding.json").exists()
    if sys.argv[-1]=="browser":
        proof=qualify()
        (P/"browser-qualification.json").write_text(json.dumps(proof,indent=2))
        print(json.dumps(proof))
        return
    checks=[]
    for arm in ("A","V","W"):
        check=subprocess.run([sys.executable,"-I","-B",str(P/f"arm_{arm}.py"),"--check-only"],capture_output=True,text=True,timeout=900)
        checks.append(dict(arm=arm,exit=check.returncode,stdout_tail=check.stdout[-4000:],error=check.stderr[-2200:]))
        (P/"cpu-preflight.json").write_text(json.dumps(dict(checks=checks),indent=2))
        print(json.dumps(checks[-1]),flush=True)
        if check.returncode:raise SystemExit(check.returncode)

if __name__=="__main__":main()
