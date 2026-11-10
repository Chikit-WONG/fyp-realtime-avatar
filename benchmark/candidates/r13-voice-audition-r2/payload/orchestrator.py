"""Own both phases and their headless recording until the single Slurm job exits."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

P=Path(__file__).resolve().parent
def write(path,data):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)

def main():
    job=os.environ["SLURM_JOB_ID"]
    binding=json.loads((P/"job-binding.json").read_text())
    assert job.isdecimal() and binding==dict(job=job,reservation=os.environ["DH_RESERVATION"],payload_sha256=os.environ["DH_PAYLOAD_SHA256"])
    root=P.parent/"state"/job
    root.mkdir(exist_ok=False)
    children=[]
    rows=[]
    deadline=time.monotonic()+6495
    def interrupted(*args):raise TimeoutError("Slurm requested shutdown")
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    def until(predicate,seconds,controller):
        end=min(deadline,time.monotonic()+seconds)
        while time.monotonic()<end:
            if predicate():return
            if controller.poll() is not None:raise RuntimeError(f"controller exited {controller.returncode}")
            time.sleep(1)
        raise TimeoutError("stage deadline")
    try:
        first_ids=None
        for arm in ('W', 'A', 'V'):
            phase=root/arm
            with (root/("controller-"+arm+".log")).open("xb") as log:
                control=subprocess.Popen([sys.executable,"-I","-B",str(P/f"arm_{arm}.py")],stdout=log,stderr=subprocess.STDOUT)
                children.append(control)
                write(root/"active-arm.json",dict(arm=arm,job=job,pid=control.pid))
                until(lambda:(phase/"service-ready.json").is_file(),1620,control)
                ready=json.loads((phase/"service-ready.json").read_text())
                identity=json.loads((phase/"gpu-identity.json").read_text())
                assert ready["job"]==job and ready["arm"]==arm and ready["output_resolution"]==[352,608] and identity["passed"]
                ids=[d["uuid"] for d in identity["devices"]]
                if first_ids is None:first_ids=ids
                assert first_ids==ids
                with (phase/"browser.log").open("xb") as browser_log:
                    recording=subprocess.Popen(["bash",str(P/"run_browser.sh"),arm,str(phase),str(ready["ports"]["engine"])],
                        stdout=browser_log,stderr=subprocess.STDOUT,start_new_session=True)
                    children.append(recording)
                    until(lambda:recording.poll() is not None,1100,control)
                proof=phase/"browser-result.json"
                assert recording.returncode==0 and json.loads(proof.read_text())["usable"],"Browser failed; preserve all attempted sessions"
                write(phase/"finish.json",dict(arm=arm,job=job,acceptance_evidence_sha256=hashlib.sha256(proof.read_bytes()).hexdigest()))
                control.wait(timeout=75)
                reason=json.loads((phase/"controller-end-reason.json").read_text())
                reaped=json.loads((phase/"processes-reaped.json").read_text())
                rows.append(dict(arm=arm,exit_code=control.returncode,end=reason["type"],all_reaped=reaped["all_reaped"]))
                write(root/"phases.json",rows)
                assert control.returncode==0 and reason["type"]=="StageFinished" and reaped["all_reaped"]
            if arm!="V":time.sleep(8)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for p in reversed(children):
            if p.poll() is None:p.terminate()
        for p in reversed(children):
            try:p.wait(timeout=40)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
        write(root/"orchestrator-end.json",dict(job=job,finished_arms=rows,all_exited=all(p.poll() is not None for p in children)))

if __name__=="__main__":main()
