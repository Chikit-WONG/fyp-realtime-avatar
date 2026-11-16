"""Actual Linux process-group cleanup; service roles are inert CPU processes.

No scheduler, model, HTTP service or GPU is started. This exercises the actual
new controller cleanup on one to four owned groups, one real descendant and
an unrelated sentinel, including TERM escalation. Never kills by name.
"""
from pathlib import Path
import argparse, hashlib, json, os, signal, subprocess, sys, time

ROOT=Path('/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2')
EXPECTED_CONTROLLER='d1f6c3eac05bd042c347c7c84234a7b968daae1271c62fe4fa0d797f6065a3b1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2);f.write('\n')

HELPER=r'''
from pathlib import Path
import json,os,signal,subprocess,sys,time
target=Path(sys.argv[1]);mode=sys.argv[2];child=None
if mode=='parent':child=subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(600)'])
def stop(sig,frame):
    if child is not None:
        try:child.terminate()
        except ProcessLookupError:pass
        child.wait(timeout=5)
    raise SystemExit(0)
signal.signal(signal.SIGTERM,signal.SIG_IGN if mode=='ignore' else stop)
target.write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),child=None if child is None else child.pid,mode=mode)))
time.sleep(600)
'''

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    assert os.name=='posix' and sys.platform.startswith('linux')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not os.environ.get('SLURM_JOB_ID')
    target=Path(args.output)
    assert target.is_absolute() and target.resolve().is_relative_to(ROOT/'state') and target.name.startswith('cpu-linux-ownership-')
    assert not (ROOT/'payload/job-binding.json').exists()
    assert sha(ROOT/'payload/reference_controller.py')==EXPECTED_CONTROLLER
    def interrupted(sig,frame):raise RuntimeError('owned CPU probe interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    sys.path.insert(0,str(ROOT/'payload'));import reference_controller as controller
    target.mkdir(exist_ok=False);records=[]
    for case,count,escalation in [('launch_failure_after_1',1,False),('launch_failure_after_2',2,False),('launch_failure_after_3',3,False),('four_roles_TERM',4,False),('four_roles_KILL_escalation',4,True)]:
        folder=target/case;folder.mkdir();children=[];handles=[];sentinel=None;failure=None
        def launch(role,mode):
            log=(folder/(role+'.log')).open('xb');handles.append(log)
            proc=subprocess.Popen([sys.executable,'-I','-B','-c',HELPER,str(folder/(role+'-ready.json')),mode],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            return proc
        try:
            sentinel=launch('unrelated-sentinel','normal')
            for i,role in enumerate(('omni','proxy','gateway','client')[:count]):
                children.append((role,launch(role,'parent' if i==0 else 'ignore' if escalation and i==3 else 'normal')))
            deadline=time.monotonic()+10
            while not all((folder/(name+'-ready.json')).is_file() for name in ['unrelated-sentinel',*[n for n,_ in children]]):
                assert sentinel.poll() is None and all(p.poll() is None for _,p in children)
                if time.monotonic()>deadline:raise TimeoutError('helper readiness')
                time.sleep(.05)
            ready={name:json.loads((folder/(name+'-ready.json')).read_bytes()) for name in ['unrelated-sentinel',*[n for n,_ in children]]}
            groups={p.pid for _,p in children};assert sentinel.pid not in groups and os.getpgrp() not in groups
            assert all(ready[name]['pid']==p.pid==ready[name]['pgid'] for name,p in children)
            members=controller.group_members(groups)
            assert all(p.pid in {m['pid'] for m in members} for _,p in children)
            assert ready['omni']['child'] in {m['pid'] for m in members}
            save(folder/'launch-scope.json',dict(case=case,owned_groups=sorted(groups),ready=ready,members=members,
                failure_is_predeclared_launch_boundary=count<4,actual_service_launch_failure=False))
            start=time.monotonic();proof=controller.cleanup(children,folder);elapsed=time.monotonic()-start
            assert proof['all_reaped'] and not controller.group_members(groups)
            assert sentinel.poll() is None and os.getpgid(sentinel.pid)==sentinel.pid
            exits={row['role']:row['exit'] for row in proof['children']}
            if escalation:assert exits['client']==-signal.SIGKILL and elapsed>=19
            else:assert all(value==0 for value in exits.values())
            records.append(dict(case=case,owned_direct=len(children),actual_descendants=1,cleanup=proof,
                seconds=elapsed,unrelated_sentinel_survived=True,escalation=escalation,controller_cleanup_called_once=True))
        except BaseException as exc:
            failure=repr(exc);save(folder/'failure.json',dict(error=failure));raise
        finally:
            # Emergency cleanup only of processes created by this case. This is
            # separate from the controller verdict and cannot turn a failure into a pass.
            fallback=[]
            for role,proc in [*children, *([] if sentinel is None else [('unrelated-sentinel',sentinel)])]:
                if proc.poll() is None:
                    assert proc.pid!=os.getpgrp()
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=6)
                    fallback.append(role)
            for h in handles:h.close()
            save(folder/'probe-final-cleanup.json',dict(fallback_roles=fallback,source_check_failed=failure is not None,
                direct_processes_reaped=all(p.poll() is not None for _,p in children),sentinel_reaped=sentinel is None or sentinel.poll() is not None))
    save(target/'receipt.json',dict(passed=True,cases=records,actual_linux_processes=True,controller_sha256=EXPECTED_CONTROLLER,
        script_sha256=sha(Path(__file__)),service_roles_are_inert_helpers=True,actual_service_main_flow=False,
        HTTP_requests=0,scheduler_calls=0,models_loaded=0,GPU_used=False,full_qualification=False))
    print(json.dumps(dict(passed=True,cases=len(records),actual_linux_processes=True,GPU_used=False)))
if __name__=='__main__':main()
