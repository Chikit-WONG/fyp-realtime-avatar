"""Actual FullRun task timeout and Linux cleanup with four inert service groups."""
import json,os,signal,subprocess,sys,time,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c,process_owner,full_controller
assert os.name=='posix' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not os.environ.get('SLURM_JOB_ID')
base=c.ROOT/'state/cpu-full-ownership-r1';base.mkdir(exist_ok=False)
HELPER=r'''
import json,os,signal,subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(600)']) if sys.argv[2]=='parent' else None
def stop(*a):
    if child is not None:child.terminate();child.wait(timeout=5)
    raise SystemExit(0)
signal.signal(signal.SIGTERM,signal.SIG_IGN if sys.argv[2]=='ignore' else stop)
Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),child=None if child is None else child.pid)))
time.sleep(600)
'''
rows=[]
for name,count,kill in [('partial1',1,False),('partial2',2,False),('partial3',3,False),('four_normal',4,False),('four_escalation',4,True),('actual_task_timeout',4,False)]:
    state=base/name;state.mkdir();children=[];logs=[];sentinel=None
    def launch(role,mode):
        f=(state/(role+'.log')).open('xb');logs.append(f)
        return subprocess.Popen([sys.executable,'-I','-B','-c',HELPER,str(state/(role+'.json')),mode],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        sentinel=launch('sentinel','normal')
        for i in range(count):children.append(('role'+str(i),launch('role'+str(i),'parent' if i==0 else 'ignore' if kill and i==3 else 'normal')))
        until=time.monotonic()+10
        while not all((state/(role+'.json')).exists() for role in ['sentinel',*[n for n,p in children]]):
            assert time.monotonic()<until and all(p.poll() is None for n,p in children);time.sleep(.05)
        ready={role:c.read(state/(role+'.json')) for role in ['sentinel',*[n for n,p in children]]}
        assert all(p.pid==ready[n]['pid']==ready[n]['pgid'] for n,p in children)
        members=process_owner.group_members({p.pid for n,p in children})
        assert ready['role0']['child'] in {x['pid'] for x in members}
        if name=='actual_task_timeout':
            run=full_controller.FullRun.__new__(full_controller.FullRun)
            run.root=state;run.state=state/'unused';run.base=types.SimpleNamespace(record_memory=lambda p:None)
            run.children=children;run.logs=logs;run.services={n:p for n,p in children};run.network=None
            run.stopping=False;run.deadline=time.time()+30;run.binding=dict(explicit_CPU_fixture=True)
            try:run.task('owned-timeout',[sys.executable,'-I','-B','-c','import time;time.sleep(600)'],dict(os.environ),.2,separate_stderr=True)
            except ValueError as exc:assert 'timed out' in str(exc)
            else:raise AssertionError('actual timeout did not fail')
        started=time.monotonic();proof=process_owner.cleanup(children,state)
        assert proof['all_reaped'] and not process_owner.group_members({p.pid for n,p in children})
        assert sentinel.poll() is None
        if kill:assert proof['children'][3]['exit']==-signal.SIGKILL
        rows.append(dict(case=name,direct_processes=len(children),real_descendant=True,seconds=time.monotonic()-started,unrelated_sentinel_survived=True,proof=proof,actual_FullRun_task_timeout=name=='actual_task_timeout'))
    finally:
        for role,p in [*children,*([] if sentinel is None else [('sentinel',sentinel)])]:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=6)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=6)
                except ProcessLookupError:pass
        for h in logs:h.close()
        c.save(state/'probe-final-cleanup.json',dict(all_direct_reaped=all(p.poll() is not None for n,p in children),sentinel_reaped=sentinel is None or sentinel.poll() is not None))
c.save(base/'receipt.json',dict(passed=True,cases=rows,actual_linux_processes=True,inert_service_roles=True,actual_model_service_main_flow=False,GPU_used=False,scheduler_calls=0,HTTP_calls=0))
print(json.dumps(dict(passed=True,cases=len(rows),actual_linux_processes=True,GPU_used=False)))
