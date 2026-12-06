"""A new once-only 3-H100/120-minute reference job, using the unchanged ledger."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from decimal import Decimal
from types import SimpleNamespace
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'payload'))
import reference_contract as c

def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
stage=load('voice_stage',H/'stage.py')
guard=load('authorized_600_budget',H/'mixed_budget_guard.py')
publication=load('full_publication_gate',H/'publication_gate.py')
LEDGER=H.parent/'senior-study-20261015/budget.json'

def budget(action='report',**kwargs):
    with guard.locked(LEDGER):
        data=json.loads(LEDGER.read_text(encoding='utf-8-sig'));guard.validate(data)
        report=guard.report(data)
        extra=Decimal('14.40') if action=='reserve' else Decimal(0)
        c.need(Decimal(report['settled_compute_cost'])+Decimal(report['pending_reserved_cost'])+extra+Decimal(report['noncompute_buffer'])<=Decimal('600'),'hard cap exceeded')
        if action=='reserve':
            c.need(kwargs==dict(label=c.LABEL,gpus='3',minutes='120',partition='acd_u'),'unapproved reservation scope')
            c.need(not any(e['label']==c.LABEL for e in data['entries']),'this label was already reserved')
        result,changed=guard.apply(data,SimpleNamespace(command=action,**kwargs))
        if changed:guard.save_atomic(LEDGER,data)
        return result

def remote(action,*args,timeout=100):
    c.need(action in ('preflight','idle','status','submit','release','stop','terminal','export'),'unsupported remote action')
    code='''import sys,json\nfrom pathlib import Path\nsys.path.insert(0,ROOT+'/payload')\nimport reference_ops as ops\nprint(json.dumps(getattr(ops,ACTION)(*ARGS)))\n'''
    return json.loads(stage.transport().run('ROOT='+repr(c.ROOT.as_posix())+'\nACTION='+repr(action)+'\nARGS='+repr(args)+'\n'+code,timeout))

def binding():
    b=c.read(H/'job.json');c.validate_binding(b)
    entries=[e for e in budget()['entries'] if e.get('reservation_id')==b['reservation']]
    c.need(len(entries)==1,'reservation missing/duplicate');e=entries[0]
    c.need(e['job_id']==b['job'] and e['label']==c.LABEL and e['gpus']==3 and e['max_seconds']==7200 and e['partition']=='acd_u','ledger binding mismatch')
    return b

def preflight():
    frozen=c.sources(H);c.qualification(H,frozen);c.execution_freeze(H,frozen)
    publication.verify_publication(H)
    proof=remote('preflight');c.need(proof['payload_sha256']==frozen['payload_sha256'] and proof['qualification_sha256']==c.sha(H/'cpu-validation-complete.json'),'remote/local qualification differs')
    return proof

def submit():
    c.need(not (H/'job.json').exists() and not (H/'reservation.json').exists() and not (H/'submission-intent.json').exists(),'existing submission must be reconciled, never repeated')
    pre=preflight();remote('idle');c.save(H/'submission-intent.json',dict(preflight=pre,epoch=time.time()))
    reservation=budget('reserve',label=c.LABEL,gpus='3',minutes='120',partition='acd_u')['entry']['reservation_id']
    c.save(H/'reservation.json',dict(reservation=reservation,preflight=pre,epoch=time.time()))
    b=remote('submit',reservation,pre['payload_sha256'],pre['qualification_sha256'])
    c.save(H/'job.json',b);budget('bind',reservation=reservation,job=b['job']);return remote('status',b)

def release():
    b=binding();preflight();report=budget()
    c.need(not report['budget_exceeded'],'budget guard failed')
    c.need(not (H/'release.json').exists(),'release already recorded')
    result=remote('release',b);c.save(H/'release.json',result);return result

def settle():
    b=binding();path=H/'settlement.json'
    if path.exists():
        result=c.read(path);c.need(result['binding']==b,'settlement conflict');return result
    status=remote('terminal',b);a=status['accounting']
    e=next(e for e in budget()['entries'] if e.get('job_id')==b['job'])
    if e['state']!='settled':e=budget('settle',job=b['job'],elapsed_seconds=a[2],status=a[1].split()[0].rstrip('+'),source='sacct')['entry']
    c.need(e['elapsed_seconds']==int(a[2]) and e['state']=='settled','settlement accounting mismatch')
    result=dict(binding=b,job=b['job'],gpu_released=True,status=status,settlement=e,epoch=time.time())
    c.save(path,result);return result

def main():
    action=sys.argv[1]
    if action=='budget':r=budget();out={k:r[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit')}
    elif action=='preflight':out=preflight()
    elif action=='submit-held':out=submit()
    elif action=='release':out=release()
    elif action=='settle':out=settle()
    elif action in ('status','stop','terminal'):out=remote(action,binding())
    else:raise ValueError(action)
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
