"""Single-job, explicitly approved 0.892675 CNY buffer transfer.

The historical ledger policy and shared guard files are unchanged. Only this
deployment can reserve through this adapter. The transfer expires when its one
reservation is settled; it never grants another job additional budget.
"""
import hashlib
import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
LABEL='r13-colour-observe-20261110-r1'
PAYLOAD='4e0a1a192e14f79b422ea6bafec55069c8f52462f629fa4957136cd302e7deca'
TRANSFER=Decimal('0.892675')
MAXIMUM=Decimal('14.400000')
AUTH=HERE/'single-job-buffer-authorization.json'
source=HERE.parent/'dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py'
spec=importlib.util.spec_from_file_location('unchanged_historical_budget_guard',source)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
BudgetError=base.BudgetError
TERMINAL_STATES=base.TERMINAL_STATES
locked=base.locked

def authorization():
    raw=AUTH.read_bytes();a=json.loads(raw)
    required={'user_approved':True,'label':LABEL,'payload_sha256':PAYLOAD,
              'buffer_transfer_cny':'0.892675','new_job_max_cny':'14.400000',
              'total_cap_cny':'500.000000','max_gpus':3,'max_seconds':7200,
              'partition':'acd_u','applies_to_one_reservation_only':True}
    if any(a.get(k)!=v for k,v in required.items()):
        raise BudgetError('Explicit single-job buffer authorization is missing or different')
    return a,hashlib.sha256(raw).hexdigest()

def validate(data):
    base.validate(data)
    matches=[e for e in data['entries'] if e['label']==LABEL]
    if len(matches)>1:raise BudgetError('Duplicate authorized job label')
    if matches:
        _,digest=authorization();e=matches[0]
        if (e.get('buffer_authorization_sha256')!=digest or
            e.get('authorized_buffer_transfer_cny')!='0.892675' or
            e.get('payload_sha256')!=PAYLOAD or e['gpus']!=3 or
            e['max_seconds']!=7200 or e.get('partition')!='acd_u' or
            Decimal(e['reserved_cost'])!=MAXIMUM):
            raise BudgetError('Single-job authorization binding is inconsistent')

def report(data):
    validate(data);r=base.report(data)
    pending=[e for e in data['entries'] if e['label']==LABEL and e['state']!='settled']
    transfer=TRANSFER if pending else Decimal(0)
    cap=Decimal(r['compute_limit'])+transfer
    buffer=Decimal(r['noncompute_buffer'])-transfer
    committed=Decimal(r['settled_compute_cost'])+Decimal(r['pending_reserved_cost'])
    r.update(ledger_compute_limit=r['compute_limit'],ledger_noncompute_buffer=r['noncompute_buffer'],
             compute_limit=base.amount(cap),noncompute_buffer=base.amount(buffer),
             authorized_single_job_buffer_transfer=base.amount(transfer),
             available_compute_budget=base.amount(cap-committed),
             committed_total_including_buffer=base.amount(committed+buffer),
             budget_exceeded=committed>cap or committed+buffer>Decimal('500'),
             authorization_label=LABEL)
    return r

def apply(data,args):
    validate(data)
    if args.command=='report':return report(data),False
    if args.command=='reserve':
        _,digest=authorization()
        if (getattr(args,'label',None)!=LABEL or
            str(getattr(args,'gpus',None))!='3' or
            str(getattr(args,'minutes',None))!='120' or
            getattr(args,'partition',None)!='acd_u'):
            raise BudgetError('Authorization is restricted to the qualified one-job request')
        if any(e['label']==LABEL for e in data['entries']):
            raise BudgetError('Authorized reservation already exists; never reserve twice')
        r=base.report(data)
        committed=Decimal(r['settled_compute_cost'])+Decimal(r['pending_reserved_cost'])
        if committed+MAXIMUM>Decimal('450.00')+TRANSFER or committed+MAXIMUM>Decimal('500.00'):
            raise BudgetError('Exact single-job transfer and hard total cap exceeded')
        entry=dict(reservation_id='r-'+base.uuid.uuid4().hex,label=LABEL,external=False,
                   gpus=3,max_seconds=7200,reserved_cost=base.amount(MAXIMUM),
                   partition='acd_u',rate_per_gpu_hour='2.400000',state='reserved',
                   job_id=None,created_at=base.now(),payload_sha256=PAYLOAD,
                   buffer_authorization_sha256=digest,
                   authorized_buffer_transfer_cny=base.amount(TRANSFER))
        data['entries'].append(entry)
        data['audit'].append(dict(action='reserve',reservation_id=entry['reservation_id'],
                                 at=base.now(),job_id=None,
                                 buffer_authorization_sha256=digest,
                                 authorized_buffer_transfer_cny=base.amount(TRANSFER)))
        validate(data)
        return dict(entry=entry,budget=report(data)),True
    if args.command not in ('bind','settle'):raise BudgetError('Unsupported mutation')
    own=[e for e in data['entries'] if e['label']==LABEL]
    if len(own)!=1:raise BudgetError('Authorized reservation is missing')
    if args.command=='bind' and getattr(args,'reservation',None)!=own[0]['reservation_id']:
        raise BudgetError('Cannot bind another reservation')
    if args.command=='settle' and str(getattr(args,'job',None))!=own[0].get('job_id'):
        raise BudgetError('Cannot settle another job')
    out,changed=base.apply(data,args)
    validate(data)
    if 'budget' in out:out['budget']=report(data)
    return out,changed

def save_atomic(path,data):
    validate(data)
    return base.save_atomic(path,data)
