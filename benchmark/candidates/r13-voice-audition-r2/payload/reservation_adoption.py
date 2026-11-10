"""Strict reuse of one unbound reservation after one definitive rejected sbatch."""
from decimal import Decimal
import copy
PREVIOUS_ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-audition-20261110-r1'
LABEL='r13-voice-audition-20261110-r1'
RESERVATION='r-376851b4cb3a452aa12be4151016a779'
PAYLOAD='1d4b71212ea3ac86c02995a61192699d5f5db0e0cb79ee68fe2e826b54029dcd'
QUALIFICATION='631167e31b6f4e7b7842c37ca23c197088851046c328b160885aae07b6746f5c'
READBACK_CODE=r'''
from pathlib import Path
import json,subprocess
r=Path(ROOT)
out={n:json.loads((r/n).read_text()) if (r/n).exists() else None for n in ('submission-intent.json','submission-result.json','payload/job-binding.json')}
p=subprocess.run(['squeue','-h','-u','ckwong627','-n','fyp-r13-voice-reference','-o','%i|%j|%T|%R'],capture_output=True,text=True,timeout=15)
out['line_queue']=dict(exit=p.returncode,stdout=p.stdout,stderr=p.stderr)
p=subprocess.run(['sacct','-n','-P','-X','-u','ckwong627','-S','2026-11-10T00:00:00','--name=fyp-r13-voice-reference','--format=JobIDRaw,JobName%100,State%40,Submit,ElapsedRaw'],capture_output=True,text=True,timeout=20)
out['accounting_by_exact_name']=dict(exit=p.returncode,stdout=p.stdout,stderr=p.stderr)
print(json.dumps(out))
'''
def need(value,message):
 if not value:raise ValueError(message)
def validate(proof,budget,actual):
 need(proof.get('schema')==1 and proof.get('previous_deployment')==LABEL and proof.get('reservation')==RESERVATION,'foreign reservation proof')
 need(proof.get('previous_qualification_sha256')==QUALIFICATION,'previous qualification differs')
 old=proof['rejection'];intent=old['submission-intent.json'];result=old['submission-result.json']
 need(intent['reservation']==RESERVATION and intent['payload_sha256']==PAYLOAD and intent['qualification_sha256']==QUALIFICATION,'rejection binding differs')
 need(result['exit']==1 and result['stdout']=='' and 'CPU 超限' in result['stderr'] and 'Batch job submission failed' in result['stderr'],'no definitive scheduler rejection')
 args=result['command'];need(args[0]=='sbatch' and '--hold' in args and args[-1]==PREVIOUS_ROOT+'/payload/reference.sbatch','foreign rejected command')
 need('--comment='+RESERVATION+':'+PAYLOAD in args and '--chdir='+PREVIOUS_ROOT in args,'rejected command binding differs')
 need(old['payload/job-binding.json'] is None and actual['payload/job-binding.json'] is None,'previous job exists')
 need(actual['submission-intent.json']==intent and actual['submission-result.json']==result,'remote rejection changed')
 for query in (old['line_queue'],actual['line_queue'],actual['accounting_by_exact_name']):
  need(query['exit']==0 and query['stdout']=='' and query['stderr']=='','unknown/nonempty job evidence')
 resource=proof['resource_validation']
 need(resource['test_only'] is True and resource['exit']==0 and resource['creates_job'] is False and '--test-only' in resource['command'],'resource-only validation absent')
 need('--cpus-per-task=12' in resource['command'] and '--mem=240G' in resource['command'],'wrong resource correction')
 need(Decimal(budget['compute_limit'])==450 and Decimal(budget['noncompute_buffer'])==50 and not budget['budget_exceeded'],'budget policy differs')
 need(Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])<=450,'compute budget exceeded')
 entries=[e for e in budget['entries'] if e['reservation_id']==RESERVATION]
 need(len(entries)==1,'reservation missing/duplicate');e=entries[0]
 expected=dict(label=LABEL,state='reserved',job_id=None,gpus=1,max_seconds=3600,partition='acd_u',external=False)
 need(all(e.get(k)==v for k,v in expected.items()) and Decimal(e['reserved_cost'])==Decimal('2.40') and Decimal(e['rate_per_gpu_hour'])==Decimal('2.40'),'reservation already used or scope changed')
 return RESERVATION
