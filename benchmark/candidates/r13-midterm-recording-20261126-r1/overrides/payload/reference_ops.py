"""Exact-scope remote lifecycle. Invoked only by the independent local operator."""
from __future__ import annotations
import base64
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time
import reference_contract as c

TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','PREEMPTED','REVOKED'}

def idle():
    query=subprocess.run(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME+',fyp-r13-posture-r1,fyp-r13-feedback-r1,fyp-r13-midterm-live','-o','%i|%T|%R'],capture_output=True,text=True,timeout=15)
    c.need(query.returncode==0 and not query.stdout.strip(),'full-demo lane is not empty')
    active=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal() or int(path.name) in (os.getpid(),os.getppid()):continue
        try:
            if path.stat().st_uid==os.getuid():
                command=(path/'cmdline').read_bytes()
                if str(c.ROOT).encode() in command:active.append(dict(pid=int(path.name),command=command.replace(b'\0',b' ').decode(errors='replace')))
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    c.need(not active,'owned CPU/controller process remains')
    return dict(passed=True,line_queue=query.stdout,active_candidate_processes=active,epoch=time.time())

def export_files(state):
    """Export recordings and logs, never credential files or model caches."""
    files={};omitted=[]
    for path in sorted(state.rglob('*')):
        rel=path.relative_to(state)
        if not path.is_file():continue
        c.need(not path.is_symlink() and path.resolve().is_relative_to(state.resolve()),'linked evidence')
        parts=rel.parts
        allowed=len(parts)==1 and path.suffix in ('.json','.jsonl','.log','.stdout','.stderr','.raw','.txt')
        if parts[0]=='full' and len(parts)>1:
            if parts[1] in ('captures','page-interaction'):
                allowed=True  # Include complete and partial failed recordings.
            elif parts[1]=='runs':
                allowed=path.suffix in ('.json','.jsonl','.log','.txt') and not any(x in ('cache','_avatars','home') for x in parts)
            elif len(parts)==2:
                allowed=path.suffix in ('.json','.jsonl','.log','.stdout','.stderr','.raw','.txt')
        if path.suffix=='.conf' or path.name in ('turn.conf','cpu-turn.conf'):allowed=False
        if allowed:files['state/'+rel.as_posix()]=path
        else:omitted.append(dict(path=rel.as_posix(),bytes=path.stat().st_size,reason='private runtime/configuration/cache; original retained on HPC3'))
    return files,omitted

def preflight():
    frozen=c.sources(c.ROOT,[__file__,c.__file__]);q=c.qualification(c.ROOT,frozen);c.execution_freeze(c.ROOT,frozen);c.external_sources(c.ROOT)
    c.launch_contract((c.ROOT/'payload/full.sbatch').read_bytes().decode('utf8'))
    sp=importlib.util.spec_from_file_location('reference_readonly_base',c.OLD/'ops-r7/runtime_controller.py')
    b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
    count=b.model_check();c.need(count==95,'model inventory mismatch')
    link=c.read(c.ROOT/'tts-link-qualified.json')
    c.need(link['passed'] and not link['cuda_initialized'] and c.sha(link['artifact'])==link['artifact_sha256'],'sampling artifact changed')
    return dict(passed=True,gpu_used=False,payload_sha256=frozen['payload_sha256'],qualification_sha256=c.sha(c.ROOT/'cpu-validation-complete.json'),model_files=count)

def bound(binding):
    c.validate_binding(binding);c.need(c.read(c.ROOT/'payload/job-binding.json')==binding,'remote binding conflict')

def status(binding):
    bound(binding)
    p=subprocess.run(['scontrol','show','job',binding['job'],'--oneliner'],capture_output=True,text=True,timeout=15)
    f=c.validate_job(p.stdout,binding) if p.returncode==0 else None
    if f:c.need(f.get('UserId')=='ckwong627(13355)' and f.get('GroupId')=='formal(10034)','scheduler owner name/UID/GID mismatch')
    q=subprocess.run(['squeue','-h','-j',binding['job'],'-o','%i|%T|%R|%b'],capture_output=True,text=True,timeout=15)
    # A purged job may return nonzero; retain the raw result and confirm account.
    a=subprocess.run(['sacct','-n','-P','-X','-j',binding['job'],'--format=JobIDRaw,State%40,ElapsedRaw,AllocTRES%200,Start,End,NodeList%100,JobName%100,Account%100'],capture_output=True,text=True,timeout=15)
    c.need(a.returncode==0,'sacct query failed')
    rows=[x.split('|') for x in a.stdout.splitlines() if x.split('|')[0]==binding['job']]
    c.need(len(rows)<=1,'duplicate accounting')
    if rows:c.need(len(rows[0])>=9 and rows[0][7]==c.JOB_NAME and rows[0][8]=='ckwong627','accounting ownership conflict')
    lane=subprocess.run(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME+',fyp-r13-posture-r1,fyp-r13-feedback-r1,fyp-r13-midterm-live','-o','%i|%T|%R'],capture_output=True,text=True,timeout=15)
    c.need(lane.returncode==0,'line queue query failed')
    state=c.ROOT/'state'/binding['job'];evidence={}
    for name in ('job-launch.json','full/gpu-identity.json','service-ready.json','restored-speakers.json','processes-reaped.json','controller-end-reason.json','full/browser-result.json'):
        path=state/name;evidence[name]=c.read(path) if path.is_file() else None
    return dict(binding=binding,job=binding['job'],scheduler=f,scontrol=dict(exit=p.returncode,stdout=p.stdout,stderr=p.stderr),
        queue=q.stdout.strip(),queue_exit=q.returncode,queue_stderr=q.stderr,line_queue=lane.stdout.strip(),accounting=rows[0] if rows else None,
        accounting_raw=a.stdout,evidence=evidence,epoch=time.time())

def submit(reservation,payload,qualification_sha):
    c.need(re.fullmatch(r'r-[0-9a-f]{32}',reservation),'invalid reservation')
    proof=preflight();c.need(proof['payload_sha256']==payload and proof['qualification_sha256']==qualification_sha,'submission qualification changed')
    c.need(not (c.ROOT/'payload/job-binding.json').exists(),'job already exists')
    idle()
    intent=c.ROOT/'submission-intent.json'
    c.save(intent,dict(reservation=reservation,payload_sha256=payload,qualification_sha256=qualification_sha,epoch=time.time()))
    args=['sbatch','--account=ckwong627','--partition=acd_ue','--parsable','--hold','--chdir='+str(c.ROOT),
        '--comment='+reservation+':'+payload,'--export=ALL,DH_RESERVATION='+reservation+',DH_PAYLOAD_SHA256='+payload+',DH_QUALIFICATION_SHA256='+qualification_sha,
        '--output='+str(c.ROOT)+'/logs/slurm-%j.out','--error='+str(c.ROOT)+'/logs/slurm-%j.err',str(c.ROOT/'payload/full.sbatch')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=25)
    c.save(c.ROOT/'submission-result.json',dict(command=args,exit=p.returncode,stdout=p.stdout,stderr=p.stderr,epoch=time.time()))
    c.need(p.returncode==0,'sbatch rejected; reconcile retained receipt before any action')
    job=p.stdout.strip().split(';')[0]
    binding=dict(job=job,reservation=reservation,payload_sha256=payload,qualification_sha256=qualification_sha);c.validate_binding(binding)
    c.save(c.ROOT/'payload/job-binding.json',binding)
    return binding

def release(binding):
    bound(binding);proof=preflight()
    c.need(proof['payload_sha256']==binding['payload_sha256'] and proof['qualification_sha256']==binding['qualification_sha256'],'release source binding changed')
    s=status(binding);f=s['scheduler'];c.need(f and f['JobState']=='PENDING' and f.get('Reason')=='JobHeldUser','not held pending')
    c.need(len(s['line_queue'].splitlines())==1 and s['line_queue'].split('|')[0]==binding['job'],'unexpected job in full-demo lane')
    c.need(not (c.ROOT/'release-intent.json').exists() and not (c.ROOT/'release-result.json').exists(),'release already attempted; reconcile retained evidence')
    script=c.ROOT/'logs'/('submitted-'+binding['job']+'.sbatch')
    p=subprocess.run(['scontrol','write','batch_script',binding['job'],str(script)],capture_output=True,text=True,timeout=15)
    c.need(p.returncode==0,'cannot retrieve actual batch script')
    c.need(script.read_bytes()==(c.ROOT/'payload/full.sbatch').read_bytes(),'submitted script differs')
    c.save(c.ROOT/'release-intent.json',dict(binding=binding,actual_submitted_script_sha256=c.sha(script),epoch=time.time()))
    p=subprocess.run(['scontrol','release',binding['job']],capture_output=True,text=True,timeout=15)
    result=dict(binding=binding,exit=p.returncode,stdout=p.stdout,stderr=p.stderr,actual_submitted_script_sha256=c.sha(script),epoch=time.time())
    c.save(c.ROOT/'release-result.json',result);c.need(p.returncode==0,'release failed; do not repeat blindly')
    return result

def terminal(binding):
    s=status(binding);a=s['accounting']
    c.need(a and a[1].split()[0].rstrip('+') in TERMINAL and not s['queue'] and not s['line_queue'],'terminal release not proved')
    c.need(s['queue_exit']==0 or (s['queue_exit']==1 and 'Invalid job id' in s['queue_stderr']),'queue query did not prove release')
    c.need(a[2].isdecimal() and (int(a[2])==0 or a[3].split(',').count('gres/gpu=3')==1),'accounting allocation mismatch')
    if int(a[2]):
        reaped=s['evidence']['processes-reaped.json']
        c.need(reaped and reaped.get('all_reaped') is True and not reaped.get('remaining_owned_processes'),'owned cleanup not proved')
        c.need(s['evidence']['controller-end-reason.json'],'controller terminal receipt missing')
    return s

def stop(binding):
    s=status(binding);f=s['scheduler']
    c.need(f and f['JobState'] not in TERMINAL,'no active owned job')
    p=subprocess.run(['scancel',binding['job']],capture_output=True,text=True,timeout=15)
    result=dict(binding=binding,exit=p.returncode,stdout=p.stdout,stderr=p.stderr,epoch=time.time())
    c.save(c.ROOT/'stop-result.json',result);c.need(p.returncode==0,'owned scancel failed');return result

def export(binding):
    terminal(binding)
    target=c.ROOT/'logs'/('full-demo-export-'+binding['job']+'.tar.gz');receipt=c.ROOT/'logs'/('full-demo-export-'+binding['job']+'.json')
    if receipt.exists():
        old=c.read(receipt);c.need(target.is_file() and c.sha(target)==old['sha256'],'existing archive changed');return old
    c.need(not target.exists(),'partial archive retained; reconcile explicitly')
    state=c.ROOT/'state'/binding['job'];files,omitted=export_files(state)
    for name in ('full-source-manifest.json','cpu-validation-complete.json','payload/job-binding.json','submission-intent.json','submission-result.json','release-intent.json','release-result.json','tts-link-qualified.json','execution-freeze-manifest.json'):
        path=c.ROOT/name
        if path.is_file():files['qualification/'+name]=path
    for ext in ('out','err'):
        path=c.ROOT/'logs'/('slurm-'+binding['job']+'.'+ext)
        if path.is_file():files['slurm.'+ext]=path
    script=c.ROOT/'logs'/('submitted-'+binding['job']+'.sbatch')
    if script.is_file():files['submitted.sbatch']=script
    hashes={name:c.sha(p) for name,p in files.items()}
    with tarfile.open(target,'x:gz',compresslevel=1) as tar:
        for name,p in sorted(files.items()):tar.add(p,arcname=name,recursive=False)
    result=dict(binding=binding,archive=str(target),sha256=c.sha(target),files=hashes,omitted_files=omitted,epoch=time.time())
    c.save(receipt,result);return result
