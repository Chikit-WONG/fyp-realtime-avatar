"""Independent three-H100 full-avatar contract, with no model imports."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time

ROOT=Path('/data/user/ckwong627/workdir/fyp-r13-midterm-recording-20261126-r1')
OLD=Path('/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1')
APP=ROOT/'app'
LABEL='r13-midterm-recording-20261126-r1'
JOB_NAME='fyp-r13-midterm-rec'
EXCLUDE=('ACD1-12','ACD1-13','ACD1-59','ACD1-56','ACD1-18')
PORT=18506
MAX_SECONDS=6000
SOFT_SECONDS=5940
QUALIFICATIONS=('historical_qualified_base', 'rewind_regression', 'node_recorder_cpu', 'schedule_and_wall_limit', 'ordered_user_inputs', 'browser_decoded_samples', 'private_inputs', 'sampling_artifact', 'remote_sources', 'model_inventory')

def need(value,message):
    if not value: raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def read(path):
    def pairs(values):
        out={}
        for k,v in values:
            need(k not in out,'duplicate JSON key');out[k]=v
        return out
    return json.loads(Path(path).read_bytes(),object_pairs_hook=pairs)

def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def fields(raw):
    need(isinstance(raw,str) and len(raw)<=65536 and '\0' not in raw,'invalid Slurm output')
    lines=[x for x in raw.splitlines() if x.strip()]
    need(len(lines)==1,'Slurm must return exactly one record')
    out={}
    for k,v in re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=([^\s]*)',lines[0]):
        need(k not in out,'duplicate Slurm field '+k);out[k]=v
    return out

def validate_binding(binding):
    need(set(binding)=={'job','reservation','payload_sha256','qualification_sha256'},'unexpected job binding')
    need(isinstance(binding['job'],str) and re.fullmatch(r'[1-9][0-9]{0,9}',binding['job']),'invalid job')
    need(isinstance(binding['reservation'],str) and re.fullmatch(r'r-[0-9a-f]{32}',binding['reservation']),'invalid reservation')
    for k in ('payload_sha256','qualification_sha256'):
        need(isinstance(binding[k],str) and re.fullmatch(r'[a-f0-9]{64}',binding[k]),'invalid bound SHA')

def _validate_single_job(raw,binding,hostname=None,running=False,now=None):
    validate_binding(binding);f=fields(raw)
    expected={'JobId':binding['job'],'JobName':JOB_NAME,'Account':'ckwong627','Partition':'acd_ue',
        'Requeue':'0','Restarts':'0','NumNodes':'1','NumCPUs':'24','MinMemoryNode':'256G',
        'WorkDir':ROOT.as_posix(),'Command':(ROOT/'payload/full.sbatch').as_posix(),'TimeLimit':'01:40:00',
        'Comment':binding['reservation']+':'+binding['payload_sha256']}
    for k,v in expected.items():need(f.get(k)==v,'job identity conflict '+k)
    need(f.get('UserId','').split('(')[0]=='ckwong627','foreign owner')
    exclusions=f.get('ExcNodeList','')
    need(exclusions=='ACD1-[12-13,18,56,59]' or set(exclusions.split(','))==set(EXCLUDE),'node exclusion changed')
    tres=f.get('AllocTRES') if running else f.get('ReqTRES')
    need(isinstance(tres,str) and tres.split(',').count('gres/gpu=3')==1,'exactly three allocated/requested GPUs required')
    if running:
        need(f.get('JobState')=='RUNNING','job is not running')
        need(isinstance(hostname,str) and f.get('NodeList','').casefold()==hostname.split('.')[0].casefold(),'node conflict')
        need(f['NodeList'] not in EXCLUDE,'excluded node')
        start=datetime.fromisoformat(f['StartTime']).timestamp()
        age=(time.time() if now is None else now)-start
        need(0<=age<SOFT_SECONDS,'job deadline exceeded')
    return f

def validate_job(raw,binding,hostname=None,running=False,now=None):
    # Slurm 23.11.11 actually emits 1-1 for an unallocated single-node request.
    # Accept only this exact pending case; preserve raw scheduler fields.
    validate_binding(binding);f=fields(raw)
    if f.get('NumNodes')!='1-1':return _validate_single_job(raw,binding,hostname,running,now)
    need(not running and f.get('JobState')=='PENDING','range allowed only for unallocated pending metadata')
    need(f.get('NodeList')=='' and f.get('AllocTRES')=='(null)','pending allocation conflict')
    need(f.get('NumTasks')=='1' and f.get('NumCPUs')=='24','task/CPU conflict')
    pairs={}
    for item in f.get('ReqTRES','').split(','):
        need(item.count('=')==1,'malformed pending TRES');k,v=item.split('=')
        need(k not in pairs,'duplicate pending TRES');pairs[k]=v
    need(pairs=={'cpu':'24','mem':'256G','node':'1','billing':'24','gres/gpu':'3'},'pending resource request differs')
    normalized,count=re.subn(r'(?<!\S)NumNodes=1-1(?=\s|$)','NumNodes=1',raw)
    need(count==1,'range field count differs')
    _validate_single_job(normalized,binding,hostname,False,now)
    return f

def sources(root,executing=()):
    root=Path(root)
    need(root.is_absolute() and root.resolve()==root and all(not p.is_symlink() for p in (root,*root.parents)),'unsafe deployment root')
    frozen=read(root/'full-source-manifest.json');items=frozen.get('files')
    need(frozen.get('schema')==1 and isinstance(items,dict) and items,'source manifest absent')
    need(canonical(items)==frozen.get('payload_sha256'),'source manifest digest mismatch')
    for name,digest in items.items():
        p=root/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and p.resolve().is_relative_to(root),'external source')
        need(p.is_file() and not p.is_symlink() and sha(p)==digest,'changed source '+name)
        if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
    for p in executing:
        p=Path(p);need(p.resolve()==p and p.is_relative_to(root) and p.relative_to(root).as_posix() in items,'unbound executing source')
    return frozen

def qualification_document(q,frozen,binding=None):
    need(type(q) is dict and q.get('passed') is True and q.get('gpu_used') is False,'full independent CPU qualification missing')
    need(q.get('payload_sha256')==frozen['payload_sha256'] and q.get('deployment')==ROOT.as_posix(),'qualification source mismatch')
    need(q.get('phase')=='prerecorded_interaction' and type(q.get('gpus')) is int and q['gpus']==3 and type(q.get('max_seconds')) is int and q['max_seconds']==MAX_SECONDS,'qualification scope mismatch')
    checks=q.get('checks')
    need(type(checks) is dict and set(checks)==set(QUALIFICATIONS) and all(checks[k] is True for k in QUALIFICATIONS),'incomplete qualification')
    proof=q.get('evidence')
    need(type(proof) is dict and len(proof)>=12,'qualification evidence missing')
    for name,digest in proof.items():
        need(type(name) is str and name and not name.startswith('/') and not Path(name).is_absolute() and '..' not in Path(name).parts and ':' not in name and chr(92) not in name,'qualification proof path invalid')
        need(type(digest) is str and re.fullmatch(r'[a-f0-9]{64}',digest),'qualification proof SHA invalid')
    if binding:
        validate_binding(binding)
        need(binding['payload_sha256']==frozen['payload_sha256'],'job qualification payload mismatch')
    return q

def qualification(root,frozen,binding=None):
    path=Path(root)/'cpu-validation-complete.json';q=qualification_document(read(path),frozen,binding)
    for name,digest in q['evidence'].items():
        p=Path(root)/name
        need(p.resolve().is_relative_to(Path(root)) and not p.is_symlink() and sha(p)==digest,'qualification evidence changed')
    if binding:need(binding['qualification_sha256']==sha(path),'job qualification binding mismatch')
    return q

def execution_freeze(root,frozen):
    root=Path(root);proof=read(root/'execution-freeze-manifest.json')
    need(proof.get('schema')==1 and proof.get('kind')=='EXECUTION_FREEZE_MANIFEST' and proof.get('execution_frozen') is True,'execution freeze missing')
    need(proof.get('payload_sha256')==frozen['payload_sha256'] and proof.get('files')==frozen['files'],'execution freeze source mismatch')
    need(proof.get('CPU_input_manifest')=='full-source-manifest.json' and proof.get('CPU_input_manifest_sha256')==sha(root/'full-source-manifest.json'),'CPU source snapshot changed')
    need(frozen.get('kind')=='CPU_CANDIDATE_SOURCE_SNAPSHOT' and frozen.get('execution_frozen') is False,'CPU snapshot history relabeled')
    return proof

def external_sources(root):
    rows=read(Path(root)/'payload/reference-external-sources.json')
    need(len(rows)>=17 and len({r['path'] for r in rows})==len(rows),'external source bindings missing/duplicate')
    for row in rows:
        p=Path(row['path'])
        need(str(p.resolve())==row['resolved'] and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'external source changed '+row['path'])
    return rows

def launch_contract(text):
    need(isinstance(text,str) and chr(13) not in text,'batch script must use LF bytes')
    expected={'job-name':JOB_NAME,'account':'ckwong627','partition':'acd_ue','nodes':'1','ntasks':'1',
              'cpus-per-task':'24','gres':'gpu:3','mem':'256G','time':'01:40:00',
              'exclude':','.join(EXCLUDE),'signal':'B:TERM@60'}
    lines=text.splitlines();directives={}
    for line in lines:
        if line.startswith('#SBATCH --') and '=' in line:
            key,value=line[len('#SBATCH --'):].split('=',1)
            need(key not in directives,'duplicate sbatch directive');directives[key]=value
    need(directives==expected and lines.count('#SBATCH --no-requeue')==1,'incorrect reference resources')
    need(text.count('full_controller.py')==1 and 'window_controller.py' not in text,'wrong GPU entry')
    need('test -n "${SLURM_JOB_ID:-}"' in text and 'exec python3 -I -B "$R/payload/full_controller.py"' in text,'missing preallocation guard')
    return True
