"""Frozen finite-window protocol; candidate sources are separate immutable revisions."""
import hashlib, json, re, time
from pathlib import Path
FILES=('listen_style.py','media-T.py','gateway-rewind-V.py','worker-rewind-V.py',
       'worker-api-V.py','worker-demo-V.py','model_memory.py','worker-step0-profile.py','feature.json','speaker_filter.py','vad_owner.py','spec_open.py','idle_pacing.py','pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py','colour_trace.py','fast_sr.py')
LABEL=re.compile(r'[A-Z][A-Za-z0-9_-]{0,31}')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.replace(p)
def revision(root,label,qualified=True):
    if not LABEL.fullmatch(label):raise ValueError('invalid revision label')
    r=root/label
    if r.is_symlink() or r.resolve().parent!=root.resolve():raise ValueError('revision path')
    m=json.loads((r/'manifest.json').read_text())
    if m['label']!=label or set(m['files'])!=set(FILES):raise ValueError('revision manifest')
    for n,h in m['files'].items():
        f=r/n
        if f.is_symlink() or f.resolve().parent!=r.resolve() or sha(f)!=h:raise ValueError('revision bytes '+n)
    digest=hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    config=json.loads((r/'feature.json').read_text())
    if set(config)!=set(('gateway','worker')):raise ValueError('feature sections')
    if qualified:
        q=json.loads((r/'qualified.json').read_text())
        if not q['passed'] or q['gpu_used'] or q['digest']!=digest:raise ValueError('CPU qualification missing')
    return r,digest,config

def command(d,binding):
    if d['binding']!=binding:raise ValueError('command belongs to another job')
    if not re.fullmatch(r'[0-9]{17}-[0-9a-f]{8}',d['id']):raise ValueError('command id')
    if d['op']=='stop':return d
    if d['op']!='test' or not LABEL.fullmatch(d['revision']) or not re.fullmatch(r'[0-9a-f]{64}',d['digest']):raise ValueError('command operation')
    if d['suite'] not in ('short','formal'):raise ValueError('test suite')
    return d

def idle_expiry(lease,binding,completed,now,hard):
    expiry=min(hard,completed+900)
    if lease:
        if lease.get('binding')!=binding:raise ValueError('lease belongs to another job')
        issued=lease['issued_epoch'];until=lease['until_epoch']
        if issued>now+5 or until<issued or until-issued>900:raise ValueError('invalid lease duration')
        expiry=min(hard,max(expiry,until))
    return expiry

def features(cfg,defaults):
    # Preserve the verified Hopper precision, device routing and resource settings.
    for section in ('gateway','worker'):
        extra={'DH_VAD_OWNER_THREAD','DH_OWNED_RELEASE_PRESENTED','DH_NATURAL_TAIL_DRAIN','DH_ORDINARY_PCM_DEFER','DH_IDLE_READY_INVENTORY','DH_RESERVE_PHASE_TRACE'} if section=='gateway' else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_COLOUR_PHASE_TRACE'}
        if set(cfg[section])-extra!=set(defaults[section]):raise ValueError('unknown or missing feature')
        if section=='gateway' and cfg[section].get('DH_VAD_OWNER_THREAD','0') not in ('0','1'):raise ValueError('invalid VAD ownership mode')
        if section=='gateway' and cfg[section].get('DH_OWNED_RELEASE_PRESENTED','0') not in ('0','1'):raise ValueError('invalid owned release presentation mode')
        if section=='gateway' and cfg[section].get('DH_NATURAL_TAIL_DRAIN','0') not in ('0','1'):raise ValueError('invalid natural tail mode')
        if section=='gateway' and cfg[section].get('DH_ORDINARY_PCM_DEFER','0') not in ('0','1'):raise ValueError('invalid ordinary PCM mode')
        if section=='gateway' and cfg[section].get('DH_IDLE_READY_INVENTORY','0') not in ('0','1'):raise ValueError('invalid inventory mode')
        if section=='worker' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid decode diagnostic mode')
        if section=='gateway' and cfg[section].get('DH_RESERVE_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid reserve diagnostic mode')
        if section=='worker' and cfg[section].get('LIVEACT_BACKEND_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid backend diagnostic mode')
        if section=='worker' and cfg[section].get('LIVEACT_BACKEND_PHASE_TRACE','0')=='1' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0')!='1':raise ValueError('backend trace requires decode identity')
        if section=='worker' and cfg[section].get('LIVEACT_HOST_STEP_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid host step diagnostic mode')
        if section=='worker' and cfg[section].get('LIVEACT_HOST_STEP_PHASE_TRACE','0')=='1' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0')!='1':raise ValueError('host step trace requires decode identity')
        if section=='worker' and cfg[section].get('LIVEACT_COLOUR_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid colour diagnostic mode')
        if section=='worker' and cfg[section].get('LIVEACT_COLOUR_PHASE_TRACE','0')=='1' and any(cfg[section].get(k,'0')!='1' for k in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE')):raise ValueError('colour trace requires existing decode/backend/host identity')
        if any(not isinstance(v,str) for v in cfg[section].values()):raise ValueError('non-string feature')
    mutable={'gateway':{'DH_RESERVE_PHASE_TRACE','DH_IDLE_READY_INVENTORY','DH_ORDINARY_PCM_DEFER','DH_NATURAL_TAIL_DRAIN','DH_OWNED_RELEASE_PRESENTED','DH_VAD_OWNER_THREAD','FYP_R13_ARM','FYP_SHORT_INTERRUPT_TAIL','FYP_THINK_RELEASE',
                       'DH_GESTURE_REWIND_HISTORY','DH_LISTEN_HOST_ACTIONS','DH_LIVEACT_PLAYBACK_PACING'},
             'worker':{'LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_GESTURE_REWIND_HISTORY','LIVEACT_PLAYBACK_REWIND_JOURNAL_HOST',
                       'LIVEACT_PLAYBACK_REWIND_JOURNAL_MB','PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'}}
    for section in mutable:
        for key,value in cfg[section].items():
            if key not in mutable[section] and value!=defaults[section][key]:raise ValueError('fixed hardware/behavior setting '+key)
    if cfg['worker']['LIVEACT_PLAYBACK_REWIND_JOURNAL_HOST'] not in ('0','1'):raise ValueError('journal host')
    if not 1<=int(cfg['worker']['LIVEACT_PLAYBACK_REWIND_JOURNAL_MB'])<=32768:raise ValueError('journal memory cap')
    alloc=cfg['worker']['PYTORCH_ALLOC_CONF']
    allowed=('backend:native','backend:native,pinned_use_cuda_host_register:True,pinned_num_register_threads:8')
    if alloc not in allowed or cfg['worker']['PYTORCH_CUDA_ALLOC_CONF']!=alloc:
        raise ValueError('allocator mode must be an exact allowed pair')
    return cfg
