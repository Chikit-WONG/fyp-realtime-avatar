"""Job-owned local compiler artifacts; model paths and compiler controls unchanged.

The old NFS caches are never read, copied, cleared or reused. This is a storage
mitigation for 846990, not a claim that its intermittent ENOENT was reproduced.
"""
from pathlib import Path
import hashlib,json,os,re,secrets,socket,stat,sys,tempfile,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c

TARGET=Path('/data/models/.cache/soulx-liveact')
TARGETS={'torchinductor':TARGET/'torchinductor','triton':TARGET/'triton',
         'voxcpm_torchinductor':Path('/runtime-cache/voxcpm-omni/torchinductor'),
         'voxcpm_triton':Path('/runtime-cache/voxcpm-omni/triton'),
         'voxcpm_vllm':Path('/runtime-cache/voxcpm-omni/vllm')}
KINDS=tuple(TARGETS)
ROLE_KINDS={'liveact':('torchinductor','triton'),
            'voxcpm-omni':('voxcpm_torchinductor','voxcpm_triton','voxcpm_vllm')}
def host_target(state,kind):
    target=TARGETS[kind]
    if target.is_relative_to('/runtime-cache'):return state/'runtime-cache'/target.relative_to('/runtime-cache')
    return state/'model-cache'/target.relative_to('/data/models/.cache')
LOCAL_TYPES={'xfs','ext4','tmpfs'}
MIN_FREE=8*1024**3

def need(ok,message):
    if not ok:raise ValueError('compile cache: '+message)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def encode(value):return (json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()

def mount(path):
    path=str(path);rows=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left,right=line.split(' - ',1);fields=left.split()
        point=fields[4].replace('\\040',' ').replace('\\011','\t').replace('\\134','\\')
        if path==point or path.startswith(point.rstrip('/')+'/'):
            rows.append(dict(mount=point,fstype=right.split()[0],device=fields[2]))
    need(bool(rows),'mount unknown')
    return max(rows,key=lambda row:len(row['mount']))

def private_directory(path):
    path=Path(path)
    need(path.is_absolute() and path.resolve()==path,'directory symlink or noncanonical path')
    need(all(not p.is_symlink() for p in (path,*path.parents)),'symlink ancestor')
    st=path.lstat()
    need(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid(),'directory owner/type differs')
    need(stat.S_IMODE(st.st_mode)==0o700,'directory must be private 0700')
    return dict(device=st.st_dev,inode=st.st_ino)

def local_filesystem(path):
    info=mount(path)
    need(info['fstype'] in LOCAL_TYPES,'nonlocal or unsupported filesystem '+info['fstype'])
    st=os.statvfs(path);free=st.f_bavail*st.f_frsize
    need(free>=MIN_FREE,'less than 8GiB available')
    need(st.f_favail>=4096,'insufficient available inodes')
    return dict(info,free_bytes=free,free_inodes=st.f_favail)

def bound_state(state):
    state=Path(state)
    need(state.is_absolute() and state.resolve()==state and state.parent.parent==c.ROOT/'state'
         and state.name=='full' and not state.is_symlink(),'state outside exact candidate')
    job=state.parent.name
    need(bool(re.fullmatch(r'[1-9][0-9]{0,9}|cpu-[a-zA-Z0-9_-]{1,100}',job)),'invalid state/job name')
    binding=None
    if job.isdecimal():
        binding=c.read(c.ROOT/'payload/job-binding.json');c.validate_binding(binding)
        need(binding['job']==job and os.environ.get('SLURM_JOB_ID')==job,'numeric job binding differs')
    else:
        need(not os.environ.get('SLURM_JOB_ID') and not (c.ROOT/'payload/job-binding.json').exists(),
             'CPU probe cannot borrow allocation or live binding')
    need(os.getuid()==os.geteuid()==13355 and os.getgid()==os.getegid()==10034,'UID/GID differs')
    return state,job,binding

def write_new(path,raw):
    with Path(path).open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())

def round_trip(directory):
    nonce=secrets.token_hex(16);raw=('fyp-compiler-cache-'+nonce).encode()
    temporary=directory/('.fyp-write-'+nonce);final=directory/('.fyp-read-'+nonce)
    write_new(temporary,raw);os.replace(temporary,final)
    observed=final.read_bytes();need(observed==raw,'atomic write/read mismatch')
    # These small task-owned witnesses are retained. No old cache cleanup.
    return dict(file=final.name,sha256=digest(observed),bytes=len(observed))

def prepare(state):
    state,job,binding=bound_state(state)
    need(not (state/'compile-cache-host.json').exists(),'host proof already exists')
    tmp=Path('/tmp');need(tmp.resolve()==tmp and not tmp.is_symlink(),'unsafe /tmp')
    fs=local_filesystem(tmp)
    prefix='fyp-r13-compile-13355-'+job+'-'
    root=Path(tempfile.mkdtemp(prefix=prefix,dir=str(tmp)));private_directory(root)
    owner=dict(schema=1,candidate=str(c.ROOT),state=str(state),job=job,binding=binding,
               uid=os.getuid(),gid=os.getgid(),hostname=socket.gethostname(),local_root=str(root),
               helper_sha256=c.sha(__file__),nonce=secrets.token_hex(16))
    raw=encode(owner);write_new(root/'owner.json',raw)
    directories={}
    for kind in KINDS:
        directory=root/kind;directory.mkdir(mode=0o700)
        marker=directory/'.fyp-compile-owner.json';write_new(marker,raw)
        directories[kind]=dict(private_directory(directory),probe=round_trip(directory))
        target=host_target(state,kind)
        target.mkdir(parents=True,exist_ok=False)
    proof=dict(passed=True,owner=owner,owner_sha256=digest(raw),filesystem=fs,
               directories=directories,root_identity=private_directory(root),epoch=time.time(),
               model_or_compiler_parameters_changed=False,old_cache_reused=False,old_cache_deleted=False)
    c.save(state/'compile-cache-host.json',proof)
    return proof

def verify_host(state):
    state,job,binding=bound_state(state);proof=c.read(state/'compile-cache-host.json')
    need(proof.get('passed') is True,'host proof not passed')
    owner=proof['owner'];root=Path(owner['local_root'])
    need(root.parent==Path('/tmp') and root.name.startswith('fyp-r13-compile-13355-'+job+'-'),
         'local root outside exact job prefix')
    need(owner['candidate']==str(c.ROOT) and owner['state']==str(state) and owner['job']==job
         and owner['binding']==binding and owner['hostname']==socket.gethostname()
         and owner['uid']==os.getuid() and owner['gid']==os.getgid()
         and owner['helper_sha256']==c.sha(__file__),'owner/source/node/binding mismatch')
    raw=encode(owner);need(digest(raw)==proof['owner_sha256'],'owner digest mismatch')
    need(private_directory(root)==proof['root_identity'],'root identity changed')
    need((root/'owner.json').read_bytes()==raw,'root ownership marker differs')
    fs=local_filesystem(root)
    need(fs['device']==proof['filesystem']['device'] and fs['fstype']==proof['filesystem']['fstype'],
         'filesystem changed')
    need(set(proof['directories'])==set(KINDS),'directory set differs')
    for kind in KINDS:
        directory=root/kind;row=proof['directories'][kind]
        need(private_directory(directory)=={k:row[k] for k in ('device','inode')},'directory identity changed')
        need((directory/'.fyp-compile-owner.json').read_bytes()==raw,'directory ownership marker differs')
    return proof

def binds(state,role='liveact'):
    need(role in ROLE_KINDS,'unknown cache role')
    proof=verify_host(state);root=Path(proof['owner']['local_root'])
    return [str(root/kind)+':'+str(TARGETS[kind]) for kind in ROLE_KINDS[role]]

def toolchain(role='liveact'):
    need(role in ROLE_KINDS,'unknown cache role')
    manifest=c.read(c.ROOT/'compile-toolchain.json')
    files=manifest['files' if role=='liveact' else 'tts_files']
    site=c.OLD/('conda/liveact/lib/python3.10/site-packages' if role=='liveact' else 'conda/voxcpm-omni/lib/python3.12/site-packages')
    need(len(files)==(6 if role=='liveact' else 9),'compiler source manifest incomplete')
    for name,row in files.items():
        path=site/name
        need(path.resolve().is_relative_to(site) and path.is_file() and not path.is_symlink(),
             'compiler source path changed')
        need(path.stat().st_size==row['bytes'] and c.sha(path)==row['sha256'],
             'installed compiler source changed '+name)
    return dict(role=role,verified_source_files=len(files),manifest_sha256=c.sha(c.ROOT/'compile-toolchain.json'))

def verify_container(phase,role='liveact'):
    need(role in ROLE_KINDS,'unknown cache role')
    need(phase in ('admission','worker') and (phase!='worker' or role=='liveact'),'unknown check phase')
    proof=c.read('/state/compile-cache-host.json');owner=proof['owner']
    state,job,binding=bound_state(Path(owner['state']))
    need(owner['candidate']==str(c.ROOT) and owner['job']==job and owner['binding']==binding
         and owner['helper_sha256']==c.sha(__file__) and owner['hostname']==socket.gethostname()
         and owner['uid']==os.getuid() and owner['gid']==os.getgid(),'container source/identity mismatch')
    if phase=='admission':need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','admission must hide CUDA')
    raw=encode(owner);need(proof['owner_sha256']==digest(raw),'owner digest mismatch')
    rows={}
    need(set(proof['directories'])==set(KINDS),'directory set differs')
    for kind in ROLE_KINDS[role]:
        directory=TARGETS[kind];row=proof['directories'][kind]
        need(private_directory(directory)=={k:row[k] for k in ('device','inode')},'container bind identity differs')
        need((directory/'.fyp-compile-owner.json').read_bytes()==raw,'container ownership marker differs')
        fs=local_filesystem(directory)
        need(fs['mount']==str(directory) and fs['device']==proof['filesystem']['device']
             and fs['fstype']==proof['filesystem']['fstype'],'container compile mount differs')
        rows[kind]=dict(filesystem=fs,probe=round_trip(directory))
    result=dict(passed=True,phase=phase,role=role,binding=binding,job=job,host_proof_sha256=c.sha('/state/compile-cache-host.json'),toolchain=toolchain(role),
                owner_sha256=proof['owner_sha256'],directories=rows,helper_sha256=c.sha(__file__),
                GPU_API_calls=0,models_loaded=False,epoch=time.time())
    suffix='' if role=='liveact' else '-'+role
    c.save(Path('/state')/('compile-cache-'+phase+suffix+'.json'),result)
    return result

if __name__=='__main__':
    need(sys.argv[1:] in (['--check-container'],['--check-container','voxcpm-omni']),'explicit CPU check command required')
    print(json.dumps(verify_container('admission',sys.argv[2] if len(sys.argv)==3 else 'liveact')))
