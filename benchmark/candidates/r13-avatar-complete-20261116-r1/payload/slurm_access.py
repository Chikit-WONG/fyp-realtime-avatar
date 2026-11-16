"""Read-only Slurm client dependencies for the private CPU gateway/client containers."""
from __future__ import annotations
import hashlib,json,os,stat
from pathlib import Path

MOUNTS=(
('/usr/bin/scontrol','/opt/fyp-slurm/scontrol'),
('/usr/lib64/slurm/libslurmfull.so','/opt/fyp-slurm/lib/libslurmfull.so'),
('/lib64/libreadline.so.7','/opt/fyp-slurm/lib/libreadline.so.7'),
('/lib64/libhistory.so.7','/opt/fyp-slurm/lib/libhistory.so.7'),
('/usr/lib64/libmunge.so.2','/opt/fyp-slurm/lib/libmunge.so.2'),
('/usr/lib64/slurm/auth_munge.so','/usr/lib64/slurm/auth_munge.so'),
('/usr/lib64/slurm/cred_munge.so','/usr/lib64/slurm/cred_munge.so'),
('/etc/slurm/slurm.conf','/opt/fyp-slurm/slurm.conf'),
('/run/munge/munge.socket.2','/run/munge/munge.socket.2'),
('/usr/lib64/slurm/hash_k12.so','/usr/lib64/slurm/hash_k12.so'),
('/usr/lib64/slurm/accounting_storage_slurmdbd.so','/usr/lib64/slurm/accounting_storage_slurmdbd.so'),
('/etc/passwd','/etc/passwd'),('/etc/group','/etc/group'),
('/run/nscd/socket','/var/run/nscd/socket'))
UNHASHED={'/etc/slurm/slurm.conf','/run/munge/munge.socket.2','/etc/passwd','/etc/group','/run/nscd/socket'}
PREFIX='/opt/fyp-slurm/bin'
def need(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_manifest(manifest):
    need(set(manifest)=={'schema','mounts','wrapper_sha256'},'unexpected dependency manifest keys')
    need(type(manifest['schema']) is int and manifest['schema']==1,'dependency schema')
    rows=manifest['mounts']
    need(isinstance(rows,list) and [(r.get('source'),r.get('target')) for r in rows]==list(MOUNTS),'dependency allowlist or order changed')
    for row in rows:
        need(row.get('read_only') is True,'writable scheduler dependency')
        if row['source'] not in UNHASHED:
            need(type(row.get('bytes')) is int and row['bytes']>0,'dependency size')
            need(isinstance(row.get('sha256'),str) and len(row['sha256'])==64,'dependency SHA')
        else:need('sha256' not in row and 'bytes' not in row,'identity/configuration contents must not be copied or hashed')
    need(isinstance(manifest['wrapper_sha256'],str) and len(manifest['wrapper_sha256'])==64,'wrapper SHA')
    return rows
def verify(root):
    root=Path(root)
    need(os.name=='posix' and root.is_absolute() and root.resolve()==root,'scheduler dependency check requires the actual Linux root')
    manifest_path=root/'payload/slurm-runtime-dependencies.json'
    need(manifest_path.is_file() and not manifest_path.is_symlink(),'dependency manifest missing or linked')
    manifest=json.loads(manifest_path.read_bytes());rows=validate_manifest(manifest)
    wrapper=root/'payload/slurm-client/scontrol'
    need(wrapper.is_file() and not wrapper.is_symlink() and wrapper.resolve().is_relative_to(root),'invalid scheduler wrapper')
    need(sha(wrapper)==manifest['wrapper_sha256'] and os.access(wrapper,os.X_OK),'scheduler wrapper changed or not executable')
    mounts=[]
    for row in rows:
        path=Path(row['source'])
        need(path.exists() and str(path.resolve())==row['resolved'],'scheduler dependency missing or resolved path changed: '+str(path))
        if row['source'] in ('/run/munge/munge.socket.2','/run/nscd/socket'):need(stat.S_ISSOCK(path.stat().st_mode),'normal scheduler/NSS query socket missing')
        else:need(path.is_file(),'scheduler dependency not a file')
        if row['source'] not in UNHASHED:
            need(path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],'scheduler binary or library changed: '+str(path))
        mounts.append(row['resolved']+':'+row['target']+':ro')
    mounts.append(str(wrapper)+':'+PREFIX+'/scontrol:ro')
    return mounts
def augment(args,host,root):
    need(isinstance(args,list) and args and args[-1].endswith('.sif'),'expected complete container prefix')
    need('--cleanenv' in args and '--nv' not in args,'scheduler access belongs to clean CPU roles only')
    need(host.get('APPTAINERENV_CUDA_VISIBLE_DEVICES')=='','CPU CUDA mask must be empty')
    path=host.get('APPTAINERENV_PATH')
    need(isinstance(path,str) and path and PREFIX not in path.split(':'),'invalid or duplicate private scheduler path')
    # Verify all dependencies before the container is launched; never replace ordinary model role libraries.
    mounts=verify(root);result=list(args[:-1])
    for item in mounts:result+=['--bind',item]
    result.append(args[-1]);env=dict(host);env['APPTAINERENV_PATH']=PREFIX+':'+path
    return result,env
