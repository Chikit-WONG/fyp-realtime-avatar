"""Owned process cleanup, derived byte-for-byte in AST from completed r3 controller."""
import os,signal,subprocess,time
import reference_contract as c

def group_members(pgids):
    raw=subprocess.check_output(['ps','-eo','pid=,ppid=,pgid=,sid=,args='],text=True,timeout=10)
    out=[]
    for line in raw.splitlines():
        v=line.strip().split(None,4)
        if len(v)==5 and int(v[2]) in pgids:out.append(dict(pid=int(v[0]),ppid=int(v[1]),pgid=int(v[2]),sid=int(v[3]),command=v[4]))
    return out

def cleanup(children,state):
    groups={p.pid for _,p in children}
    before=group_members(groups);c.save(state/'processes-before-cleanup.json',before)
    for group in groups:
        if any(x['pgid']==group for x in before):
            try:os.killpg(group,signal.SIGTERM)
            except ProcessLookupError:pass
    until=time.monotonic()+20
    while group_members(groups) and time.monotonic()<until:
        for _,p in children:p.poll()
        time.sleep(.2)
    for group in {r['pgid'] for r in group_members(groups)}:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    direct=[]
    for name,p in children:
        direct.append(dict(role=name,pid=p.pid,exit=p.wait(timeout=8)))
    until=time.monotonic()+8
    remaining=group_members(groups)
    while remaining and time.monotonic()<until:time.sleep(.2);remaining=group_members(groups)
    proof=dict(all_reaped=not remaining,children=direct,remaining_owned_processes=remaining,epoch=time.time())
    c.save(state/'processes-reaped.json',proof);c.need(proof['all_reaped'],'owned processes remain')
    return proof

def run_logged(args,state,name,env=None,timeout=90):
    p=subprocess.run(args,env=env,capture_output=True,timeout=timeout)
    (state/(name+'.stdout')).write_bytes(p.stdout);(state/(name+'.stderr')).write_bytes(p.stderr)
    c.save(state/(name+'.receipt.json'),dict(command=args,exit=p.returncode,epoch=time.time()))
    c.need(p.returncode==0,name+' failed; see original stdout/stderr')
    return p.stdout.decode('utf8')

def safe_environment(env):
    return {k:v for k,v in env.items() if not any(part in k.upper() for part in ('TOKEN','KEY','PASSWORD','SECRET','CREDENTIAL'))}
