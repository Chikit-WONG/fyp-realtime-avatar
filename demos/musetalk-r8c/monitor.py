"""Owned-process health/readiness supervisor; no credentials or model imports."""
import argparse,json,os,re,socket,sys,time,urllib.request
from pathlib import Path
# Host invokes this file under -I; explicitly admit only its reviewed sibling root.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime_guard import ROOT,B_SHA,require,write_json
SERVICES={'qwen':19410,'asr':19767,'tts':19501,'gateway':19224}
def proc(pid):
 p=Path('/proc')/str(pid)
 try:
  if p.stat().st_uid!=os.geteuid():return None
  fields=(p/'stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=pid,state=fields[0],parent=int(fields[1]),group=int(fields[2]),session=int(fields[3]),start_ticks=int(fields[19]))
 except (OSError,ValueError,IndexError):return None

def register(name,pid,out):
 require(name in SERVICES and isinstance(pid,int) and pid>0,'Exact service/PID required')
 p=proc(pid);require(p and p['parent']==os.getppid() and p['session']==pid and p['group']==pid,'Owned isolated child process identity required')
 write_json(out/(name+'-process.json'),dict(service=name,port=SERVICES[name],**p))

def registered(out,names=None):
 records={}
 for name in (SERVICES if names is None else names):
  row=json.loads((out/(name+'-process.json')).read_bytes());p=proc(row['pid'])
  require(row['service']==name and row['port']==SERVICES[name] and p and p['state']!='Z' and all(p[k]==row[k] for k in ('parent','group','session','start_ticks')),'Owned service leader exited/identity changed: '+name)
  records[name]=row
 return records

def listeners(records):
 """Require every service socket inode to belong to its recorded own session."""
 desired={r['port']:r for r in records.values()};inodes={}
 for name in ('tcp','tcp6'):
  for raw in (Path('/proc/net')/name).read_text().splitlines()[1:]:
   f=raw.split()
   if len(f)<10 or f[3]!='0A':continue
   port=int(f[1].split(':')[1],16)
   if port in desired:inodes[f[9]]=port
 require(set(inodes.values())==set(desired),'Expected all four actual listeners')
 owners={inode:[] for inode in inodes}
 for p in Path('/proc').iterdir():
  if not p.name.isdecimal():continue
  info=proc(int(p.name))
  if not info:continue
  try:
   for fd in (p/'fd').iterdir():
    try:link=os.readlink(fd)
    except OSError:continue
    match=re.fullmatch(r'socket:\[(\d+)\]',link)
    if match and match[1] in owners:owners[match[1]].append(info)
  except OSError:continue
 for inode,port in inodes.items():
  r=desired[port];require(owners[inode] and all(o['session']==r['session'] and o['start_ticks']>=r['start_ticks'] for o in owners[inode]),'Service socket is not wholly owned by the recorded session')
 return {str(port):sorted({o['pid'] for inode,p in inodes.items() if p==port for o in owners[inode]}) for port in desired}

def health(port,path):
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:'+str(port)+path,timeout=2) as response:
  require(response.status==200,'Non-ready health status');raw=response.read(262145);require(len(raw)<=262144,'Oversized health response')
 return json.loads(raw) if raw.strip() else {}

def validate_health(value,job,sha,uuid):
 expected={'job_id':job,'root':str(ROOT),'payload_sha256':sha,'renderer_gpu_uuid':uuid.lower(),'reference_sha256':B_SHA,'first_buffer_s':.55,'reply_limit_s':60,'batch_size':4,'max_ahead_frames':16,'dialogue_warmup_required':True,'dialogue_warmup_passed':True,'representative_warmup_cases':2}
 for key,wanted in expected.items():
  got=value.get(key);got=got.lower() if key=='renderer_gpu_uuid' and isinstance(got,str) else got
  require(got==wanted,'R8 health identity differs: '+key)
 require(value.get('ready') is True and value.get('real_model_inference') is True and value.get('contract_test_double') is False,'Real model readiness required')
 return value

def wait_upstream(out):
 started=time.monotonic();deadline=int(os.environ['FYP_HARD_DEADLINE_EPOCH'])-180
 while time.time()<deadline and time.monotonic()-started<600:
  records=registered(out,('qwen','asr','tts'))
  try:
   health(19410,'/health');a=health(19767,'/health');t=health(19501,'/health')
   require(a.get('ready') is True and t.get('ready') is True,'Upstream not ready');listeners(records)
   write_json(out/'upstream-ready.json',dict(passed=True,job_id=os.environ['SLURM_JOB_ID'],payload_sha256=os.environ['FYP_MANUAL_PAYLOAD_SHA256'],ready_epoch=time.time(),scope='Owned GPU0 dialogue services ready before renderer startup'))
   return
  except (OSError,ValueError,TimeoutError,json.JSONDecodeError):time.sleep(3)
 raise RuntimeError('Bounded owned upstream startup failed')

def watch(out):
 job=os.environ['SLURM_JOB_ID'];sha=os.environ['FYP_MANUAL_PAYLOAD_SHA256'];deadline=int(os.environ['FYP_HARD_DEADLINE_EPOCH'])-60
 identity=json.loads((out/'gpu-identity.json').read_bytes());require(identity.get('job_id')==job and identity.get('payload_sha256')==sha and identity.get('passed') is True,'GPU identity proof mismatch')
 uuid=identity['ordered_uuids'][1];started=time.monotonic();ready=False
 while time.time()<deadline:
  records=registered(out)
  try:
   health(19410,'/health');a=health(19767,'/health');t=health(19501,'/health')
   require(a.get('ready') is True and t.get('ready') is True,'Upstream not ready')
   v=validate_health(health(19224,'/health'),job,sha,uuid);owned=listeners(records)
   if not ready:
    value=dict(schema_version=1,job_id=job,root=str(ROOT),payload_sha256=sha,ready=True,real_model_inference=True,renderer_gpu_uuid=uuid,ordered_uuids=identity['ordered_uuids'],service_processes=records,listeners=owned,health=v,ready_epoch=time.time(),session_deadline_epoch=deadline,hard_deadline_epoch=deadline+60)
    write_json(out/'ready.json',value);print(json.dumps(dict(ready=True,job_id=job,session_deadline_epoch=deadline)),flush=True);ready=True
  except (OSError,ValueError,TimeoutError,json.JSONDecodeError):
   if ready:raise RuntimeError('Previously ready owned service lost health/identity')
   require(time.monotonic()-started<600,'Bounded service startup exceeded ten minutes')
  time.sleep(3 if not ready else 5)
 write_json(out/'supervisor-finished.json',dict(job_id=job,payload_sha256=sha,ready_was_reached=ready,finished_epoch=time.time(),reason='one-minute-before-Slurm-hard-deadline'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['register','watch','wait-upstream']);p.add_argument('--service');p.add_argument('--pid',type=int);a=p.parse_args();job=os.environ['SLURM_JOB_ID'];require(re.fullmatch('[1-9][0-9]*',job),'Exact job required');out=ROOT/'results'/job
 if a.action=='register':register(a.service,a.pid,out)
 elif a.action=='wait-upstream':wait_upstream(out)
 else:watch(out)
