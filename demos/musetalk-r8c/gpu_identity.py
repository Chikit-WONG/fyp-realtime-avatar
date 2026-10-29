"""Exactly two ordered full GPUs from inherited CUDA mask; no context allocation."""
import json,os,re,subprocess,sys,time
from pathlib import Path
from runtime_guard import ROOT,require,verify_payload,write_json
from cuda_driver import CudaDriver,parse_nvml,UUID_RE,QUERY,MIN_MIB,MAX_MIB,pci_identity

def mask(env):
 value=env.get('CUDA_VISIBLE_DEVICES','');tokens=value.split(',')
 require(len(tokens)==2 and all(t and t==t.strip() and (re.fullmatch('[0-9]+',t) or UUID_RE.fullmatch(t)) for t in tokens),'Exactly two inherited complete GPU identifiers required')
 ids=[str(int(t)) if t.isdecimal() else t.lower() for t in tokens]
 require(len(set(ids))==2,'GPU mask identifiers must be distinct');return value

def probe(driver,runner,env):
 original=mask(env);driver.initialize();require(driver.count()==2,'CUDA must expose exactly two GPUs')
 devices=[];queries=[]
 for index in (0,1):
  d=driver.device(index);require(d['ordinal']==index and UUID_RE.fullmatch(d['uuid']) is not None,'Invalid ordered CUDA UUID')
  require(re.search(r'\bH100\b',d['name']) and MIN_MIB*1024**2<=d['total_bytes']<=MAX_MIB*1024**2,'Full H10080GB required')
  r=runner(['nvidia-smi','--id='+d['uuid'],'--query-gpu='+QUERY,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  require(r.returncode==0 and not r.stderr.strip(),'Exact UUID NVML query failed');queries.append(parse_nvml(r.stdout,d));devices.append(d)
 require(len({d['uuid'].lower() for d in devices})==2 and len({pci_identity(d['pci_bus_id']) for d in devices})==2,'Assigned GPUs must be two distinct physical devices')
 require(len({q['driver_version'] for q in queries})==1,'Assigned driver versions differ')
 require(env.get('CUDA_VISIBLE_DEVICES')==original,'Inherited mask changed during discovery')
 return dict(passed=True,original_cuda_visible_devices=original,cuda_device_count=2,ordered_uuids=[d['uuid'] for d in devices],cuda_devices=devices,nvml=queries,context_created=False)

def main():
 sha=verify_payload();job=os.environ.get('SLURM_JOB_ID','');require(re.fullmatch('[1-9][0-9]*',job) is not None,'Current Slurm job required')
 out=ROOT/'results'/job/'gpu-identity.json';require(out.parent.is_dir(),'Job output directory required')
 result=dict(job_id=job,root=str(ROOT),payload_sha256=sha,started_epoch=time.time(),**probe(CudaDriver(),subprocess.run,os.environ))
 result['finished_epoch']=time.time();write_json(out,result)
 print(json.dumps(dict(job_id=job,ordered_uuids=result['ordered_uuids'],proof_sha256=__import__('hashlib').sha256(out.read_bytes()).hexdigest())))
if __name__=='__main__':main()
