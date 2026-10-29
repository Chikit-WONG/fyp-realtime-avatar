"""Frozen R8 payload/runtime gates. Import performs no service/GPU/SSH operation."""
import hashlib,json,os,re,socket,sys,time
from pathlib import Path
ROOT=Path('/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8')
RUNTIME=Path('/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3')
BASE=Path('/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922')
ENVROOT=Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs')
LAB=Path('/data/user/ckwong627/workdir/fyp-renderer-lab-20260926')
LEGACY=Path('/data/user/ckwong627/workdir/fyp-liveact-20260923')
PORTS=(19410,19767,19501,19600,19220,19221)
B_SHA='7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550'
MODEL_NAMES=('Qwen3.6-35B-A3B-FP8','nemotron-3.5-asr-streaming-0.6b','Fun-CosyVoice3-0.5B-2512','wetext')
def require(ok,message):
 if not ok:raise ValueError(message)
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def ordinary(path):
 require(path.is_file() and not path.is_symlink() and path.resolve()==path,'Expected ordinary canonical file: '+str(path));return path
def signature(rows):return hashlib.sha256(json.dumps({r['path']:r['sha256'] for r in rows},sort_keys=True,separators=(',',':')).encode()).hexdigest()
def verify_payload(root=ROOT,env=None):
 env=os.environ if env is None else env
 require(env.get('FYP_MANUAL_ROOT')==str(root),'Unexpected R8 root')
 require(root.is_dir() and not root.is_symlink() and root.resolve()==root,'Unsafe R8 root')
 m=json.loads(ordinary(root/'deployment-manifest.json').read_bytes());rows=m.get('files',[])
 require(isinstance(rows,list) and bool(rows),'Empty frozen payload');seen=set()
 for r in rows:
  n=r['path'];require(isinstance(n,str) and n and '\\' not in n and ':' not in n and not n.startswith('/') and all(x not in ('','.','..') for x in n.split('/')) and n not in seen,'Unsafe/duplicate payload path');seen.add(n)
  p=ordinary(root/n);raw=p.read_bytes();require(len(raw)==r['size'] and hashlib.sha256(raw).hexdigest()==r['sha256'],'Frozen R8 file differs: '+n)
  if n.endswith(('.sh','.sbatch')):require(b'\r' not in raw,'CR byte in shell payload')
 sha=signature(rows);require(sha==m.get('payload_sha256')==env.get('FYP_MANUAL_PAYLOAD_SHA256'),'Submitted R8 payload differs')
 require(m.get('root')==str(root),'Manifest root differs');return sha

def verify_runtime():
 rows=json.loads((ROOT/'runtime-source-pins.json').read_bytes())
 require(len(rows)==6,'Expected five approved runtime sources plus one fresh pinned Chinese warmup')
 for r in rows:
  p=ordinary(RUNTIME/r['path']);require(p.stat().st_size==r['size'] and digest(p)==r['sha256'],'Approved runtime source drift: '+r['path'])
 require(digest(ordinary(ROOT/'assets/references/official_neutral.png'))==B_SHA,'Reference B differs')
 return rows

def model_rows():
 rows=[]
 for name in MODEL_NAMES:
  directory=BASE/'models'/name
  require(directory.is_dir() and not directory.is_symlink() and directory.resolve()==directory,'Unsafe existing model directory')
  files=sorted(p for p in directory.rglob('*') if p.is_file() and '.cache' not in p.relative_to(directory).parts)
  require(files,'Missing model files: '+name)
  for p in files:
   ordinary(p);rows.append(dict(path=str(p),size=p.stat().st_size,sha256=digest(p)))
 for name in ('voice.wav','voice.txt'):
  p=ordinary(LEGACY/'assets'/name);rows.append(dict(path=str(p),size=p.stat().st_size,sha256=digest(p)))
 return rows

def snapshot_model_pins(out):
 require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Model snapshot is a CPU-only step')
 out=Path(out);require(out.is_absolute() and out.parent==ROOT and not out.exists(),'New target-root model pin file required')
 value=dict(schema_version=1,root=str(ROOT),model_rows=model_rows(),scope='CPU streaming SHA of existing local models and voice; no imports, GPU or credential material')
 with out.open('x',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2);stream.write('\n')
 return dict(rows=len(value['model_rows']),sha256=digest(out),gpu_used=False)

def verify_voice_aliases():
 proof=json.loads(ordinary(ROOT/'voice-alias-pins.json').read_bytes());rows=proof.get('files',[])
 require(proof.get('root')==str(ROOT) and len(rows)==2,'Exactly two approved voice alias pins required')
 expected={str(RUNTIME/'assets/voice.wav'):str(LEGACY/'assets/voice.wav'),str(RUNTIME/'assets/voice.txt'):str(LEGACY/'assets/voice.txt')}
 require({r['alias']:r['canonical'] for r in rows}==expected,'Unreviewed voice alias/target forbidden')
 require((RUNTIME/'assets').is_symlink() and (RUNTIME/'assets').resolve()==LEGACY/'assets','Expected exact approved old assets directory alias')
 verified=[]
 for row in rows:
  alias=Path(row['alias']);target=ordinary(Path(row['canonical']))
  require(alias.is_file() and not alias.is_symlink() and alias.resolve()==target,'Approved voice alias does not resolve to the pinned canonical target')
  a=alias.stat();b=target.stat();require(os.path.samefile(alias,target) and (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino),'Approved alias and canonical leaf must be the same inode')
  require(a.st_size==b.st_size==row['size'] and digest(alias)==digest(target)==row['sha256'],'Approved voice alias or target bytes drifted')
  verified.append(dict(alias=str(alias),canonical=str(target),size=b.st_size,sha256=row['sha256'],same_inode=True,approved_assets_directory_symlink=True))
 return verified

def verify_model_pins():
 voice_aliases=verify_voice_aliases()
 proof=json.loads(ordinary(ROOT/'runtime-model-pins.json').read_bytes());rows=proof.get('model_rows',[])
 require(proof.get('root')==str(ROOT) and bool(rows),'Target-generated runtime model SHA pins required')
 allowed=[BASE/'models'/n for n in MODEL_NAMES]+[LEGACY/'assets/voice.wav',LEGACY/'assets/voice.txt'];seen=set();counts={str(p):0 for p in allowed}
 for r in rows:
  p=Path(r['path']);matches=[a for a in allowed if p==a or p.is_relative_to(a)]
  require(len(matches)==1 and str(p) not in seen,'Unsafe/duplicate model pin path');seen.add(str(p));counts[str(matches[0])]+=1
  ordinary(p);require(p.stat().st_size==r['size'] and digest(p)==r['sha256'],'Existing dialogue model or voice bytes drifted')
 require(all(counts.values()),'Required model family/voice omitted from SHA pins')
 return dict(files=len(rows),manifest_sha256=digest(ROOT/'runtime-model-pins.json'),voice_aliases=voice_aliases)

def ports_free():
 for port in PORTS:
  with socket.socket() as probe:probe.bind(('127.0.0.1',port))
 return list(PORTS)

def write_json(path,value):
 with Path(path).open('x',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2);stream.write('\n')

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['payload','runtime','ports','snapshot-models','models']);p.add_argument('--out',type=Path);a=p.parse_args()
 if a.action=='payload':r=dict(payload_sha256=verify_payload(),passed=True)
 elif a.action=='runtime':r=dict(runtime_sources=verify_runtime(),passed=True)
 elif a.action=='ports':r=dict(free_ports=ports_free())
 elif a.action=='snapshot-models':r=snapshot_model_pins(a.out)
 else:r=verify_model_pins()
 print(json.dumps(r))


def owned_receipt(job,reservation=None):
 require(re.fullmatch('[1-9][0-9]*',job or '') is not None,'Exact current job required')
 path=ordinary(ROOT/'logs'/('job-'+job+'.json'));value=json.loads(path.read_bytes())
 expected={'job_id':job,'root':str(ROOT),'job_name':'fyp-liveact-r6b-experience-r8','owner':'ckwong627','account':'ckwong627','partition':'acd_u','gpus':3,'cpus':24,'memory_gb':320,'maximum_seconds':2700,'command':str(ROOT/'interactive.sbatch'),'workdir':str(ROOT),'no_requeue':True}
 require(all(value.get(k)==v for k,v in expected.items()),'Experience immutable receipt differs')
 require(re.fullmatch('r-[0-9a-f]{32}',str(value.get('reservation_id',''))) is not None and re.fullmatch('[0-9a-f]{64}',str(value.get('payload_sha256',''))) is not None,'Receipt reservation/payload required')
 if reservation is not None:require(value['reservation_id']==reservation,'Wrong reservation')
 return value
