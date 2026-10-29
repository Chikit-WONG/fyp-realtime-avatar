"""Run A then B sequentially in one owned allocation, never submit another job."""
import json,os,re,signal,subprocess,sys,time
from pathlib import Path
S=Path('/data/user/ckwong627/workdir/fyp-dh-engine-sr2-ab-20261026-r1');P=S/'payload'
def save(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
 job=os.environ['SLURM_JOB_ID'];assert re.fullmatch(r'[1-9][0-9]*',job)
 bound=json.loads((P/'job-binding.json').read_text());assert bound['job']==job and bound['reservation']==os.environ['DH_RESERVATION'] and bound['payload_sha256']==os.environ['DH_PAYLOAD_SHA256']
 root=S/'state'/job;root.mkdir(parents=True,exist_ok=False)
 child=None;ending=False;rows=[]
 def stop(sig,frame):
  nonlocal ending
  ending=True
  if child and child.poll() is None:child.send_signal(signal.SIGTERM)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 try:
  for arm in ['A','B']:
   assert not ending,'Allocation ending'
   with (root/('controller-'+arm+'.log')).open('xb') as log:
    child=subprocess.Popen([sys.executable,'-I','-B',str(P/('arm_'+arm+'.py'))],stdout=log,stderr=subprocess.STDOUT)
    save(root/'active-arm.json',{'job':job,'arm':arm,'pid':child.pid,'started_epoch':time.time()})
    while child.poll() is None:time.sleep(.5)
   phase=root/arm;reaped=json.loads((phase/'processes-reaped.json').read_text());reason=json.loads((phase/'controller-end-reason.json').read_text())
   rows.append({'arm':arm,'exit':child.returncode,'reason':reason,'all_reaped':reaped['all_reaped']});save(root/'phases.json',rows)
   assert reaped['all_reaped']
   if ending:break
   assert child.returncode==0 and reason['type']=='StageFinished',rows[-1]
   if arm=='A':time.sleep(8)
 finally:
  if child and child.poll() is None:
   child.send_signal(signal.SIGTERM)
   try:child.wait(timeout=55)
   except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
  save(root/'orchestrator-end.json',{'job':job,'epoch':time.time(),'child_exit':child.returncode if child else None,'phase_results':rows,'note':'Slurm terminal and empty queue remain the authoritative GPU-release evidence'})
if __name__=='__main__':main()
