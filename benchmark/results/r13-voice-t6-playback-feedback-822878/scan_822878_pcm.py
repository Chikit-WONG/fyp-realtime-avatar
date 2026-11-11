from pathlib import Path
import json,hashlib,wave,numpy as np
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');W=Path(__file__).parent
def read(p):return json.loads(p.read_text('utf-8-sig'))
roots=[P/'output/r13-voice-multisentence-20261111-r1/job-822300',P/'output/r13-voice-t6-diagnostic-20261111-r1/job-822878']
rows=[]
for root in roots:
 for s in read(root/'review/samples.json')['samples']:
  if root==roots[0] and s['mode']!='reference':continue
  p=P/s['original_wav'];raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==s['sha256']
  with wave.open(str(p),'rb') as f:sr=f.getframerate();pcm=f.readframes(f.getnframes());assert f.getnchannels()==1 and f.getsampwidth()==2
  x=np.frombuffer(pcm,dtype='<i2').astype(np.float64)/32768;d=np.abs(np.diff(x));indices=np.argsort(d)[-12:][::-1]
  grids=[]
  for step in [7680,23040]:
   ix=np.arange(step,len(x),step)-1;v=d[ix];blocks=d[:len(d)//step*step].reshape(-1,step)
   phase=np.mean(blocks,axis=0) if len(blocks) else np.array([])
   grids.append(dict(hypothetical_period_samples=step,seconds=step/sr,count=len(ix),mean=float(np.mean(v)) if len(v) else None,max=float(np.max(v)) if len(v) else None,global_mean=float(d.mean()),mean_ratio=float(np.mean(v)/d.mean()) if len(v) else None,boundary_phase_rank_by_mean=int(np.sum(phase>phase[-1])+1) if len(phase) else None,top_phase_indices=np.argsort(phase)[-8:][::-1].tolist(),values=[dict(index=int(i+1),seconds=float((i+1)/sr),delta=float(d[i])) for i in ix]))
  z=np.r_[False,x==0,False];starts=np.flatnonzero(np.diff(z.astype(int))==1);ends=np.flatnonzero(np.diff(z.astype(int))==-1)
  rows.append(dict(job=root.name,id=s['id'],path=s['original_wav'],sha256=s['sha256'],seconds=len(x)/sr,max_delta=float(d.max()),delta_p999=float(np.quantile(d,.999)),largest_sample_differences=[dict(index=int(i+1),seconds=float((i+1)/sr),delta=float(d[i])) for i in indices],exact_zero_runs_at_least_1ms=[dict(start=int(a),length=int(b-a),seconds=float(a/sr)) for a,b in zip(starts,ends) if b-a>=sr*.001],exploratory_grids=grids))
out=dict(scope='Existing unmodified original PCM; numerical exploratory inspection, not listening or a quality classifier. Grid periods are hypotheses until verified against installed decoder/config; no word alignment.',audio_changed=False,agent_heard=False,rows=rows)
(W/'822878-pcm-scan-initial.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n','utf8')
for r in rows:print(r['job'],r['id'],'maxdiff',round(r['max_delta'],4),'zero_runs',len(r['exact_zero_runs_at_least_1ms']),'grid_ratios',[(g['seconds'],round(g['mean_ratio'],2),g['boundary_phase_rank_by_mean']) for g in r['exploratory_grids']])
