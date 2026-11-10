from pathlib import Path
import json,hashlib,subprocess,time,sys
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');J=P/'output/r13-colour-observe-20261110-r1/job-818315';R=J/'review';H=P/'deployment/r13-colour-observe-review-20261110-r1'
read=lambda n:json.loads((R/n).read_text('utf8'))
calls=read('calls.json');audit=read('full-call-audit.json')
dense=[[a,p,round(max(0,e['start_ms']/1000-.4),3),round(e['end_ms']/1000+.5,3)] for a,ps in audit.items() for p,c in ps.items() for e in c['events']]
quiet=[[a,p,list(c['quiet_observations_s'])[-1]] for a,ps in calls.items() for p,c in ps.items() if p!='warmup']
selection=dict(dense=dense,full=[[a,p] for a,ps in calls.items() for p in ps],quiet_details=quiet,scope='All seven observed full-call gaps, six complete AY recordings; AZ startup failure has no media. No paired comparison or old-event substitution.')
(R/'counterexample-selection.json').write_text(json.dumps(selection,indent=2)+'\n','utf8')
src=P/'deployment/r13-host-step-observe-review-20261110-r1/tail_visual.py';s=src.read_text('utf8');lo=s.index("for name in ['r13-AX-vs-AY.mp4'");hi=s.index("(V/'tail-visual-evidence.json')",lo);s=s[:lo]+s[hi:]
dst=H/'tail_visual.py';dst.write_text(s,'utf8');compile(s,str(dst),'exec')
(R/'tail-tool-provenance.json').write_text(json.dumps(dict(source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),destination_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),change='Remove unavailable old comparison first-frame rendering; exact natural tails and quiet intervals derive from current results.'),indent=2)+'\n','utf8')
logs=R/'media-command-logs';logs.mkdir(exist_ok=True);rows=[]
for name in ['export_counterexamples','tail_visual']:
 cmd=['D:/develop/AnacondaData/anaconda3/envs/PDSH/python.exe','-X','utf8','-I','-B',str(H/(name+'.py')),str(J)]
 t=time.time()
 with (logs/(name+'.stdout.txt')).open('wb') as out,(logs/(name+'.stderr.txt')).open('wb') as err:r=subprocess.run(cmd,cwd=P,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 row=dict(name=name,command=cmd,start=t,end=time.time(),returncode=r.returncode);rows.append(row);(logs/'receipt.json').write_text(json.dumps(rows,indent=2)+'\n','utf8');print(json.dumps(row),flush=True)
 if r.returncode:print((logs/(name+'.stderr.txt')).read_text('utf8'),flush=True);sys.exit(r.returncode)
