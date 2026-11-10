from pathlib import Path
import subprocess,json,time,sys
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
J=P/'output/r13-colour-observe-20261110-r1/job-818315';R=J/'review';H=P/'deployment/r13-colour-observe-review-20261110-r1'
logs=R/'supplement-command-logs';logs.mkdir(exist_ok=True)
py='D:/develop/AnacondaData/anaconda3/envs/PDSH/python.exe'
rows=[]
for name in ['raw_session_review','critical_review','raw_link_supplement']:
 cmd=[py,'-X','utf8','-I','-B',str(H/(name+'.py')),str(J)]
 start=time.time()
 with (logs/(name+'.stdout.txt')).open('wb') as out,(logs/(name+'.stderr.txt')).open('wb') as err:
  r=subprocess.run(cmd,cwd=P,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 row=dict(name=name,command=cmd,start=start,end=time.time(),returncode=r.returncode)
 rows.append(row);(logs/'receipt.json').write_text(json.dumps(rows,indent=2)+'\n','utf8')
 print(json.dumps(row),flush=True)
 if r.returncode: print((logs/(name+'.stderr.txt')).read_text('utf8'),flush=True);sys.exit(r.returncode)
