from pathlib import Path
import hashlib,json,wave,io
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).parent
roots=[P/'output/r13-voice-multisentence-20261111-r1/job-822300',P/'output/r13-voice-t6-diagnostic-20261111-r1/job-822878']
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
def info(p):
 b=p.read_bytes()
 with wave.open(io.BytesIO(b),'rb') as w:params=list(w.getparams());pcm=w.readframes(w.getnframes())
 return dict(path=p.relative_to(P).as_posix(),bytes=len(b),sha256=sha(b),params=params,pcm_sha256=sha(pcm))
rows=[]
for direction in ['S1','R5']:
 ids=['T5-'+direction+'-reference','control_T5-'+direction]
 req=[read(r/'state/references'/i/'request.json') for r,i in zip(roots,ids)]
 wav=[info(r/'state/references'/i/'reference.wav') for r,i in zip(roots,ids)]
 rows.append(dict(direction=direction,request_json_equal=req[0]['json']==req[1]['json'],request_key_differences=[k for k in set(req[0]['json'])|set(req[1]['json']) if req[0]['json'].get(k)!=req[1]['json'].get(k)],old_json_without_reference={k:v for k,v in req[0]['json'].items() if k!='ref_audio'},wav=wav,wav_equal=wav[0]['sha256']==wav[1]['sha256'],pcm_equal=wav[0]['pcm_sha256']==wav[1]['pcm_sha256']))
configs=[read(r/'state/tts-configuration.json') for r in roots]
envdiff={k:[c['environment'].get(k) for c in configs] for k in set(configs[0]['environment'])|set(configs[1]['environment']) if configs[0]['environment'].get(k)!=configs[1]['environment'].get(k)}
envsame={k:v for k,v in configs[0]['environment'].items() if configs[1]['environment'].get(k)==v}
external=configs[0]['external_sources'];print('external type',type(external).__name__)
if isinstance(external,list):
 maps=[{x['path']:x for x in c['external_sources']} for c in configs]
else:maps=[c['external_sources'] for c in configs]
diffs={k:[m.get(k) for m in maps] for k in set(maps[0])|set(maps[1]) if (maps[0].get(k) or {}).get('sha256')!=(maps[1].get(k) or {}).get('sha256')}
result=dict(T5_comparison=rows,environment_differences=envdiff,environment_unchanged=envsame,external_source_count=[len(m) for m in maps],external_source_sha_differences=diffs,sampling_artifacts=[{k:c.get(k) for k in ['sampling_artifact','sampling_sha256']} for c in configs],external_sources=maps[1],agent_heard_audio=False)
(W/'822878-existing-comparison-initial.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps({k:v for k,v in result.items() if k!='external_sources'},ensure_ascii=False,indent=2))
