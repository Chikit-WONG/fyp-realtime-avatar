"""Independent result review: immutable 819892 evidence; no generated-audio listening claims."""
from pathlib import Path
from decimal import Decimal
import array, hashlib, json, math, re, shutil, struct, time, wave
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-refinement-20261110-r1';V=P/'deployment/r13-voice-selection-study-20261110-r1'
R=P/'output'/H.name/'job-819892';D=R/'review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def measure(p):
 data=p.read_bytes();assert data[:4]==b'RIFF' and data[8:12]==b'WAVE' and struct.unpack('<I',data[4:8])[0]+8==len(data)
 with wave.open(str(p),'rb') as f:
  assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==48000 and f.getcomptype()=='NONE'
  frames=f.getnframes();pcm=f.readframes(frames);assert f.readframes(1)==b'' and len(pcm)==frames*2
 a=array.array('h',pcm)
 return {'sample_rate':48000,'frames':frames,'seconds':frames/48000,'pcm_sha256':hashlib.sha256(pcm).hexdigest(),'peak':max(abs(x) for x in a)/32768,'rms':math.sqrt(sum(x*x for x in a)/len(a))/32768,'full_scale_samples':sum(x in (-32768,32767) for x in a)}
def historical_read():
 prior=read(H/'historical-read.json');olds={}
 for row in prior:
  olds[row['path'].replace('\\','/')]=row['sha256']
  for f in row['raw_files']: olds[f['path'].replace('\\','/')]=f['sha256']
 dirs=[P/row['path'].replace('\\','/') for row in prior]
 extra=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261110-voice-refinement-submit-r1/before-prompt.txt'
 if extra not in dirs:dirs.append(extra)
 assert len(dirs)==15
 rows=[];new=[];prompts=[]
 for prompt in dirs:
  raw=prompt.read_bytes();text=raw.decode('utf-8-sig');prompts.append(text)
  for f in sorted(prompt.parent.rglob('*')):
   if not f.is_file():continue
   raw=f.read_bytes();rel=f.relative_to(P).as_posix();digest=hashlib.sha256(raw).hexdigest()
   if rel in olds:assert digest==olds[rel],rel
   obj=None
   if f.suffix=='.json':obj=json.loads(raw.decode('utf-8-sig'))
   elif f.suffix in ('.txt','.toml','.md','.log','.py','.ps1','.jsonl'):raw.decode('utf-8-sig')
   row={'path':rel,'sha256':digest,'bytes':len(raw),'matches_prior_full_read':rel in olds,'json_parsed':obj is not None};rows.append(row)
   if rel not in olds:new.append(row)
 # Full decoded prompts retained once with order, original bytes remain in history.
 (D/'all-history-prompts-read.txt').write_text('\n\n'.join(prompts),'utf8')
 save(D/'history-read-proof.json',{'directories':15,'files':rows,'new_files':new,'historical_only':True,'current_state_source':'terminal/settlement/export/current process evidence; old RUNNING is not current'})
 return len(rows),len(new)
def main():
 D.mkdir(exist_ok=False)
 history=historical_read()
 receipt=read(R/'receipt-final.json');b=read(H/'job.json');assert receipt['binding']==b and b['job']=='819892'
 assert sha(R/'export-final.tar.gz')==receipt['sha256']
 for n,s in receipt['files'].items():assert sha(R/n)==s,n
 q=read(R/'qualification/cpu-validation-complete.json');assert q['passed'] and sha(R/'qualification/cpu-validation-complete.json')==b['qualification_sha256']
 source=read(H/'voice-source-manifest.json');assert source['payload_sha256']==b['payload_sha256']
 assert (H/'voice-source-manifest.json').read_bytes()==(R/'qualification/voice-source-manifest.json').read_bytes()
 for n,s in source['files'].items():assert sha(H/n)==s,n
 assert (R/'submitted.sbatch').read_bytes()==(H/'payload/reference.sbatch').read_bytes()
 config=read(R/'state/tts-configuration.json');external=read(H/'payload/reference-external-sources.json');assert config['external_sources']==external and len(external)==29
 plan_path=H/'payload/reference-plan.json';plan=read(plan_path);phase=read(R/'state/references/phase.json')
 assert phase['binding']==b and phase['tts_configuration_sha256']==sha(R/'state/tts-configuration.json') and phase['plan_sha256']==sha(plan_path)
 assert phase['synthetic_fixture'] is False and not phase['registered'] and not phase['public_catalog_activated'] and not phase['gateway_started']
 assert plan['registration_allowed'] is False and plan['avatar_allowed'] is False and plan['no_audio_transforms']
 ready=read(R/'state/service-ready.json');launch=read(R/'state/job-launch.json');gpu=read(R/'state/gpu-identity.json');end=read(R/'state/controller-end-reason.json');reaped=read(R/'state/processes-reaped.json')
 terminal=read(H/'export-recovery-20261110-1504/readback.json')['terminal'];node=terminal['accounting'][6]
 assert terminal['binding']==b and terminal['accounting'][1]=='COMPLETED' and terminal['queue']==terminal['line_queue']==''
 for obj in [ready,launch,end,read(R/'state/reference-ready.json')]:assert obj['binding']==b
 assert ready['health']['status']==200 and ready['health']['body']['data'][0]['root']=='/data/models/VoxCPM2'
 assert ready['scope']==launch['scope'] and ready['scope']['scope_verified'] and ready['scope']['scheduler_fields']=={'StepId':b['job']+'.batch','NodeList':node,'Nodes':'1','State':'RUNNING'}
 assert launch['job_fields']['JobId']==b['job'] and launch['job_fields']['NodeList']==node and launch['job_fields']['NumNodes']=='1'
 assert len(gpu['devices'])==1 and ready['gpu_uuid']==gpu['devices'][0]['uuid']==config['environment']['CUDA_VISIBLE_DEVICES']
 admission=[json.loads(x) for x in (R/'state/gpu-admission.jsonl').read_bytes().split(b'\n') if x]
 queries=[x for x in admission if x['event']=='compute_process_query'];assert len(queries)==1 and queries[0]['stdout']=='' and queries[0]['returncode']==0 and queries[0]['accepted']
 tts=read(R/'state/tts-link-runtime.json');assert tts['passed'] and tts['regular_project_inputs'] and len(tts['libraries'])==3 and tts['artifact_sha256']==config['sampling_sha256']
 assert all(x['is_file'] and not x['is_symlink'] for x in tts['paths']['project'])
 assert end['error'] is None and end['reason']=='reference_generation_complete_awaiting_listening' and reaped['all_reaped'] and reaped['remaining_owned_processes']==[]
 assert len(reaped['children'])==2 and all(x['exit']==0 for x in reaped['children'])
 raw=(R/'state/voxcpm-omni.log').read_bytes();lines=raw.split(b'\n');plain=[re.sub(r'\x1b\[[0-9;]*m','',x.decode('utf8','replace')) for x in lines]
 spans=[];warnings=[];starts=[]
 for i,l in enumerate(plain,1):
  if re.search(r'\bWARNING\b|\bERROR\b|\b(?:User|Future)Warning\b|Traceback|Exception',l):warnings.append({'raw_LF':i,'text':l})
  if 'TTS speech request ' in l and 'speech-warmup' not in l:starts.append({'raw_LF':i,'request_id':re.search(r'TTS speech request (\S+): model=',l).group(1),'text':l})
  m=re.search(r'\[SpeechE2E\] request_id=(\S+) stream=false status=ok total_ms=([\d.]+) response_bytes=(\d+)',l)
  if m:spans.append({'raw_LF':i,'request_id':m[1],'total_ms':float(m[2]),'response_bytes':int(m[3]),'text':l})
 assert len(spans)==len(starts)==6 and len({x['request_id'] for x in spans})==6
 assert [x['request_id'] for x in starts]==[x['request_id'] for x in spans]
 for i,(st,sp) in enumerate(zip(starts,spans)):
  assert st['raw_LF']<sp['raw_LF'] and (i==5 or sp['raw_LF']<starts[i+1]['raw_LF'])
 expected=plan['attempts'];results=read(R/'state/references/reference-results.json');assert len(expected)==len(results)==6
 assert {x.name for x in (R/'state/references').iterdir() if x.is_dir()}=={x['id'] for x in expected}
 samples=[];prior_end=0
 for i,(exp,res,st,sp) in enumerate(zip(expected,results,starts,spans)):
  base=R/'state/references'/exp['id'];request=read(base/'request.json');http=read(base/'http-receipt.json');saved=read(base/'result.json')
  assert request['binding']==b and request['json']==exp['request'] and request['url']=='http://127.0.0.1:18506/v1/audio/speech'
  assert res==saved and res['attempt_id']==exp['id'] and res['attempt_index']==i and res['seed']==exp['request']['seed'] and res['plan_sha256']==sha(plan_path)
  serialized=json.dumps(exp['request'],sort_keys=True,separators=(',',':'),ensure_ascii=True)
  assert res['request_sha256']==hashlib.sha256(serialized.encode()).hexdigest()
  assert http['start_epoch']==request['epoch'] and http['end_epoch']>=http['start_epoch']>=prior_end;prior_end=http['end_epoch']
  wav=base/'reference.wav';data=wav.read_bytes();assert data==(base/'response.bin').read_bytes() and sha(wav)==res['sha256']==http['sha256']==http['retained_sha256']
  assert http['complete'] and http['status']==200 and not http['synthetic_fixture'] and http['bytes']==http['retained_bytes']==len(data)==sp['response_bytes']
  measured=measure(wav);assert measured==res['measurement']
  samples.append({'id':f'R{i+1}','attempt':exp['id'],'profile_intent':'female','seed':exp['request']['seed'],'original_wav':wav.relative_to(P).as_posix(),'sha256':sha(wav),'bytes':len(data),'measurement':measured,'request_original':(base/'request.json').relative_to(P).as_posix(),'client_seconds':http['end_epoch']-http['start_epoch'],'client_start_epoch':http['start_epoch'],'client_end_epoch':http['end_epoch'],'server':dict(start=st,end=sp,join_scope='Strict six-attempt plan order, nonoverlapping client receipt times and alternating raw server start/end occurrence order; response byte counts are consistency checks only, NOT unique keys. HTTP does not echo server request ID. No invented ID echo.'),'spoken_text_verified':False,'audible_gender_verified':False,'naturalness_improved':None,'voice_stability_improved':None,'listened_by_agent':False,'human_review':None})
 old=P/'output/r13-voice-audition-20261110-r2/job-819398/review/S1.wav';assert sha(old)==plan['old_S1_sha256']==phase['old_S1_sha256']
 groups={}
 for s in samples:groups.setdefault(s['sha256'],[]).append(s['id'])
 assert samples[0]['sha256']==samples[1]['sha256'] and len(groups)==5
 save(D/'runtime-log-proof.json',{'source':'state/voxcpm-omni.log','sha256':hashlib.sha256(raw).hexdigest(),'raw_LF_count':len(lines),'original_bytes_preserved':True,'warnings_and_errors':warnings,'request_starts':starts,'request_ends':spans,'note':'All startup fallback errors and warnings, model compilation notices and exit semaphore warning retained; successful requests do not imply no warnings.'})
 save(D/'runtime-binding-proof.json',{'binding':b,'export_files_sha_verified':len(receipt['files']),'frozen_files_unchanged':len(source['files']),'external_source_bindings':external,'model_scope':{'receipt':read(R/'state/models.json'),'meaning':'95 paths/sizes plus supplemental configuration SHA; not a new full byte hash of all weights'},'scope':ready['scope'],'gpu':gpu,'compute_process_queries':queries,'tts_regular_libraries':tts['libraries'],'actual_sampling_path':tts['artifact'],'actual_sampling_sha256':tts['artifact_sha256'],'configuration_sha256':sha(R/'state/tts-configuration.json'),'service_ready':ready,'owned_cleanup':reaped,'reference_only':True,'full_avatar_tests_applicable':False})
 text=expected[0]['request']['input'].split(')',1)[1];assert all(x['request']['input'].split(')',1)[1]==text for x in expected)
 save(D/'samples.json',{'binding':b,'text':text,'samples':samples,'old_S1':{'path':old.relative_to(P).as_posix(),'sha256':sha(old),'measurement':measure(old)},'wav_sha_groups':groups,'unique_wav_hashes':len(groups),'all_original_outputs_retained':True,'sample_delivery_is_reference_preselection':True,'registered_five_sentence_auditions':0})
 fresh=read(H/'export-recovery-20261110-1504/readback.json')['budget'];settled=Decimal(fresh['settled_compute_cost']);reserved=Decimal(fresh['pending_reserved_cost'])
 budget={'settled_cny':str(settled),'all_reserved_cny':str(reserved),'commitment_cny':str(settled+reserved),'compute_available_cny':fresh['available_compute_budget'],'noncompute_buffer_cny':fresh['noncompute_buffer'],'cap_cny':fresh['total_limit']}
 save(D/'same-description-repeat-proof.json',{'first':samples[0],'repeat':samples[1],'identical_full_WAV_bytes':True,'identical_PCM_bytes':True,'old_S1_same_wav':sha(old)==samples[0]['sha256'],'old_S1_same_pcm':measure(old)['pcm_sha256']==samples[0]['measurement']['pcm_sha256'],'scope':'First and later planned response durations differ but bytes are identical; this is no proof of heard buzzing, improvement, voice identity, or a warmup causal effect. Cross-job old S1 difference is not a controlled warmup experiment.'})
 verdict={'binding':b,'state':'TECHNICAL_REVIEW_COMPLETE_S1_COMPARISON_LISTENING_REQUIRED','technical_review_complete':True,'review_complete':False,'accepted':False,'overall_r13_accepted':False,'actual_generated_references':6,'unique_wav_hashes':len(groups),'HTTP_and_file_integrity_passed':True,'full_scale_samples':sum(s['measurement']['full_scale_samples'] for s in samples),'digital_full_scale_is_not_audible_pop_or_buzz_review':True,'actual_heard_or_transcribed_text':None,'listening_review_complete':False,'audible_gender_verified':False,'voice_naturalness_improved':None,'voice_stability_improved':None,'naturalness_blind_comparison':False,'old_S1_baseline_preserved':True,'registration_performed':False,'public_voice_catalog_changed':False,'full_avatar_tested':False,'tools_limitation':'Audio input is unsupported in this chat, evidenced by the previous native tool receipt. Agent has not heard these samples; muted browser decoding is not listening, transcription, gender or cutoff review.','monitor_exit':'Local export child returned 3221225786; cause unknown. Both remote archive and receipt were absent at recovery readback. Preserved 12 original monitor/failure files and initial failed assumption; completed only the missing first export. No settlement repeat or monitor restart.','warnings':'runtime-log-proof.json','budget':budget,'next':'User compares complete R1-R6 with original S1 for everyday delivery and the opening instability/buzzy texture, plus content/cutoff/description errors. Only an approved reference proceeds to independently qualified authenticated registration/ready and five same-text auditions; no new GPU or registration based on filename, seed or date. Full p11/p12 then uses the requested hands-in-front woman and an approved natural female voice.','epoch':time.time()}
 save(D/'verdict.json',verdict)
 image_request=read(V/'reference-image-request-20261110.json');assert sha(P/image_request['path'])==image_request['sha256'];save(D/'reference-image-request.json',image_request)
 save(D/'scope-and-failures.json',{'visual_full_call_avatar_suites':'Not applicable to this voice-reference-only job; no renderer/gateway/avatar ran. No old full-call/owned/tail acceptance inherited.','read_probe_failure':'Initial exploratory read of state/references/attempts.jsonl failed: file does not exist. Actual immutable per-attempt request/http/result files and reference-results.json used; no fabricated missing manifest.','review_complete':False,'user_feedback_prior':read(V/'s1-feedback-study-20261110-r1/user-feedback.json'),'no_audio_edits':True,'failure_recovery':'deployment/r13-voice-refinement-20261110-r1/export-recovery-20261110-1504'})
 shutil.copyfile(__file__,D/Path(__file__).name)
 print(json.dumps({'state':verdict['state'],'files':len(receipt['files']),'attempts':len(samples),'unique_wav_hashes':len(groups),'full_scale_samples':verdict['full_scale_samples'],'warnings':len(warnings),'sampling_sha256':tts['artifact_sha256'],'budget':budget,'history_files_new':history}))
if __name__=='__main__':main()
