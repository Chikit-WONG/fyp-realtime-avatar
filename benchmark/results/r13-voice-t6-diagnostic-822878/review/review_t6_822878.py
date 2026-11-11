"""Independent forensic review of job 822878; no synthesis or hearing claims."""
from pathlib import Path
from decimal import Decimal
import array, base64, hashlib, json, math, re, struct, time, traceback, wave
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1';S=P/'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1'
R=P/'output'/H.name/'job-822878';D=R/'review';E=H/'export-recovery-20261111-0742'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def measure(p):
 raw=p.read_bytes();assert raw[:4]==b'RIFF' and raw[8:12]==b'WAVE' and struct.unpack('<I',raw[4:8])[0]+8==len(raw)
 with wave.open(str(p),'rb') as f:
  assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==48000 and f.getcomptype()=='NONE'
  frames=f.getnframes();pcm=f.readframes(frames);assert len(pcm)==frames*2 and f.readframes(1)==b''
 samples=array.array('h',pcm)
 return dict(sample_rate=48000,frames=frames,seconds=frames/48000,pcm_sha256=hashlib.sha256(pcm).hexdigest(),peak=max(abs(x) for x in samples)/32768,rms=math.sqrt(sum(x*x for x in samples)/len(samples))/32768,full_scale_samples=sum(x in (-32768,32767) for x in samples))
def main():
 D.mkdir(exist_ok=False)
 with (D/Path(__file__).name).open('xb') as f:f.write(Path(__file__).read_bytes())
 hist=read(S/'heartbeats/20261111-070113-r1/required-read.json');proof={}
 for n,row in hist['historical_files'].items():
  raw=(P/n).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256'];raw.decode('utf-8-sig')
  if n.endswith('.json'):json.loads(raw.decode('utf-8-sig'))
  proof[n]=dict(bytes=len(raw),sha256=row['sha256'])
 y=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261111-t6-submit-r1'
 for name in ('before-prompt.txt','after-prompt.txt'):
  raw=(y/name).read_bytes();raw.decode('utf8');proof[str(y/name)]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 for n,row in read(y/'raw-proof-manifest.json')['files'].items():
  raw=(y/row['archive']).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256']
  if n.endswith('.json'):json.loads(raw.decode('utf-8-sig'))
  else:raw.decode('utf-8-sig')
  proof[str(y/row['archive'])]=dict(bytes=len(raw),sha256=row['sha256'])
 save(D/'history-read-proof.json',dict(files=proof,historical_not_current=True,epoch=time.time()))
 receipt=read(R/'receipt-final.json');b=read(H/'job.json');assert receipt['binding']==b and b['job']=='822878'
 assert sha(R/'export-final.tar.gz')==receipt['sha256']
 for n,digest in receipt['files'].items():assert sha(R/n)==digest,n
 q=read(R/'qualification/cpu-validation-complete.json');assert q['passed'] and sha(R/'qualification/cpu-validation-complete.json')==b['qualification_sha256']
 frozen=read(H/'voice-source-manifest.json');assert frozen['payload_sha256']==b['payload_sha256'] and len(frozen['files'])==222
 assert (H/'voice-source-manifest.json').read_bytes()==(R/'qualification/voice-source-manifest.json').read_bytes()
 for n,digest in frozen['files'].items():assert sha(H/n)==digest,n
 assert (R/'submitted.sbatch').read_bytes()==(H/'payload/reference.sbatch').read_bytes()
 config=read(R/'state/tts-configuration.json');external=read(H/'payload/reference-external-sources.json');assert config['external_sources']==external and len(external)==31
 planpath=H/'payload/reference-plan.json';plan=read(planpath);phase=read(R/'state/references/phase.json');expected=plan['attempts'];results=read(R/'state/references/reference-results.json')
 assert len(expected)==len(results)==phase['request_count']==16
 assert plan['registration_allowed'] is False and plan['avatar_allowed'] is False and plan['no_audio_transforms'] and plan['no_automatic_retries']
 assert phase['binding']==b and phase['plan_sha256']==sha(planpath) and phase['tts_configuration_sha256']==sha(R/'state/tts-configuration.json')
 assert not phase['synthetic_fixture'] and not phase['registered'] and not phase['public_catalog_activated'] and not phase['gateway_started']
 assert phase['reference_inputs']==plan['references']
 references={}
 for direction,ref in plan['references'].items():
  original=P/ref['original_path'];frozenref=H/'payload'/ref['path'];assert sha(original)==sha(frozenref)==ref['sha256']
  references[direction]=dict(path=ref['original_path'],sha256=ref['sha256'],measurement=measure(original),transformed=False,registered=False)
 ready=read(R/'state/service-ready.json');launch=read(R/'state/job-launch.json');gpu=read(R/'state/gpu-identity.json');end=read(R/'state/controller-end-reason.json');reaped=read(R/'state/processes-reaped.json')
 recovery=read(E/'readback.json');terminal=recovery['terminal'];node=terminal['accounting'][6]
 assert terminal['binding']==b and terminal['accounting'][1]=='COMPLETED' and terminal['queue']==terminal['line_queue']==''
 for obj in [ready,launch,end,read(R/'state/reference-ready.json')]:assert obj['binding']==b
 assert ready['scope']==launch['scope'] and ready['scope']['scope_verified'] and ready['scope']['scheduler_fields']==dict(StepId=b['job']+'.batch',NodeList=node,Nodes='1',State='RUNNING')
 assert ready['health']['status']==200 and ready['health']['body']['data'][0]['root']=='/data/models/VoxCPM2'
 assert launch['job_fields']['JobId']==b['job'] and launch['job_fields']['NodeList']==node and launch['job_fields']['NumNodes']=='1'
 assert len(gpu['devices'])==1 and ready['gpu_uuid']==gpu['devices'][0]['uuid']==config['environment']['CUDA_VISIBLE_DEVICES']
 admission=[json.loads(line) for line in (R/'state/gpu-admission.jsonl').read_bytes().split(b'\n') if line]
 queries=[row for row in admission if row['event']=='compute_process_query'];assert len(queries)==1 and queries[0]['stdout']=='' and queries[0]['returncode']==0 and queries[0]['accepted']
 tts=read(R/'state/tts-link-runtime.json');assert tts['passed'] and tts['regular_project_inputs'] and len(tts['libraries'])==3 and tts['artifact_sha256']==config['sampling_sha256']
 assert all(row['is_file'] and not row['is_symlink'] for row in tts['paths']['project'])
 assert reaped['all_reaped'] and reaped['remaining_owned_processes']==[] and len(reaped['children'])==2 and all(row['exit']==0 for row in reaped['children'])
 assert end['error'] is None and end['reason']=='reference_generation_complete_awaiting_listening'
 raw=(R/'state/voxcpm-omni.log').read_bytes();lines=raw.split(b'\n');plain=[re.sub(r'\x1b\[[0-9;]*m','',line.decode('utf8','replace')) for line in lines]
 starts=[];ends=[];warnings=[];warmups=[];model_lines=[]
 for lf,text in enumerate(plain,1):
  row=dict(raw_LF=lf,text=text)
  if re.search(r'\bWARNING\b|\bERROR\b|\b(?:User|Future)Warning\b|Traceback|Exception',text):warnings.append(row)
  if re.search(r'Loading.*weight|Loading model|Model loading|CUDA|[Cc]ompil|[Ww]armup',text):model_lines.append(row)
  start=re.search(r'TTS speech request (\S+): model=',text)
  if start:
   row=dict(row,request_id=start[1]);(warmups if start[1]=='speech-warmup' else starts).append(row)
  finish=re.search(r'\[SpeechE2E\] request_id=(\S+) stream=false status=(\S+) total_ms=([\d.]+) response_bytes=(\d+)',text)
  if finish:ends.append(dict(row,request_id=finish[1],status=finish[2],total_ms=float(finish[3]),response_bytes=int(finish[4])))
 assert len(starts)==len(ends)==16 and len({row['request_id'] for row in starts})==16
 assert [row['request_id'] for row in starts]==[row['request_id'] for row in ends] and all(row['status']=='ok' for row in ends)
 assert all(st['raw_LF']<en['raw_LF'] and (i==15 or en['raw_LF']<starts[i+1]['raw_LF']) for i,(st,en) in enumerate(zip(starts,ends)))
 assert {row.name for row in (R/'state/references').iterdir() if row.is_dir()}=={row['id'] for row in expected}
 samples=[];joins=[];previous_end=0
 for i,(exp,result,start,finish) in enumerate(zip(expected,results,starts,ends)):
  base=R/'state/references'/exp['id'];request=read(base/'request.json');http=read(base/'http-receipt.json')
  assert result==read(base/'result.json') and result['attempt_id']==exp['id'] and result['attempt_index']==i
  assert all(result[key]==exp[key] for key in ('text_id','direction','mode'))
  assert result['target_text']==plan['sentences'][exp['text_id']] and result['seed']==exp['request']['seed'] and result['plan_sha256']==sha(planpath)
  actual=request['json'];wanted=dict(exp['request']);inline=None
  if exp['mode']=='reference':
   inline=base64.b64decode(actual['ref_audio'].split(',',1)[1],validate=True)
   assert actual['ref_audio'].startswith('data:audio/wav;base64,') and inline==(H/'payload'/plan['references'][exp['direction']]['path']).read_bytes()
   assert hashlib.sha256(inline).hexdigest()==result['inline_reference_sha256']==references[exp['direction']]['sha256']
   wanted['ref_audio']=actual['ref_audio'];assert actual['input']==plan['sentences'][exp['text_id']] and 'ref_text' not in actual
  else:
   assert result['inline_reference_sha256'] is None and 'ref_audio' not in actual and 'ref_text' not in actual
   assert actual['input']==plan['descriptions'][exp['direction']]+plan['sentences'][exp['text_id']]
  assert actual==wanted and request['binding']==b and request['url']=='http://127.0.0.1:18506/v1/audio/speech'
  serialized=json.dumps(actual,sort_keys=True,separators=(',',':'),ensure_ascii=True)
  assert hashlib.sha256(serialized.encode()).hexdigest()==result['request_sha256']
  assert http['start_epoch']==request['epoch'] and http['end_epoch']>=http['start_epoch']>=previous_end;previous_end=http['end_epoch']
  wav=base/'reference.wav';data=wav.read_bytes();assert data==(base/'response.bin').read_bytes()
  assert sha(wav)==result['sha256']==http['sha256']==http['retained_sha256'] and len(data)==http['bytes']==http['retained_bytes']==finish['response_bytes']
  assert result['generation_response_complete'] and http['complete'] and http['status']==200 and not http['synthetic_fixture'] and not result['synthetic_fixture']
  measured=measure(wav);assert measured==result['measurement']
  join=dict(attempt=exp['id'],index=i,client_start=http['start_epoch'],client_end=http['end_epoch'],request_sha256=result['request_sha256'],server_start=start,server_end=finish,response_bytes_compatible=True,scope='Fixed 16-slot serial plan, nonoverlapping client receipts and alternating original-LF server start/end order. HTTP did not echo server ID; response size is only a consistency check, not a unique join key.')
  joins.append(join)
  samples.append(dict(id=exp['id'],seed=exp['request']['seed'],text_id=exp['text_id'],direction=exp['direction'],mode=exp['mode'],text=plan['sentences'][exp['text_id']],original_wav=wav.relative_to(P).as_posix(),sha256=sha(wav),bytes=len(data),measurement=measured,inline_reference_sha256=result['inline_reference_sha256'],client_seconds=http['end_epoch']-http['start_epoch'],listened_by_agent=False,human_review=None,spoken_text_verified=False,naturalness_improved=None,voice_stability_improved=None))
 assert len({(row['text_id'],row['direction'],row['mode']) for row in samples})==16
 assert [x['request']['seed'] for x in expected]==[1001]*10+[1002]*2+[1003]*2+[1001]*2
 assert all(x['mode']=='reference' for x in expected)
 pairs=[]
 byid={x['id']:x for x in samples}
 for direction in ('S1','R5'):
  early=byid['full_early-'+direction];late=byid['full_late-'+direction]
  er=read(R/'state/references'/early['id']/'request.json')['json'];lr=read(R/'state/references'/late['id']/'request.json')['json']
  assert er==lr
  pairs.append(dict(direction=direction,early=early['id'],late=late['id'],request_bytes_equal=True,wav_bytes_equal=(P/early['original_wav']).read_bytes()==(P/late['original_wav']).read_bytes(),PCM_SHA_equal=early['measurement']['pcm_sha256']==late['measurement']['pcm_sha256'],early_sha256=early['sha256'],late_sha256=late['sha256']))
 prior=read(P/'output/r13-voice-multisentence-20261111-r1/job-822300/review/samples.json')
 cross=[]
 for direction in ('S1','R5'):
  old=next(x for x in prior['samples'] if x['id']=='T6-'+direction+'-reference');new=byid['full_early-'+direction]
  assert sha(P/old['original_wav'])==old['sha256']
  cross.append(dict(direction=direction,old_job='822300',old_id=old['id'],new_id=new['id'],old_sha256=old['sha256'],new_sha256=new['sha256'],WAV_bytes_equal=(P/old['original_wav']).read_bytes()==(P/new['original_wav']).read_bytes(),scope='Cross-job byte comparison only; actual user ratings belong to old 822300 samples, not an assistant hearing claim or proof of a backend cause.'))
 save(D/'early-late-repeat-proof.json',dict(binding=b,pairs=pairs,prior_T6_comparisons=cross,predeclared_repeats_not_retries=True,cause_or_hearing_inferred=False))
 groups={}
 for row in samples:groups.setdefault(row['sha256'],[]).append(row['id'])
 save(D/'samples.json',dict(binding=b,sentences=plan['sentences'],samples=samples,original_references=references,wav_sha_groups=groups,unique_wav_hashes=len(groups),all_original_outputs_retained=True,registered_voices=0,hearing_complete=False))
 save(D/'request-order-proof.json',dict(binding=b,plan_sha256=sha(planpath),strict_plan_count=16,design_requests=0,inline_reference_requests=16,no_ref_text=True,all_inline_original_bytes_checked=True,extra_diagnostic_attempts=0,server_warmup=warmups,warmup_scope='Original service startup warmup occurs before the 16-request diagnostic; not a 17th diagnostic request or a listening sample.',requests=joins))
 save(D/'runtime-log-proof.json',dict(source='state/voxcpm-omni.log',sha256=hashlib.sha256(raw).hexdigest(),raw_LF_count=len(lines),original_bytes_preserved=True,warnings_and_errors=warnings,model_compile_warmup_lines=model_lines,request_starts=starts,request_ends=ends,warmup=warmups))
 save(D/'runtime-binding-proof.json',dict(binding=b,export_files_sha_verified=len(receipt['files']),frozen_files_unchanged=len(frozen['files']),external_source_bindings=external,external_source_scope='31 actual installed source hashes are checked by the frozen runtime controller before service start and recorded in configuration; no invented standalone source-verification receipt.',model_scope=dict(receipt=read(R/'state/models.json'),meaning='95 paths/sizes and supplemental configuration SHA; not new full hashing of every weight'),scope=ready['scope'],gpu=gpu,compute_process_queries=queries,tts_regular_libraries=tts['libraries'],actual_sampling_path=tts['artifact'],actual_sampling_sha256=tts['artifact_sha256'],configuration_sha256=sha(R/'state/tts-configuration.json'),service_ready=ready,owned_cleanup=reaped,avatar_suites_applicable=False))
 budgetraw=recovery['budget'];settled=Decimal(budgetraw['settled_compute_cost']);reserved=Decimal(budgetraw['pending_reserved_cost'])
 budget=dict(settled_cny=str(settled),all_reserved_cny=str(reserved),commitment_cny=str(settled+reserved),compute_available_cny=budgetraw['available_compute_budget'],noncompute_buffer_cny=budgetraw['noncompute_buffer'],cap_cny=budgetraw['total_limit'])
 verdict=dict(binding=b,state='TECHNICAL_REVIEW_COMPLETE_T6_LISTENING_REQUIRED',technical_review_complete=True,review_complete=False,accepted=False,overall_r13_accepted=False,actual_generation_attempts=16,complete_http_wav_outputs=16,unique_wav_hashes=len(groups),design_requests=0,inline_reference_requests=16,full_scale_samples=sum(row['measurement']['full_scale_samples'] for row in samples),actual_heard_or_transcribed_text=None,listening_review_complete=False,audible_gender_verified=False,voice_naturalness_improved=None,voice_stability_improved=None,magnetic_opening_cause=None,registration_performed=False,public_voice_catalog_changed=False,full_avatar_tested=False,original_S1_R5_bytes_preserved=True,monitor_exit='After successful once-only settlement, the in-process exporter initial terminal query failed with SSH connection closed; cause unknown. Full monitor command absent and OS lock released; twelve originals SHA-archived. Fresh read-only evidence proved archive and receipt absent; performed only the first missing export, downloaded and verified all files. No repeated settlement, export or monitor restart.',monitor_recovery=E.relative_to(P).as_posix(),warnings='runtime-log-proof.json',warning_error_lines=len(warnings),budget=budget,limitations=['No agent audio input: byte/file/browser checks do not certify speech, buzzing, cutoff, voice identity or naturalness.','Eight paired phrase/order/seed conditions across S1/R5 references, with predeclared early/late repeats; no statistical prevalence, stable speaker identity or isolated causal claim.','Fixed reference and seed do not guarantee voice identity; complete original references can transfer original flaws. Existing 822300 design samples remain unrated, not regenerated.','Registered preview and full avatar p11/p12 remain untested and need actual voice approval plus fresh qualification/budget.'],next='Listen to full T6 early/late, separate schedule/closing, reversed sentence order, seed1002/1003 and T5 controls. Record electrical-noise-like texture by sample ID without assuming a cause; no final voice selection, registration or production change.',epoch=time.time())
 save(D/'verdict.json',verdict)
 save(D/'scope-and-failures.json',dict(actual_user_feedback=read(S/'user-feedback.json'),avatar_full_call_owned_tail_suites='Not applicable: this job ran only voice synthesis; no inheritance from old avatar tests.',frozen_import_failure_history_preserved=True,failed_synthesis_requests=0,monitor_export_precheck_failure_preserved=True,hearing_required=True,registration_approved=False,tooling_failures='See submission-handoff-failure-r1 and automation verification/read-only failures in the new deployment/history.'))
 save(D/'scoped-summary.json',dict(binding=b,technical_review_complete=True,review_complete=False,accepted=False,requests=16,design=0,reference=16,files_verified=len(receipt['files']),warnings=len(warnings),whole_r13_complete=False,budget=budget,all_audio_original=True,agent_heard=False,registration_performed=False,epoch=time.time()))
 print(json.dumps(dict(job=b['job'],files=len(receipt['files']),samples=len(samples),unique_wav_hashes=len(groups),seconds_range=[min(row['measurement']['seconds'] for row in samples),max(row['measurement']['seconds'] for row in samples)],new_audio_bytes=sum(row['bytes'] for row in samples),warning_lines=len(warnings),full_scale_samples=verdict['full_scale_samples'],sampling_sha256=tts['artifact_sha256'],budget=budget)))
if __name__=='__main__':
 try:main()
 except BaseException:
  if D.exists():save(D/'review-failure.json',dict(traceback=traceback.format_exc(),epoch=time.time()))
  raise
