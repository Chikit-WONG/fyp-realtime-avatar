"""Read immutable evidence; produce technical review and full raw listening samples."""
from pathlib import Path
import array, hashlib, json, math, re, shutil, struct, time, wave
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-audition-20261110-r2'
V=P/'deployment/r13-voice-selection-study-20261110-r1'
R=P/'output/r13-voice-audition-20261110-r2/job-819398'
D=R/'review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
 D.mkdir(exist_ok=False)
 receipt=read(R/'receipt-final.json');b=read(H/'job.json');assert receipt['binding']==b
 assert sha(R/'export-final.tar.gz')==receipt['sha256']
 for n,s in receipt['files'].items():assert sha(R/n)==s,n
 q=read(R/'qualification/cpu-validation-complete.json');assert q['passed'] and sha(R/'qualification/cpu-validation-complete.json')==b['qualification_sha256']
 source=read(H/'voice-source-manifest.json');assert source['payload_sha256']==b['payload_sha256']
 assert (H/'voice-source-manifest.json').read_bytes()==(R/'qualification/voice-source-manifest.json').read_bytes()
 for n,s in source['files'].items():assert sha(H/n)==s,n
 config=read(R/'state/tts-configuration.json');external=read(H/'payload/reference-external-sources.json');assert config['external_sources']==external and len(external)==29
 phase=read(R/'state/references/phase.json');assert phase['binding']==b and phase['tts_configuration_sha256']==sha(R/'state/tts-configuration.json')
 assert phase['synthetic_fixture'] is False and not phase['registered'] and not phase['public_catalog_activated'] and not phase['gateway_started']
 ready=read(R/'state/service-ready.json');launch=read(R/'state/job-launch.json');gpu=read(R/'state/gpu-identity.json');end=read(R/'state/controller-end-reason.json');reaped=read(R/'state/processes-reaped.json')
 for obj in [ready,launch,end,read(R/'state/reference-ready.json')]:assert obj['binding']==b
 assert ready['health']['status']==200 and ready['health']['body']['data'][0]['root']=='/data/models/VoxCPM2'
 assert ready['scope']==launch['scope'] and ready['scope']['scope_verified'] and ready['scope']['scheduler_fields']=={'StepId':'819398.batch','NodeList':'ACD1-23','Nodes':'1','State':'RUNNING'}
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
  if 'TTS speech request ' in l and 'speech-warmup' not in l:starts.append({'raw_LF':i,'request_id':re.search(r'TTS speech request (\S+): model=',l).group(1)})
  m=re.search(r'\[SpeechE2E\] request_id=(\S+) stream=false status=ok total_ms=([\d.]+) response_bytes=(\d+)',l)
  if m:spans.append({'raw_LF':i,'request_id':m[1],'total_ms':float(m[2]),'response_bytes':int(m[3])})
 assert len(spans)==len(starts)==6 and len({x['request_id'] for x in spans})==6
 assert [x['request_id'] for x in starts]==[x['request_id'] for x in spans]
 expected=read(V/'audition-probe-r1/reference-design-plan.json')['reference_requests'];results=read(R/'state/references/reference-results.json');assert len(expected)==len(results)==6
 samples=[]
 for i,(exp,res,st,sp) in enumerate(zip(expected,results,starts,spans)):
  name=f"{exp['profile_intent']}-{exp['request']['seed']}";base=R/'state/references'/name
  request=read(base/'request.json');http=read(base/'http-receipt.json');saved=read(base/'result.json')
  assert request['binding']==b and request['json']==exp['request'] and request['url']=='http://127.0.0.1:18506/v1/audio/speech'
  assert res==saved and res['profile_intent']==exp['profile_intent'] and res['seed']==exp['request']['seed']
  wav=base/'reference.wav';data=wav.read_bytes();response=(base/'response.bin').read_bytes()
  assert data==response and sha(wav)==res['sha256']==http['sha256']==http['retained_sha256']
  assert http['complete'] and http['status']==200 and not http['synthetic_fixture'] and http['bytes']==http['retained_bytes']==len(data)==sp['response_bytes']
  assert data[:4]==b'RIFF' and data[8:12]==b'WAVE' and struct.unpack('<I',data[4:8])[0]+8==len(data)
  with wave.open(str(wav),'rb') as f:
   assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==48000 and f.getcomptype()=='NONE'
   frames=f.getnframes();pcm=f.readframes(frames);assert f.readframes(1)==b'' and len(pcm)==frames*2
  a=array.array('h',pcm);peak=max(abs(x) for x in a)/32768;rms=math.sqrt(sum(x*x for x in a)/len(a))/32768
  measured={'sample_rate':48000,'frames':frames,'seconds':frames/48000,'pcm_sha256':hashlib.sha256(pcm).hexdigest(),'peak':peak,'rms':rms,'full_scale_samples':sum(x in (-32768,32767) for x in a)}
  assert measured['pcm_sha256']==res['measurement']['pcm_sha256'] and measured['frames']==res['measurement']['frames'] and abs(rms-res['measurement']['rms'])<1e-12
  samples.append({'id':f'S{i+1}','profile_intent':exp['profile_intent'],'seed':exp['request']['seed'],'original_wav':wav.relative_to(P).as_posix(),'sha256':sha(wav),'bytes':len(data),'measurement':measured,'request_original':(base/'request.json').relative_to(P).as_posix(),'client_seconds':http['end_epoch']-http['start_epoch'],'server':dict(start=st,end=sp,join_scope='strict six-request occurrence order plus unique response byte counts; HTTP receipt has no server request ID, no invented direct ID echo'),'spoken_text_verified':False,'audible_gender_verified':False,'naturalness_improved':None,'listened_by_agent':False,'human_review':None})
 assert len({x['sha256'] for x in samples})==6
 warnings_scope={'source':'state/voxcpm-omni.log','sha256':hashlib.sha256(raw).hexdigest(),'raw_LF_count':len(lines),'original_bytes_preserved':True,'warnings_and_errors':warnings,'note':'Startup config fallback errors, unknown environment/argument notices, eager and internal compile messages, thread warning and shutdown leaked semaphore retained. Successful service and six responses do not erase these.'}
 save(D/'runtime-log-proof.json',warnings_scope)
 save(D/'runtime-binding-proof.json',{'binding':b,'export_files_sha_verified':len(receipt['files']),'frozen_files_unchanged':len(source['files']),'external_source_bindings':external,'model_scope':read(R/'state/models.json'),'scope':ready['scope'],'gpu':gpu,'compute_process_queries':queries,'tts_regular_libraries':tts['libraries'],'actual_sampling_path':tts['artifact'],'actual_sampling_sha256':tts['artifact_sha256'],'configuration_sha256':sha(R/'state/tts-configuration.json'),'service_ready':ready,'owned_cleanup':reaped,'reference_only':True,'full_avatar_tests_applicable':False})
 save(D/'samples.json',{'binding':b,'text':read(H/'reference-execution-plan.json')['requests']['text'],'samples':samples,'all_original_outputs_retained':True,'sample_delivery_is_reference_preselection':True,'registered_five_sentence_auditions':0})
 verdict={'binding':b,'state':'TECHNICAL_REVIEW_COMPLETE_LISTENING_REQUIRED','technical_review_complete':True,'review_complete':False,'accepted':False,'overall_r13_accepted':False,'actual_generated_references':6,'HTTP_and_file_integrity_passed':True,'full_scale_samples':sum(s['measurement']['full_scale_samples'] for s in samples),'digital_full_scale_is_not_audible_pop_review':True,'actual_heard_or_transcribed_text':None,'listening_review_complete':False,'audible_gender_verified':False,'voice_naturalness_improved':None,'naturalness_blind_comparison':False,'original_voice_same_text_baseline_missing':True,'registration_performed':False,'public_voice_catalog_changed':False,'full_avatar_tested':False,'tools_limitation':'The native audio tool returned: audio content omitted because you do not support audio input. Do not fabricate listening, transcription, perceived gender, cutoff absence, or naturalness. User may listen to all six full originals before references are approved.','monitor_exit':'Local export child returned 3221225786; cause unknown. Monitor stopped after one successful settlement. Existing successful remote archive downloaded once and every member SHA verified; no repeat remote export/settlement/monitor restart.','warnings':'runtime-log-proof.json','budget':{'settled_cny':'402.330675','all_reserved_cny':'39.600000','commitment_cny':'441.930675','compute_available_cny':'8.069325','noncompute_buffer_cny':'50.000000','cap_cny':'500.000000'},'next':'Obtain real listening feedback on the complete raw references. Only accepted references enter a new independently qualified original authenticated registration/ready and five same-text audition comparison. User chooses before complete p11/p12 avatar action interruption/recovery with the requested hands-in-front reference image.','epoch':time.time()}
 save(D/'verdict.json',verdict)
 image_path=P/'deployment/liveact-g-continuity-20261024-r6b/assets/references/official_neutral.png';catalog=read(image_path.parent/'catalog.json');entry=next(x for x in catalog['references'] if x['id']=='official_neutral');assert sha(image_path)==entry['sha256']
 prov=read(image_path.parent/'provenance.json');prov=next(x for x in prov['references'] if x['id']=='official_neutral');assert sha(Path(prov['original_path']))==entry['sha256']
 image_request={'user_request':'之后可不可以换一个reference image，用之前那个双手放在身前的那个女的？demo之后我想就用更像真人的声音以及那个双手放在身前的那个女的作为reference image','requested_at_epoch':time.time(),'resolved_reference_id':'official_neutral','path':image_path.relative_to(P).as_posix(),'sha256':entry['sha256'],'bytes':image_path.stat().st_size,'dimensions':[1024,1536],'visual_inspection':'Original view_image inspected: front-facing woman in black dress, both hands visible in front near waist, dusk city background. Existing meeting-demo provenance explicitly maps the prior hands-in-front demo to official_neutral.','prior_demo_provenance':'output/meeting-demo-selected-20261028-r1/provenance-and-verification.json','source_provenance':prov,'status':'REQUEST_RECORDED_ORIGINAL_BYTES_RESOLVED_NEXT_INDEPENDENT_AVATAR_CANDIDATE','production_changed':False,'frozen_payload_changed':False,'existing_delivered_demo_replaced':False,'voice_preference':'Both male and female options, listen before selecting a more natural voice.','required_next_demo':'New complete ongoing p11/p12 old answer/action interruption, old task stop, complete new answer, recovery and natural tail; both sides of speech, original speed, all waits and failures. New image/voice is not itself proof of improvement.'}
 save(V/'reference-image-request-20261110.json',image_request)
 save(D/'reference-image-request.json',image_request)
 shutil.copyfile(__file__,D/'review_reference_819398.py')
 print(json.dumps({'state':verdict['state'],'files':len(receipt['files']),'raw_samples':len(samples),'full_scale_samples':verdict['full_scale_samples'],'warnings':len(warnings),'image_sha256':entry['sha256']}))
if __name__=='__main__':main()
