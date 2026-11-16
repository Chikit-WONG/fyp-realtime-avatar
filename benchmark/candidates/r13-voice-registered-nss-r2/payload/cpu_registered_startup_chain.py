"""Original gateway/client/proxy/VoiceStore chain, fake upstream model, CPU only.

Real original S1/R5 are converted and stored in isolated fixture directories.
All synthesized PCM is an explicit fixed synthetic tone, never a voice result.
This is a fresh current-client partial/empty integration probe, not complete deployment qualification. The two independent good/fault modes are predeclared for this new root; old results are not inherited.
"""
from pathlib import Path
import email.parser,email.policy,hashlib,http.server,io,json,math,os,signal,socket,struct,subprocess,sys,threading,time,wave
ROOT=Path('/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2')
OLD=Path('/data/user/ckwong627/workdir/fyp-dh-engine-upstream-20261025-r1')
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(ROOT/'payload'));sys.path.insert(0,'/app')
import httpx,torch
assert not torch.cuda.is_initialized()
import dual_reference_adapter as a,registered_trial_client as client,prepare_trial_inputs

STATE=Path('/state')
mode=os.environ['R13_CPU_MODE'];job=os.environ['R13_CPU_FIXTURE_JOB'];assert (mode,job) in (('good','999925'),('faults','999924'))
binding=dict(job=job,reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256='3'*64)
state=ROOT/'state'/job
assert state.is_dir() and state.resolve()==state
auth=(ROOT/'payload/trial-authorization.json').read_bytes();source=(ROOT/'payload/user-message-source.json').read_bytes()
originals={ref:(ROOT/'payload/originals'/f'{ref}.wav').read_bytes() for ref in a.REFS}
ffmpeg=(OLD/'conda/media-tools-v2/bin/ffmpeg').resolve(strict=True)
conversion=prepare_trial_inputs.prepare(ROOT,'state/'+job+'/registration-inputs',ffmpeg,auth,source,originals)
converted={ref:(state/'registration-inputs'/(ref+'-16k.wav')).read_bytes() for ref in a.REFS}
(state/'upstream-fixture').mkdir()
MOCK={'voices':set(),'registrations':[],'requests':[]}

def send(handler,code,body,content_type='application/json',partial=False):
    handler.send_response(code);handler.send_header('Content-Type',content_type);handler.send_header('Content-Length',str(len(body)));handler.end_headers()
    handler.wfile.write(body[:20000] if partial else body);handler.wfile.flush()
    if partial:
        handler.close_connection=True;handler.connection.shutdown(socket.SHUT_RDWR);handler.connection.close()

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path=='/v1/audio/voices':send(self,200,json.dumps({'voices':sorted(MOCK['voices'])}).encode())
        else:send(self,404,b'{}')
    def do_POST(self):
        raw=self.rfile.read(int(self.headers['Content-Length']))
        if self.path=='/v1/audio/voices':
            msg=email.parser.BytesParser(policy=email.policy.default).parsebytes(
                b'Content-Type: '+self.headers['Content-Type'].encode()+b'\r\nMIME-Version: 1.0\r\n\r\n'+raw)
            fields={p.get_param('name',header='content-disposition'):p.get_payload(decode=True) for p in msg.iter_parts()}
            name=fields['name'].decode();assert set(fields)=={'name','consent','speaker_description','audio_sample'}
            assert fields['consent']
            audio=fields['audio_sample'];(state/'upstream-fixture'/(name+'.wav')).write_bytes(audio)
            MOCK['voices'].add(name);MOCK['registrations'].append(dict(name=name,sha256=a.sha(audio),bytes=len(audio),ref_text_omitted=True))
            send(self,200,json.dumps({'name':name}).encode());return
        assert self.path=='/v1/audio/speech'
        request=json.loads(raw)
        assert set(request)=={'model','input','voice','response_format','stream','stream_format'}
        assert request['input'] in a.TEXTS and request['voice'] in MOCK['voices']
        assert request['model']=='voxcpm2' and request['response_format']=='pcm' and request['stream'] is True and request['stream_format']=='audio'
        MOCK['requests'].append(request)
        # A synthetic tone is used only as an explicit upstream model fixture.
        pcm=b''.join(struct.pack('<h',int(2600*math.sin(i*2*math.pi*220/48000))) for i in range(96000))
        send(self,200,b'' if mode=='faults' and len(MOCK['requests'])==2 else pcm,'application/octet-stream',partial=mode=='faults' and len(MOCK['requests'])==1)

server=http.server.ThreadingHTTPServer(('127.0.0.1',18506),Handler)
server.daemon_threads=False
thread=threading.Thread(target=server.serve_forever);thread.start()
children=[];handles=[];result=None;errors=[]
def interrupted(sig,frame):raise RuntimeError('owned CPU chain interrupted')
signal.signal(signal.SIGTERM,interrupted)
def launch(name,args):
    f=(state/(name+'.log')).open('xb');handles.append(f)
    p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ))
    children.append((name,p));return p
def ready(url,processes):
    deadline=time.monotonic()+70
    with httpx.Client(trust_env=False) as c:
        while time.monotonic()<deadline:
            assert all(p.poll() is None for p in processes),'owned CPU service exited; retain raw logs'
            try:
                r=c.get(url,timeout=2)
                if r.status_code==200:return r.json()
            except httpx.HTTPError:pass
            time.sleep(.1)
    raise TimeoutError('CPU service ready deadline')
try:
    proxy=launch('voxcpm-proxy',[str(OLD/'conda/voxcpm-omni/bin/python'),'-B','/app/scripts/voxcpm_omni_proxy.py',
        '--host','127.0.0.1','--port','18505','--engine-url','http://127.0.0.1:18506',
        '--voices-dir',str(state/'voice-cache'),'--reference-wav','/data/models/chatterbox-20260921/reference/reference_female_50_60_clean.wav',
        '--speaker-id','spk_bcec238c7c9543fe','--sample-rate','24000','--no-prewarm'])
    info=ready('http://127.0.0.1:18505/info',[proxy])
    wrapper=ROOT/'payload/cpu_registered_gateway_server.py'
    gateway=launch('registered-gateway',[sys.executable,'-I','-B',str(wrapper)])
    health=ready('http://127.0.0.1:18507/health',[proxy,gateway])
    assert health['builtin_speaker']=='spk_bcec238c7c9543fe'
    assert health['tts_empty_retries']==0 and health['tts_guard_enabled'] is True and health['tts_trim_leading_ms']==0
    checks=[]
    with httpx.Client(trust_env=False) as test:
        for headers,label in (({},'missing_auth'),({'Authorization':'Bearer wrong'},'wrong_auth')):
            r=test.post('http://127.0.0.1:18507/internal/voices/'+a.voice_id('S1',binding),
                data={'name':'rejected','lang':'zh','prompt_text':a.TEXTS[0]},files={'audio':('ref.wav',converted['S1'],'audio/wav')},headers=headers,timeout=5)
            assert r.status_code==401;checks.append(dict(case=label,status=r.status_code))
        assert len(MOCK['registrations'])==1 # only original builtin, no unauthorized trial clone
        r=test.get('http://127.0.0.1:18507/api/voices',timeout=5);assert r.status_code==404
        checks.append(dict(case='public_catalog_route_not_exposed',status=r.status_code))
    c=client.RegisteredTrial(root=ROOT,output='state/'+job+'/registered-auditions',
        gateway_url='http://127.0.0.1:18507',omni_url='http://127.0.0.1:18506',token=os.environ['DH_INTERNAL_API_KEY'],
        assets='state/'+job+'/assets',voice_cache='state/'+job+'/voice-cache',proxy_log='state/'+job+'/voxcpm-proxy.log',configuration_sha256='a'*64,
        binding=binding,deadline_epoch=time.time()+240,auth_raw=auth,source_raw=source,originals=originals,
        converted=converted,conversion_proofs=conversion,synthetic_fixture=True)
    try:trial=c.run(a.plan(binding),info['default_spk'])
    finally:c.close()
    assert all(r['registered_via_unchanged_authenticated_route'] for r in trial['registrations'])
    assert len(MOCK['requests'])==15 and len(MOCK['registrations'])==3
    if mode=='faults':
        assert not trial['passed'] and not trial['previews'][0]['synthesis_complete'] and not trial['previews'][1]['synthesis_complete']
        assert all(r['synthesis_complete'] for r in trial['previews'][2:])
    else:assert trial['passed'] and all(r['synthesis_complete'] for r in trial['previews'])
    startup=json.loads((state/'gateway-main-startup.json').read_bytes())
    assert startup['actual_main_executed'] and startup['scheduler_source_and_qualification_are_explicit_fixtures']
    assert [x['kind'] for x in startup['events'] if 'query' in x['kind']]==['job_query_fixture','batch_query_fixture']
    references=[]
    for reg in trial['registrations']:
        ref=reg['reference'];speaker=reg['speaker']
        asset=(state/'assets'/(reg['voice_id']+'.wav')).read_bytes()
        stored=(state/'voice-cache'/speaker/'reference.wav').read_bytes()
        upstream=(state/'upstream-fixture'/(speaker+'.wav')).read_bytes()
        assert asset==converted[ref] and stored==upstream
        initial=a.wav(originals[ref],rate=48000);middle=a.wav(asset,rate=16000);last=a.wav(stored,rate=24000)
        assert last['frames']*2==initial['frames'] and middle['frames']*3==initial['frames']
        assert reg['proxy_reference']['wav_sha256']==a.sha(stored)
        meta=json.loads((state/'voice-cache'/speaker/'metadata.json').read_bytes())
        assert meta['prompt_text']=='' and meta['id']==speaker
        references.append(dict(reference=ref,original=initial,registration_input=middle,proxy_stored=last,
            upstream_exact_proxy_wav=True,full_duration=True,backend_prompt_text_omitted=True,quality_accepted=False))
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,mode=mode,actual_gateway_main_fixture=startup,trial_expected_success=mode=='good',expected_failed_preview_indices=[0,1] if mode=='faults' else [],remaining_previews_complete=13 if mode=='faults' else 15,trial_passed=trial['passed'],checks=checks,
        gateway_registration_POSTs=2,gateway_preview_POSTs=15,gateway_unauthenticated_POSTs=2,public_catalog_GETs=1,gateway_audited_requests=20,health_polling_separate=True,upstream_fixture_synthesis_requests=len(MOCK['requests']),
        reference_chain=references,actual_model=False,synthetic_PCM=True,normal_conversion_real=True,
        original_authenticated_routes=True,original_CosyVoiceClient=True,original_proxy=True,original_VoiceStore=True,
        full_qualification=False,actual_live_voice_registration=False,actual_new_voice_samples=0,GPU_used=False,
        source=health['source'],proxy_info=info,model_fixture=MOCK.copy(),gateway_retry_configuration={k:health[k] for k in ('tts_empty_retries','tts_guard_enabled','tts_trim_leading_ms')})
except Exception as exc:
    errors.append(dict(type=type(exc).__name__,detail=str(exc)))
    raise
finally:
    children_result=[]
    for name,p in reversed(children):
        if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        try:code=p.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait(timeout=5)
        children_result.append(dict(role=name,pid=p.pid,exit=code,reaped=True))
    server.shutdown();server.server_close();thread.join(10)
    for f in handles:f.close()
    MOCK['voices']=sorted(MOCK['voices'])
    if result is None:result=dict(passed=False,mode=mode,errors=errors,actual_model=False,GPU_used=False,full_qualification=False,model_fixture=MOCK)
    else:result['model_fixture']=MOCK
    result.update(children=children_result,fixture_server_thread_exited=not thread.is_alive(),epoch=time.time())
    (state/'cpu-chain-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('reference_chain','model_fixture','source')}))
