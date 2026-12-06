"""Original-speed, both-direction captures of five scenarios for each reviewed voice.

CPU runs replace the model transport explicitly. Full runs use actual public
signaling, original microphone fixtures, worker plan observations and raw stamps.
"""
from __future__ import annotations
import argparse,base64,hashlib,http.server,json,os,re,statistics,subprocess,threading,time,urllib.parse,urllib.request,zlib
from pathlib import Path
import reference_contract as c
import demo_assets
import posture_study
import feedback_study
import comparison_capture
from browser_ports import http_server,browser_port

P=Path(__file__).resolve().parent
CASES=(('direct_qa','直接问答','p02',None,False),
       ('interrupt_qa','旧声进行时打断','p10','p03',False),
       ('follow_action','完整动作遵循','p11',None,True),
       ('stop_action','动作中停止','p11','p13',True),
       ('interrupt_action_then_qa','动作中打断后新问答','p11','p12',True))
HAIR_CASE=('hair_release','轻碰头发再放手','p14',None,True)
FIXTURES=json.loads((P/'fixtures.json').read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fetch(url):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=4) as r:
        raw=r.read(2**20+1);assert r.status==200 and len(raw)<=2**20
        return json.loads(raw)

def verify_fixtures():
    import wave
    for row in FIXTURES:
        p=P/'fixtures'/row['path'];assert sha(p)==row['sha256']
        with wave.open(str(p),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,row['sample_rate'],row['sample_count'])
    assert len(FIXTURES)==11 and {r['id'] for r in FIXTURES}=={'p01','p02','p03','p10','p11','p12','p13','p14','p15','p16','p17'}
    nod=next(r for r in FIXTURES if r['id']=='p15')
    assert nod['text']=='请点点头，然后说一句你好。' and nod['original_samples_preserved']
    assert nod['sample_count']-nod['last_speech_sample']>=16000
    for prompt_id,expected in [('p16','等一下。'),('p17','等一下。把手放下来，停止说话。')]:
        entry=next(r for r in FIXTURES if r['id']==prompt_id)
        assert entry['text']==expected and entry['markers_review_only'] and entry['original_samples_preserved']
        assert entry['sample_count']-entry['last_speech_sample']>=16000
    hair=next(r for r in FIXTURES if r['id']=='p14')
    assert hair['text']=='请用手轻轻碰一下耳边的头发，然后把手放回身前。'
    assert hair['sample_rate']==16000 and hair['original_samples_preserved']
    assert hair['sample_count']-hair['last_speech_sample']>=16000

class PlanObserver:
    def __init__(self,state,port):self.state,self.port=state,port
    def observe(self,code):
        candidates=[p for p in (self.state/'runs').iterdir() if p.is_dir() and not p.is_symlink()
                    and not p.name.startswith('_') and zlib.crc32(p.name.encode())&65535==code]
        if len(candidates)!=1:return None
        run=candidates[0].name
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}',run):return None
        data=fetch('http://127.0.0.1:'+str(self.port)+'/api/runs/'+run+'/prompt-plan')
        return dict(run_id=run,run_code=code,state=data,epoch=time.time(),
                    scope='Actual owned worker prompt-plan GET; not visual action acceptance')

def serve(folder,config):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def respond(self,data,kind):
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path=='/fixtures.json':return self.respond(json.dumps(dict(config,files=FIXTURES)).encode(),'application/json')
            files={'/':('full_capture.html','text/html; charset=utf-8')}
            files.update({'/'+n:(n,'application/javascript') for n in ('acceptance-input-r8.js','duplex-audio.js','capture_contract.js','full-capture.js')})
            files.update({'/fixture/'+r['id']+'.wav':('fixtures/'+r['path'],'audio/wav') for r in FIXTURES})
            if self.path not in files:return self.send_error(404)
            name,mime=files[self.path];self.respond((P/name).read_bytes(),mime)
        def do_POST(self):
            if self.headers.get('Origin')!=self.server.origin:return self.send_error(403)
            match=re.fullmatch(r'/save/([0-9]{17})\.(json|webm)',self.path)
            if not match:return self.send_error(404)
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=(256 if match[2]=='webm' else 96)*1024**2:return self.send_error(413)
            target=folder/(match[1]+'.'+match[2]);partial=target.with_suffix(target.suffix+'.partial')
            if target.exists() or partial.exists():return self.send_error(409)
            with partial.open('xb') as f:
                while size:
                    raw=self.rfile.read(min(size,2**20))
                    if not raw:raise EOFError('capture truncated')
                    f.write(raw);size-=len(raw)
            if match[2]=='json':
                value=json.loads(partial.read_bytes())
                assert value['run_id']==match[1] and value['physical_microphone'] is False
            partial.rename(target)
            self.respond(json.dumps(dict(saved=target.name)).encode(),'application/json')
    server=http_server(Handler);server.origin='http://127.0.0.1:'+str(server.server_port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    return server,thread

DONE="""({id,stopOnly})=>{
 const x=injections.find(x=>x.id===id);if(!x)return false;
 const after=x.last_spoken_t_ms-300;
 const asr=logs.find(x=>x.type==='asr_final'&&x.t_ms>after);if(!asr)return false;
 const ending=stopOnly?logs.find(e=>['interrupt','avatar_stopped','cut_audio'].includes(e.type)&&e.t_ms>x.scheduled_start_t_ms):logs.find(e=>e.type==='llm_done'&&e.t_ms>after);
 if(!ending)return false;
 const heard=levels.filter(x=>x.rms>.008&&x.t_ms>after);
 const quiet=performance.now()-Math.max(heard.at(-1)?.t_ms||after,after)>1500;
 return (stopOnly||heard.length>0)&&quiet&&logs.some(x=>x.type==='avatar_status'&&x.state==='idle'&&x.t_ms>after);
}"""

def capture(pw,folder,config,case,observer):
    from imageio_ffmpeg import get_ffmpeg_exe
    folder.mkdir();config=dict(config,scenario=case[0],scenario_label=case[1])
    c.save(folder/'case-binding.json',config)
    server,thread=serve(folder,config);browser=page=None;errors=[];result=dict(case=case[0],voice=config['voice_label'],
        capture_directory=folder.name,order_block=config.get('order_block'),position=config.get('position'))
    observed=[];started=time.monotonic();last_observation=None
    def observe():
        nonlocal last_observation
        frame=page.evaluate('frames.at(-1)||null')
        if not observer or not frame or 'source_run_code' not in frame:return
        try:
            value=observer.observe(frame['source_run_code'])
            if value and isinstance(value.get('state'),dict):
                signature=(value['run_id'],json.dumps(value['state'],sort_keys=True))
                page.evaluate('x=>fullObserve(x)',value)
                if signature!=last_observation:
                    observed.append(value);last_observation=signature
        except (OSError,ValueError) as exc:
            observed.append(dict(error=type(exc).__name__+': '+str(exc),epoch=time.time()))
    def wait_js(expression,arg=None,seconds=90):
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            observe()
            if page.evaluate(expression,arg):return
            page.wait_for_timeout(100)
        raise TimeoutError('scene observation deadline')
    try:
        browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-dev-shm-usage',
            '--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding'])
        page=browser.new_page(viewport={'width':1152,'height':950})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(server.origin);page.locator('#connect').click()
        wait_js("()=>frames.length>15&&!document.getElementById('send').disabled&&recorder?.state==='recording'",seconds=920)
        page.evaluate('(id)=>inject(id)',case[2])
        if case == comparison_capture.BLACK_CASE:
            wait_js(comparison_capture.COMPLETED_REPLY,seconds=110)
            page.evaluate("() => event('comparison_release_requested',{after_first_reply:true})")
            page.evaluate("(id)=>inject(id,'after_completed_answer')",case[3])
        elif case[3]:
            wait_js('async x=>await fullTrigger(x.id,x.action)',dict(id=case[3],action=case[4]),seconds=80)
        if case == comparison_capture.BLACK_CASE:
            wait_js(comparison_capture.RELEASE_HEARD,seconds=65)
        elif config.get('feedback_study') and case[0] in feedback_study.STOP_CASES:
            wait_js(feedback_study.STOP_DONE,case[3],seconds=100)
        else:
            wait_js(DONE,dict(id=case[3] or case[2],stopOnly=case[0]=='stop_action'),seconds=100)
        # Preserve the full natural tail and silence observation; no crop/fade/speed change.
        if config.get('feedback_study'):
            wait_js(feedback_study.CAPTURE_TAIL,[case[2]]+([case[3]] if case[3] else []),seconds=100)
        elif config.get('posture_study'):
            wait_js(posture_study.WAIT_FOR_TAIL, case[2], seconds=100)
        else:
            until=time.monotonic()+12
            while time.monotonic()<until:observe();page.wait_for_timeout(100)
        result['transport_finished']=True
    except Exception as exc:
        result['error']=type(exc).__name__+': '+str(exc)
    finally:
        if page:
            try:
                page.screenshot(path=str(folder/'last-frame.png'),timeout=5000)
                if page.evaluate('!closed'):
                    page.locator('#end').click(timeout=4000)
                    page.wait_for_function("document.getElementById('state').textContent.startsWith('已保存')",timeout=45000)
            except Exception as exc:errors.append(str(exc))
        if browser:
            try:browser.close()
            except Exception as exc:errors.append('browser close: '+str(exc))
        try:server.shutdown();thread.join(5)
        finally:server.server_close()
    c.save(folder/'worker-plan-observations.json',observed)
    metrics=list(folder.glob('[0-9]*.json'));videos=list(folder.glob('[0-9]*.webm'))
    result.update(elapsed_seconds=time.monotonic()-started,page_errors=errors,server_thread_joined=not thread.is_alive(),
        usable=False,scenario_trigger_verified=False,semantic_quality_passed=False,
        visual_action_acceptance_pending=True,pronunciation_review_pending=True)
    try:
        if len(metrics)==len(videos)==1:
            data=c.read(metrics[0]);assert data['recording_audio_sources']==['outgoing_input','incoming_avatar']
            cmd=[get_ffmpeg_exe(),'-v','error','-xerror','-i',str(videos[0]),'-map','0:v:0','-map','0:a:0','-f','null','-']
            decoded=subprocess.run(cmd,capture_output=True,timeout=90)
            (folder/'decode.stdout').write_bytes(decoded.stdout);(folder/'decode.stderr').write_bytes(decoded.stderr)
            onsets=[x for x in data['logs'] if x['type']=='interruption_input_onset_observed']
            expected=[case[2]]+([case[3]] if case[3] else [])
            inputs=[x['id'] for x in data['injections']]
            gate=bool((len(onsets)==0 if not case[3] else len(onsets)==1 and onsets[0]['id']==case[3] and onsets[0]['gate']['eligible'] and abs(onsets[0]['clock_error_ms'])<=100) and inputs==expected)
            if case == comparison_capture.BLACK_CASE:
                markers=[x for x in data['logs'] if x['type']=='comparison_release_requested']
                previous=[x for x in data['logs'] if x['type']=='bot_done' and x.get('tts_complete')]
                gate=bool(inputs==expected and len(markers)==1 and not onsets and previous
                    and previous[0]['t_ms']<=markers[0]['t_ms']<=data['injections'][1]['scheduled_start_t_ms'])
            result.update(metrics_sha256=sha(metrics[0]),video_sha256=sha(videos[0]),decode_exit=decoded.returncode,
                inputs=inputs,expected_inputs=expected,frames=len(data['frames']),
                usable=decoded.returncode==0,scenario_trigger_verified=gate,
                all_recorded_frames_retained=True,original_speed=True)
            result['mechanical_checks_passed']=bool(result.get('transport_finished') and gate and not errors and result['usable'] and len(data['frames'])>15)
            if case[0] == 'direct_qa':
                result['unrequested_reply_plans'] = [x['command_id'] for x in data['logs']
                    if x['type'] == 'avatar_action_plan' and x.get('action_source') == 'reply']
            if case == HAIR_CASE:
                result['asr_finals']=[x for x in data['logs'] if x['type']=='asr_final']
                result['action_plans']=[x for x in data['logs'] if x['type']=='avatar_action_plan']
    except Exception as exc:
        result['validation_error']=type(exc).__name__+': '+str(exc)
        result['mechanical_checks_passed']=False
    c.save(folder/'summary.json',result);print(json.dumps(result),flush=True)
    return result

def paired_cases(labels):
    first, second = labels
    for index, case in enumerate(CASES):
        for label in ((first, second) if index % 2 == 0 else (second, first)):
            yield label, case


def recording_order(labels):
    first, second = labels
    direct = CASES[0]
    for block, voices in [('AB', (first,second)), ('BA', (second,first))]:
        for index, voice in enumerate(voices,1):
            formal = block=='AB'
            folder = voice+'-direct_qa' if formal else 'order-BA-'+voice+'-direct_qa'
            yield voice,direct,formal,folder,block,index
    for voice in (first,second):
        yield voice,HAIR_CASE,False,voice+'-hair_release',None,None
    for voice,case in paired_cases(labels):
        if case!=direct:
            yield voice,case,True,voice+'-'+case[0],None,None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job-id',required=True);ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--engine-port',type=int,required=True);ap.add_argument('--worker-port',type=int,required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--posture-study',action='store_true')
    mode.add_argument('--feedback-study',action='store_true')
    args=ap.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert browser_port(args.engine_port) and 1<=args.worker_port<=65535
    assert args.directory==c.ROOT/'state'/args.job_id/'full'
    binding=c.read(c.ROOT/'payload/job-binding.json');assert binding['job']==args.job_id
    frozen=c.sources(c.ROOT,[__file__]);c.qualification(c.ROOT,frozen,binding);c.execution_freeze(c.ROOT,frozen);demo_assets.verify(c.ROOT);verify_fixtures()
    out=args.directory/'captures';out.mkdir()
    origin='http://127.0.0.1:'+str(args.engine_port)
    voices=fetch(origin+'/api/voices?lang=zh')['voices'];images=fetch(origin+'/api/images')['images']
    selected=next(row for row in images if row['id']==demo_assets.IMAGE)
    observer=PlanObserver(args.directory,args.worker_port)
    if args.feedback_study:
        import sys
        recorder=sys.modules[__name__]
        try:
            return feedback_study.record(args,origin,voices,selected,observer,recorder)
        finally:
            if (c.ROOT/'payload/comparison-plan.json').is_file() and (args.directory/'page-interaction/R5/result.json').is_file():
                comparison_capture.record(args,origin,voices,selected,observer,recorder)
    if args.posture_study:
        import sys
        return posture_study.record(args,origin,voices,selected,observer,sys.modules[__name__])
    results=[];diagnostics=[];order=[]
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        for label,case,formal,folder,block,position in recording_order(demo_assets.VOICES):
            identifier=demo_assets.VOICES[label]
            voice=next(row for row in voices if row['id']==identifier)
            query=urllib.parse.urlencode(dict(voice_id=identifier,voice_revision=voice['revision'],lang='zh',
                image_id=selected['id'],image_revision=selected['revision']))
            config=dict(job_id=args.job_id,calibration=False,voice_label=label,voice_id=identifier,
                voice_revision=voice['revision'],image_id=selected['id'],image_revision=selected['revision'],
                gateway_ws='ws://127.0.0.1:'+str(args.engine_port)+'/ws?'+query,
                order_block=block,position=position,
                first_input_sha256=next(r['sha256'] for r in FIXTURES if r['id']==case[2]))
            recording=capture(pw,out/folder,config,case,observer)
            (results if formal else diagnostics).append(recording)
            if block:
                order.append(dict(block=block,position=position,voice=label,capture_directory=folder,
                    input_sha256=config['first_input_sha256'],video_sha256=recording.get('video_sha256')))
        from page_interaction import run
        page_result=run(pw,args.directory,origin,voices,selected)
    recorded=results+diagnostics
    complete=len(results)==10 and len(diagnostics)==4 and len(order)==4 and all(x['usable'] for x in recorded) and page_result.get('capture_complete') is True
    c.save(args.directory/'browser-result.json',dict(binding=binding,capture_complete=complete,
        all_cases_passed=False,mechanical_checks_passed=all(x.get('mechanical_checks_passed') for x in recorded) and page_result.get('functional_checks_passed') is True,
        perceptual_and_native_tail_acceptance_pending=True,sessions=results,diagnostics=diagnostics,counterbalanced=order,page=page_result,
        registration_requests=0,audition_preview_synthesis_requests=0))
    if not complete:raise SystemExit(1)
if __name__=='__main__':main()
