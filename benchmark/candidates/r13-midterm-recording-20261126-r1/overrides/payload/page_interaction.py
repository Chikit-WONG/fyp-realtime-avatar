"""Actual deployed UI + real RTC, using a disclosed fixed microphone input."""
import base64,json,os,subprocess,time
from pathlib import Path
import reference_contract as c
import demo_assets
P=Path(__file__).resolve().parent
ALT_SHA='d97f89062ba3cda05738b1b11f091bad920058d90a1d958f878551b3c009df33'

def run(pw,state,origin,voices,selected,*,feedback_tail=False):
    import feedback_study
    from imageio_ffmpeg import get_ffmpeg_exe
    out=state/'page-interaction';out.mkdir()
    alternate=c.ROOT/'inputs/page-upload/gloria.jpg';assert c.sha(alternate)==ALT_SHA
    key=os.environ['DH_DEMO_UPLOAD_KEY'];assert len(key)>=32
    fixture=next(x for x in c.read(P/'fixtures.json') if x['id']=='p02')
    cases=[]
    for label in ('S1','R5'):
        folder=out/label;folder.mkdir();errors=[];result=dict(voice=label,passed=False)
        browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-dev-shm-usage',
            '--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding'])
        context=browser.new_context(viewport={'width':1280,'height':1000},record_video_dir=str(folder/'screen'))
        context.add_init_script(path=str(P/'page_measurement.js'))
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        partial=folder/'interaction.webm.partial';stream=partial.open('xb');seq=[0]
        def save(_source,row):
            assert row['seq']==seq[0];seq[0]+=1
            data=base64.b64decode(row['data'],validate=True);assert len(data)<16*1024**2
            stream.write(data);stream.flush()
        page.expose_binding('saveDemoChunk',save)
        recorded=False
        try:
            page.goto(origin);page.wait_for_function("!document.querySelector('#start').disabled",timeout=20000)
            await_voice=demo_assets.VOICES[label]
            page.locator('#voice-select').select_option(await_voice)
            if label=='R5':
                page.locator('.upload-panel > summary').click()
                page.locator('#image-file').set_input_files(str(alternate));page.locator('#image-name').fill('另一位参考形象（本地研究样例）')
                page.locator('#image-key').fill(key);page.locator('#image-upload').click()
                page.wait_for_function("document.querySelector('#image-select').value.startsWith('img_u_')",timeout=35000)
                assert page.locator('#image-key').input_value()==''
                assert page.evaluate('secret=>!JSON.stringify({...localStorage,...sessionStorage}).includes(secret)',key)
                image_id=page.locator('#image-select').input_value()
            else:
                image_id=selected['id'];page.locator('#image-select').select_option(image_id)
            result['selected_image']=image_id
            page.screenshot(path=str(folder/'choices.png'))
            page.evaluate('(label)=>__pageDemo.prepare(label)',label);recorded=True
            page.locator('#start').click()
            page.wait_for_function("__pageDemo.peers.some(p=>p.connectionState==='connected')&&__pageDemo.frames.filter(f=>Number.isInteger(f.source_index)).length>15",timeout=920000)
            assert page.locator('#voice-select').is_disabled() and page.locator('#image-select').is_disabled()
            url=page.evaluate('__pageDemo.urls.at(-1)');from urllib.parse import urlparse,parse_qs
            query=parse_qs(urlparse(url).query)
            assert query['voice_id']==[await_voice] and query['image_id']==[image_id]
            assert query.get('voice_revision') and query.get('image_revision')
            page.screenshot(path=str(folder/'connected.png'))
            page.evaluate('(value)=>__pageDemo.inject(value)',dict(id='p02',meta=fixture,
                base64=base64.b64encode((P/'fixtures/p02.wav').read_bytes()).decode()))
            page.wait_for_function("""()=>{
              const s=__pageDemo,x=s.inputs.at(-1),end=x.last_spoken_t_ms;
              return s.logs.some(e=>e.type==='asr_final'&&e.t_ms>end-300)&&s.logs.some(e=>e.type==='llm_done'&&e.t_ms>end-300)&&
                s.logs.some(e=>e.type==='avatar_status'&&e.state==='idle'&&e.t_ms>end)&&
                s.levels.some(e=>e.rms>.008&&e.t_ms>end)&&performance.now()-s.levels.filter(e=>e.rms>.008).at(-1).t_ms>1500;
            }""",timeout=100000)
            if feedback_tail:
                page.wait_for_function(feedback_study.PAGE_TAIL,arg=['p02'],timeout=100000)
            else:
                page.wait_for_timeout(12000)
            page.locator('#end').click()
            page.wait_for_function("!document.querySelector('#voice-select').disabled&&__pageDemo.outgoing.every(t=>t.readyState==='ended')",timeout=10000)
            result['passed']=True
        except Exception as exc:result['error']=type(exc).__name__+': '+str(exc)
        finally:
            try:
                if not page.locator('#end').is_disabled():page.locator('#end').click(timeout=3000)
                if recorded:
                    report=page.evaluate('__pageDemo.finish()');c.save(folder/'metrics.json',report)
                    if feedback_tail:
                        proof=feedback_study.quiet_tail(report,['p02'])
                        result['feedback_tail']=proof
                        c.save(folder/'feedback-tail.json',proof)
                page.screenshot(path=str(folder/'finished.png'),timeout=5000)
            except Exception as exc:errors.append(str(exc))
            for label_close,close in [('context',context.close),('browser',browser.close),('stream',stream.close)]:
                try:close()
                except Exception as exc:errors.append(label_close+' close: '+str(exc))
        video=folder/'interaction.webm';result['capture_complete']=False
        if seq[0]:
            partial.rename(video)
            try:
                decode=subprocess.run([get_ffmpeg_exe(),'-v','error','-xerror','-i',str(video),'-map','0:v:0','-map','0:a:0','-f','null','-'],capture_output=True,timeout=90)
                (folder/'decode.stdout').write_bytes(decode.stdout);(folder/'decode.stderr').write_bytes(decode.stderr)
                result.update(capture_complete=decode.returncode==0,video_sha256=c.sha(video),decode_exit=decode.returncode)
            except Exception as exc:errors.append('decode: '+type(exc).__name__+': '+str(exc))
        result.update(errors=errors,real_page_and_RTC=True,physical_microphone=False,visual_identity_acceptance_pending=True)
        c.save(folder/'result.json',result);cases.append(result)
    result=dict(capture_complete=all(x['capture_complete'] for x in cases),functional_checks_passed=all(x['passed'] and not x['errors'] for x in cases),cases=cases,
        original_designated_image_used_for_all_main_scenes=True,
        alternate_image_used_only_for_page_switch_check=True,no_audition_preview_POST=True)
    c.save(out/'result.json',result);return result
