"""Actual full browser/main/page dispatch with explicit CPU browser/model fixtures.

Real Edge RTC/recording and Linux HTTP/RTC are separately qualified. Here clocks,
Playwright, worker replies and ffmpeg are fixtures; no media quality is inferred.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import base64,contextlib,json,os,shutil,subprocess,sys,tempfile,unittest,urllib.error,urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parent))
import full_browser as b,page_interaction as ui,reference_contract as c,demo_assets

class Clock:
    def __init__(self):self.value=0
    def now(self):self.value+=.01;return self.value
    def advance(self,ms):self.value+=ms/1000

class Locator:
    def __init__(self,page,name):self.page,self.name=page,name
    def click(self,**kw):
        p=self.page
        if self.name=='#end':p.end()
        if self.name=='#start':p.active=True
        if self.name=='#image-upload':p.image='img_u_cpu';p.key=''
    def select_option(self,value):
        if self.name=='#voice-select':self.page.voice=value
        if self.name=='#image-select':self.page.image=value
    def set_input_files(self,value):self.page.upload=value
    def fill(self,value):
        if self.name=='#image-key':self.page.key=value
    def input_value(self):return self.page.key if self.name=='#image-key' else self.page.image
    def is_disabled(self):return self.page.active if self.name!='#end' else not self.page.active

class CapturePage:
    def __init__(self,fixture):self.f=fixture;self.closed=False;self.inputs=[];self.plans=[];self.onsets=[];self.active=False
    def on(self,*args):pass
    def goto(self,*args):pass
    def locator(self,name):return Locator(self,name)
    def screenshot(self,path,**kw):Path(path).write_bytes(b'explicit CPU screenshot fixture')
    def wait_for_timeout(self,ms):self.f.clock.advance(ms)
    def wait_for_function(self,*args,**kw):pass
    def evaluate(self,expression,arg=None):
        if expression=='frames.at(-1)||null':return dict(source_run_code=42)
        if expression=='x=>fullObserve(x)':self.plans.append(arg);return
        if expression=='!closed':return not self.closed
        if expression=='(id)=>inject(id)':self.inputs.append(arg);return
        if expression.startswith('async x=>await fullTrigger'):
            self.inputs.append(arg['id']);self.onsets.append(dict(type='interruption_input_onset_observed',id=arg['id'],gate=dict(eligible=True),clock_error_ms=3));return True
        if expression==b.DONE:self.done_argument=arg;return True
        if expression.startswith('()=>frames.length'):return True
        raise AssertionError('unhandled CPU browser expression '+expression)
    def end(self):
        self.closed=True
        data=dict(recording_audio_sources=['outgoing_input','incoming_avatar'],injections=[dict(id=n) for n in self.inputs],logs=self.onsets,frames=[{}]*20,physical_microphone=False)
        if self.f.mutate:self.f.mutate(data)
        (self.f.folder/'20261117000000000.json').write_text(json.dumps(data),encoding='utf-8')
        (self.f.folder/'20261117000000000.webm').write_bytes(b'explicit CPU media fixture; not decoded media')

class UIPage:
    def __init__(self,fixture):self.f=fixture;self.active=False;self.voice=None;self.image=None;self.key='';self.inputs=[]
    def on(self,*args):pass
    def goto(self,*args):pass
    def locator(self,name):return Locator(self,name)
    def screenshot(self,path,**kw):Path(path).write_bytes(b'explicit CPU screenshot fixture')
    def expose_binding(self,name,callback):self.save=callback
    def wait_for_timeout(self,ms):self.f.clock.advance(ms)
    def wait_for_function(self,*args,**kw):
        if self.f.ui_fail and self.voice==demo_assets.VOICES['S1']:raise TimeoutError('explicit CPU UI timeout fixture')
    def evaluate(self,expression,arg=None):
        if expression.startswith('secret=>'):return self.key==''
        if expression.startswith('(label)=>'):return
        if expression.startswith('(value)=>'):self.inputs.append(arg);return
        if expression=='__pageDemo.urls.at(-1)':return 'ws://cpu.invalid/ws?'+b.urllib.parse.urlencode(dict(voice_id=self.voice,image_id=self.image,voice_revision='voice-revision',image_revision='image-revision'))
        if expression=='__pageDemo.finish()':
            self.save(None,dict(seq=0,data=base64.b64encode(b'explicit CPU media fixture').decode()))
            return dict(inputs=[dict(id=x['id']) for x in self.inputs],recording_audio_sources=['outgoing_input','incoming_avatar'])
        raise AssertionError(expression)
    def end(self):self.active=False

class Browser:
    def __init__(self,fixture):self.f=fixture;self.closed=False
    def new_page(self,**kw):p=CapturePage(self.f);self.f.pages.append(p);return p
    def new_context(self,**kw):
        parent=self
        class Context:
            def add_init_script(self,**kw):pass
            def new_page(self):p=UIPage(parent.f);parent.f.ui_pages.append(p);return p
            def close(self):parent.f.contexts_closed+=1
        return Context()
    def close(self):
        self.closed=True
        if self.f.close_fail:raise RuntimeError('explicit close failure')

class Fixtures:
    def __init__(self):self.clock=Clock();self.pages=[];self.ui_pages=[];self.browsers=[];self.contexts_closed=0;self.servers=[];self.mutate=None;self.close_fail=False;self.ui_fail=False
    def launch(self,**kw):x=Browser(self);self.browsers.append(x);return x
    def serve(self,folder,config):
        self.folder=folder
        state=dict(shutdown=False,closed=False,joined=False);self.servers.append(state)
        server=SimpleNamespace(origin='http://cpu.invalid',shutdown=lambda:state.update(shutdown=True),server_close=lambda:state.update(closed=True))
        thread=SimpleNamespace(join=lambda _:state.update(joined=True),is_alive=lambda:not state['joined'])
        return server,thread
    def pw(self):return SimpleNamespace(chromium=SimpleNamespace(launch=self.launch))

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve();self.f=Fixtures();self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close);self.addCleanup(self.temp.cleanup)
        self.stack.enter_context(patch.dict(sys.modules,{'imageio_ffmpeg':SimpleNamespace(get_ffmpeg_exe=lambda:'explicit-cpu-ffmpeg-fixture')}))
        self.decode=self.stack.enter_context(patch.object(b.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=b'',stderr=b'')))
        self.stack.enter_context(patch.object(b.time,'monotonic',self.f.clock.now))
        self.stack.enter_context(patch.object(b,'serve',self.f.serve))
    def scene(self,index=0):return b.capture(self.f.pw(),self.root/'capture',dict(voice_label='S1'),b.CASES[index],SimpleNamespace(observe=lambda _:dict(run_id='cpu-run',run_code=42,state=dict(terminal=True,command_id=None))))
    def test_every_case_actual_dispatch_and_single_interruption(self):
        for i,case in enumerate(b.CASES):
            with self.subTest(case=case[0]):
                out=b.capture(self.f.pw(),self.root/str(i),dict(voice_label='S1'),case,None)
                self.assertTrue(out['mechanical_checks_passed']);self.assertFalse(out['semantic_quality_passed'])
                self.assertEqual(self.f.pages[-1].inputs,[case[2]]+([case[3]] if case[3] else []))
                self.assertEqual(self.f.pages[-1].done_argument['stopOnly'],case[0]=='stop_action')
    def test_terminal_plan_without_command_is_forwarded(self):
        self.scene(3);self.assertTrue(self.f.pages[0].plans);self.assertIsNone(self.f.pages[0].plans[0]['state']['command_id'])
    def test_duplicate_input_cannot_pass(self):
        self.f.mutate=lambda d:d['injections'].append(dict(id='p02'));self.assertFalse(self.scene()['mechanical_checks_passed'])
    def test_wrong_interrupt_input_cannot_pass(self):
        self.f.mutate=lambda d:d['logs'][0].update(id='p12');self.assertFalse(self.scene(3)['mechanical_checks_passed'])
    def test_stale_input_onset_cannot_pass(self):
        self.f.mutate=lambda d:d['logs'][0].update(clock_error_ms=101);self.assertFalse(self.scene(3)['mechanical_checks_passed'])
    def test_ineligible_input_onset_cannot_pass(self):
        self.f.mutate=lambda d:d['logs'][0]['gate'].update(eligible=False);self.assertFalse(self.scene(3)['mechanical_checks_passed'])
    def test_no_unexpected_interruption_for_direct_case(self):
        self.f.mutate=lambda d:d['logs'].append(dict(type='interruption_input_onset_observed'));self.assertFalse(self.scene()['mechanical_checks_passed'])
    def test_decoder_timeout_keeps_originals_and_summary(self):
        self.decode.side_effect=subprocess.TimeoutExpired('fixture',90);r=self.scene();self.assertFalse(r['mechanical_checks_passed']);self.assertIn('TimeoutExpired',r['validation_error']);self.assertTrue((self.root/'capture/20261117000000000.webm').exists());self.assertTrue((self.root/'capture/summary.json').exists())
    def test_malformed_metrics_are_preserved(self):
        self.f.mutate=lambda d:d.pop('recording_audio_sources');r=self.scene();self.assertIn('KeyError',r['validation_error']);self.assertTrue((self.root/'capture/summary.json').exists())
    def test_failed_browser_close_still_closes_server(self):
        self.f.close_fail=True;r=self.scene();self.assertFalse(r['mechanical_checks_passed']);self.assertTrue(all(all(x.values()) for x in self.f.servers))
    def main_setup(self):
        state=self.root/'state/999941/full';state.mkdir(parents=True);(self.root/'payload').mkdir();c.save(self.root/'payload/job-binding.json',dict(job='999941'))
        target=self.root/'inputs/page-upload/gloria.jpg';target.parent.mkdir(parents=True);shutil.copyfile(b.P.parent/'inputs/page-upload/gloria.jpg',target)
        voices=[dict(id=identifier,revision='v') for identifier in demo_assets.VOICES.values()];image=dict(id=demo_assets.IMAGE,revision='i')
        self.fetch=self.stack.enter_context(patch.object(b,'fetch',side_effect=lambda u:dict(voices=voices) if '/api/voices?' in u else dict(images=[image])))
        self.stack.enter_context(patch.object(c,'ROOT',self.root));self.stack.enter_context(patch.object(c,'sources',return_value={'explicit':'CPU source fixture'}));self.stack.enter_context(patch.object(c,'qualification',return_value={}))
        self.freeze=self.stack.enter_context(patch.object(c,'execution_freeze',return_value={}))
        self.stack.enter_context(patch.object(demo_assets,'verify',return_value={}))
        self.stack.enter_context(patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'','DH_DEMO_UPLOAD_KEY':'explicit-CPU-test-key-not-a-real-secret-1234'}))
        self.stack.enter_context(patch.object(sys,'argv',['full_browser.py','--job-id','999941','--directory',str(state),'--engine-port','25080','--worker-port','25010']))
        self.stack.enter_context(patch.dict(sys.modules,{'playwright':SimpleNamespace(),'playwright.sync_api':SimpleNamespace(sync_playwright=lambda:contextlib.nullcontext(self.f.pw()))}))
        return state
    def test_actual_main_runs_ten_scenes_and_two_UI_flows(self):
        state=self.main_setup();b.main();result=c.read(state/'browser-result.json')
        self.assertEqual(len(result['sessions']),10);self.assertEqual(len(self.f.pages),14);self.assertEqual(len(self.f.ui_pages),2);self.assertTrue(result['capture_complete']);self.assertTrue(result['mechanical_checks_passed']);self.assertFalse(result['all_cases_passed'])
        order=result['counterbalanced']
        self.assertEqual([(r['block'],r['position'],r['voice']) for r in order],
                         [('AB',1,'S1'),('AB',2,'R5'),('BA',1,'R5'),('BA',2,'S1')])
        self.assertEqual(len({r['input_sha256'] for r in order}),1)
        self.assertEqual([p.inputs for p in self.f.pages[:6]],[['p02']]*4+[['p14']]*2)
        self.assertEqual([(r['case'],r['voice']) for r in result['diagnostics']],
                         [('direct_qa','R5'),('direct_qa','S1'),('hair_release','S1'),('hair_release','R5')])
        dirs={r['capture_directory'] for r in result['sessions']+result['diagnostics']}
        self.assertEqual(len(dirs),14)
        self.assertTrue(all((state/'captures'/name/'case-binding.json').is_file() for name in dirs))
        self.assertEqual(self.f.contexts_closed,2);self.assertTrue(all(x.closed for x in self.f.browsers));self.assertEqual(self.fetch.call_count,2)
        self.assertEqual([p.voice for p in self.f.ui_pages],list(demo_assets.VOICES.values()));self.assertEqual(self.f.ui_pages[0].image,demo_assets.IMAGE);self.assertEqual(self.f.ui_pages[1].image,'img_u_cpu')
        self.assertEqual(result['registration_requests'],0);self.assertEqual(result['audition_preview_synthesis_requests'],0)
    def test_missing_freeze_stops_before_HTTP_or_browser(self):
        self.main_setup();self.freeze.side_effect=ValueError('missing freeze')
        with self.assertRaisesRegex(ValueError,'freeze'):b.main()
        self.fetch.assert_not_called();self.assertFalse(self.f.browsers)
    def test_main_preserves_all_failures_without_repeating_cases(self):
        state=self.main_setup();self.decode.side_effect=subprocess.TimeoutExpired('fixture',90)
        with self.assertRaises(SystemExit):b.main()
        result=c.read(state/'browser-result.json');self.assertEqual(len(result['sessions']),10);self.assertEqual(len(result['diagnostics']),4);self.assertEqual(len(result['page']['cases']),2);self.assertFalse(result['capture_complete']);self.assertEqual(len(self.f.browsers),16)
    def test_page_timeout_does_not_stop_second_voice(self):
        state=self.main_setup();self.f.ui_fail=True;b.main();result=c.read(state/'browser-result.json')
        self.assertFalse(result['mechanical_checks_passed']);self.assertEqual(len(result['page']['cases']),2);self.assertFalse(result['page']['cases'][0]['passed']);self.assertTrue(result['page']['cases'][1]['passed'])
    def test_actual_fixture_WAV_integrity(self):b.verify_fixtures()
    def test_observer_ambiguous_run_is_not_selected(self):
        state=self.root/'full';(state/'runs/one').mkdir(parents=True);(state/'runs/two').mkdir()
        with patch.object(b.zlib,'crc32',return_value=42),patch.object(b,'fetch') as fetch:
            self.assertIsNone(b.PlanObserver(state,18502).observe(42));fetch.assert_not_called()
    def test_observer_uses_actual_exact_owned_run_URL(self):
        state=self.root/'full';(state/'runs/run_a').mkdir(parents=True)
        with patch.object(b,'fetch',return_value=dict(phase=1,terminal=True,command_id=None)) as fetch:
            r=b.PlanObserver(state,18502).observe(b.zlib.crc32(b'run_a')&65535)
            self.assertTrue(r['state']['terminal']);fetch.assert_called_once_with('http://127.0.0.1:18502/api/runs/run_a/prompt-plan')

if __name__=='__main__':unittest.main(verbosity=2)
