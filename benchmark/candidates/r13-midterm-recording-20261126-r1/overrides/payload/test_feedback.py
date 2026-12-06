"""CPU regressions for the feedback on 849251. Model output is measured separately."""
import asyncio
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'payload'), str(ROOT/'app'), str(ROOT/'app/third_party/liveact')]
from engine import avatar_actions as actions, av_prewarm, held_pose, host_prompt, listen_style
from engine import playback_rewind as rewind
import full_browser
import full_controller
import stream_warmup


class Motion(unittest.TestCase):
    def test_profile_and_prompt(self):
        profile = json.loads((ROOT/'runtime-features.json').read_bytes())['gateway']
        obj = SimpleNamespace(base=SimpleNamespace(env_for=lambda role, *args: dict(profile) if role=='engine' else {}), ordered=[], private='',
                              turn_user='', turn_secret='', effective={}, token='fixture',
                              binding=dict(reservation='fixture',payload_sha256='fixture',qualification_sha256='fixture'))
        env = full_controller.FullRun.env(obj,'engine')
        with patch.dict(os.environ,env):
            self.assertFalse(listen_style._env_flag('DH_LISTEN_HOST_ACTIONS','1'))
            self.assertEqual(env['DH_WARM_REPLY_PREFIX'], '1')
            self.assertIn('act=none', actions.action_rules('zh').splitlines()[-1])
            self.assertTrue(host_prompt.compose_host_prompt('测试人设').endswith(actions.action_rules('zh')))
            self.assertIn('Only choose a gesture', actions.action_rules('hi').splitlines()[-1])
        self.assertNotIn('DH_REPLY_MOTION',full_controller.FullRun.env(obj,'voxcpm-omni'))
        with patch.dict(os.environ, DH_REPLY_MOTION=''):
            self.assertEqual(actions.action_rules('zh'), actions.ACTION_RULES)
        self.assertIsNone(actions.resolve_motion('none')[1])
        self.assertTrue(actions.resolve_motion('think_speaking')[1].reply_hold)

    def test_hair_release_path_and_rest_pose(self):
        for text in ('Tucks a strand of hair behind an ear.', 'Smooths the ponytail with the right hand.'):
            spec = actions.resolve_motion(json.dumps(text))[1]
            self.assertTrue(spec.needs_release)
            self.assertEqual(spec.release_stages,2)
            self.assertIn('slide free',spec.release)
            self.assertIn('reference',spec.prompt)
        self.assertIn('blink',listen_style.REST_PROMPT.lower())
        self.assertNotIn('slide free',actions.custom_release('Points with one hand.')[0] or '')

    def test_initial_generation_requires_matching_run_and_real_turn(self):
        live=SimpleNamespace(sid='s',run_id='r',alive=True,_closed=False,turn_seq=1,video_frames=0,
                             turn=SimpleNamespace(ended=False,aborted=False),_rewind_generation=0)
        self.assertIsNone(held_pose.bind(live))
        live._rewind_run_id='r'
        owner=held_pose.bind(live)
        self.assertEqual(owner.generation,0)
        for bad in (True,-1,None):
            live._rewind_generation=bad
            self.assertIsNone(held_pose.bind(live))
        live._rewind_generation=1
        self.assertFalse(held_pose.owns_identity(live,owner))

    def test_rewind_owns_prompt_before_and_after_lock(self):
        async def scenario():
            pending=asyncio.get_running_loop().create_future()
            live=SimpleNamespace(sid='s',run_id='r',_dh_user_listening=('s','r'),_dh_user_rest_pending=True,
                                 _rewind_prompt_blocked=True,_playback_rewind_task=pending,alive=True,_closed=False,
                                 _speaking=lambda: False,client=SimpleNamespace(set_prompt=AsyncMock()))
            listen_style._schedule_user_rest(live)
            self.assertFalse(hasattr(live,'_dh_user_rest_task'))
            await listen_style._user_rest(live)
            live.client.set_prompt.assert_not_awaited()
            self.assertTrue(live._dh_user_rest_pending)
            pending.set_result(None)
            self.assertFalse(listen_style._rewind_owns_prompt(live))
        asyncio.run(scenario())

    def test_exact_rest_accepted_only_for_the_current_plain_cut(self):
        live=SimpleNamespace(sid='session',run_id='run',turn=object(),_rewind_generation=2,
                             _prompt_reset_gen=4,alive=True,_closed=False,LISTEN_PROMPT='rest',
                             _prompt='previous',_dh_user_listening=('session','run'),_dh_user_rest_pending=True)
        owner=(live.sid,live.run_id,live.turn,4)
        ack=dict(accepted=True,generation=2,interrupt_restart=True,plain_rest_sha256=hashlib.sha256(b'rest').hexdigest())
        for change in (dict(generation=1),dict(generation=True),dict(owned_action={}),dict(accepted=False),
                       dict(interrupt_restart=False),dict(plain_rest_sha256='bad')):
            self.assertFalse(rewind.adopt_committed_rest(live,owner,'rest',{**ack,**change}))
        for foreign in (('x','run',live.turn,4),('session','x',live.turn,4),
                        ('session','run',object(),4),('session','run',live.turn,5)):
            self.assertFalse(rewind.adopt_committed_rest(live,foreign,'rest',ack))
        self.assertTrue(live._dh_user_rest_pending)
        self.assertEqual(live._prompt,'previous')
        self.assertTrue(rewind.adopt_committed_rest(live,owner,'rest',ack))
        self.assertFalse(live._dh_user_rest_pending)
        self.assertEqual(live._prompt,'rest')


class Streaming(unittest.TestCase):
    def test_real_prompt_selection_and_stream_cleanup(self):
        async def check():
            messages=[]; closed=[]
            async def tokens(rows):
                messages.append(rows)
                try:
                    yield "好"
                finally:
                    closed.append(True)
            llm=SimpleNamespace(stream=tokens)
            zh=SimpleNamespace(lang='zh',system_prompt='fresh profile')
            comps=SimpleNamespace(llm=llm,langs={'zh':SimpleNamespace(models=zh)})
            await av_prewarm.warm_reply_prefix(comps,SimpleNamespace(lang='hi'))
            self.assertEqual(messages,[[{'role':'system','content':zh.system_prompt},
                                        {'role':'user','content':'请只说一个好字。'}]])
            self.assertEqual(closed,[True])
            async def empty(rows):
                yield ' '
            comps.llm.stream=empty
            with self.assertRaises(ValueError): await av_prewarm.warm_reply_prefix(comps,zh)
        asyncio.run(check())

    def test_real_loopback_stream_and_malformed_responses(self):
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                seen.append((self.path,json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200); self.send_header('Content-Type',self.server.kind)
                self.send_header('Content-Length',str(len(self.server.pcm)));self.end_headers()
                self.wfile.write(self.server.pcm)
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            def call():
                return stream_warmup.run(opener,server.server_port,'fixture',time.time()+5,lambda:None)
            for pcm,kind,ok in ((b'\x01\x00'*100,'audio/pcm',True),(b'', 'audio/pcm',False),
                                (b'\0\0','audio/pcm',False),(b'x','audio/pcm',False),
                                (b'RIFF'+b'\x01'*8,'audio/pcm',False),(b'{}','application/json',False)):
                server.pcm,server.kind=pcm,kind
                with self.subTest(kind=kind,n=len(pcm)):
                    if ok:
                        r=call();self.assertEqual(r['pcm_samples'],100);self.assertGreaterEqual(r['total_ms'],r['first_pcm_ms'])
                    else:
                        with self.assertRaises(ValueError): call()
            self.assertEqual(len(seen),6)
            for path,body in seen:
                self.assertEqual(path,'/v1/audio/speech')
                self.assertEqual(body,dict(voice='fixture',input='你好。',model='voxcpm2',response_format='pcm',stream=True,stream_format='audio'))
        finally:
            server.shutdown();thread.join();server.server_close()

    def test_restored_voice_binding_and_case_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'assets').mkdir()
            raw=json.dumps(dict(status='ready',voice_id='v1',spk_id='sp1')).encode()
            (root/'assets/v1.json').write_bytes(raw)
            entry=dict(id='v1',asset_sha256=hashlib.sha256(raw).hexdigest())
            self.assertEqual(stream_warmup.speaker_for(root,entry,{'sp1'}),'sp1')
            with self.assertRaises(ValueError): stream_warmup.speaker_for(root,entry,set())
            (root/'assets/v1.json').write_bytes(raw+b' ')
            with self.assertRaises(ValueError): stream_warmup.speaker_for(root,entry,{'sp1'})
        pairs=list(full_browser.paired_cases(('S1','R5')))
        self.assertEqual(len(set((v,c[0]) for v,c in pairs)),10)
        self.assertEqual([v for v,c in pairs[:4]],['S1','R5','R5','S1'])
        self.assertEqual([c for v,c in pairs if v=='S1'],list(full_browser.CASES))


if __name__=='__main__':
    unittest.main(verbosity=2)
