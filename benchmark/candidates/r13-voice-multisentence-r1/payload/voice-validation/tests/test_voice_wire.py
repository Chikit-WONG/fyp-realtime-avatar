"""Actual source bodies with explicit session/HTTP fixtures, not GPU qualification."""
import ast,collections,importlib.util,json,logging,pathlib,re,sys,types,unittest
from typing import Optional
import httpx,numpy as np
S=pathlib.Path(__file__).resolve().parents[1]
tree=ast.parse((S/'source-read/app/server/session.py').read_text('utf-8'))
session=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Session')
method=next(n for n in session.body if isinstance(n,ast.FunctionDef) and n.name=='_tts')
cache=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FragmentCache')
scope=dict(Optional=Optional,strip_control=lambda value:value,_SKIP_TTS=re.compile(r'^$'),persona_style_speed=lambda style,lang:1.,OrderedDict=collections.OrderedDict,np=np,log=logging.getLogger('test'))
exec(compile(ast.Module(body=[method,cache],type_ignores=[]),'actual_bound_session.py','exec'),scope)
spec=importlib.util.spec_from_file_location('bound_tts',S/'source-read/app/server/tts/cosyvoice_client.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class VoiceWireTests(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.requests=[]
  async def responder(request):
   self.requests.append(json.loads(request.content));return httpx.Response(200,content=b'\x01\x02\x03\x04')
  self.client=module.CosyVoiceClient('http://fixture:8105');await self.client.client.aclose()
  self.client.client=httpx.AsyncClient(transport=httpx.MockTransport(responder))
  self.session=types.SimpleNamespace(spk_id='spk_selected_m',lang='zh',_tts_instruct='',_tts_emo='calm',cfg=types.SimpleNamespace(models=types.SimpleNamespace(tts_impl='cosyvoice',persona_style='natural')),comps=types.SimpleNamespace(tts=self.client))
 async def asyncTearDown(self):await self.client.aclose()
 async def test_normal_synthesis_uses_selected_voice(self):
  chunks=[b async for b in scope['_tts'](self.session,'早餐吃什么？',preempt=True)]
  self.assertEqual(b''.join(chunks),b'\x01\x02\x03\x04');self.assertEqual(self.requests[0]['spk_id'],'spk_selected_m');self.assertTrue(self.requests[0]['preempt'])
 async def test_speculative_synthesis_preserves_selected_voice(self):
  [b async for b in scope['_tts'](self.session,'好的。',preempt=False)]
  self.assertEqual(self.requests[0]['spk_id'],'spk_selected_m');self.assertFalse(self.requests[0]['preempt'])
 async def test_separate_sessions_do_not_fall_back_to_default(self):
  for speaker in ('spk_selected_m','spk_selected_f'):
   self.session.spk_id=speaker
   [b async for b in scope['_tts'](self.session,'你好。',preempt=True)]
  self.assertEqual([r['spk_id'] for r in self.requests],['spk_selected_m','spk_selected_f'])
 async def test_empty_speech_does_not_synthesize(self):
  self.assertEqual([b async for b in scope['_tts'](self.session,' ')],[]);self.assertEqual(self.requests,[])

class CacheTests(unittest.TestCase):
 def test_actual_fragment_cache_separates_speakers(self):
  c=scope['FragmentCache']();pcm=(np.ones(3000,dtype=np.int16)*1000).tobytes()
  c.put('你好。',[pcm],'spk_f','calm')
  self.assertEqual(c.get('你好。','spk_f','calm'),[pcm]);self.assertIsNone(c.get('你好。','spk_m','calm'))
 def test_actual_cache_separates_style_and_preserves_punctuation(self):
  c=scope['FragmentCache']();pcm=(np.ones(3000,dtype=np.int16)*1000).tobytes()
  c.put('你好。',[pcm],'spk_f','calm')
  self.assertIsNone(c.get('你好。','spk_f','happy'));self.assertIsNone(c.get('你好？','spk_f','calm'))

if __name__=='__main__':unittest.main(verbosity=2)
