"""Receipt/packaging contract checks using labelled synthetic test fixtures."""
import hashlib,importlib.util,json,pathlib,tempfile,unittest
S=pathlib.Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
fixtures=load('fixture_helper',S/'tests/test_public_voices.py')
publisher=load('publisher',S/'candidate/publish_voice_catalog.py')

class PackageTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(dir=pathlib.Path('/state'));self.root=pathlib.Path(self.temp.name)
  self.directory,self.assets,rows,self.wav=fixtures.fixture(self.root)
  self.entry=rows[0];self.entry.update(preview_file='public/voice_test_f.wav',synthesis_receipt='receipt.json')
  self.receipt=dict(voice_id='voice_test_f',speaker='spk_test_f',asset_sha256=self.entry['asset_sha256'],audio_sha256=self.entry['preview_sha256'],lang='zh',text=self.entry['preview_text'],tts_configuration_sha256=fixtures.CONFIG_SHA,synthesis_complete=True,synthetic_fixture=False)
  self.plan=dict(schema=1,tts_configuration_sha256=fixtures.CONFIG_SHA,voices=[self.entry]);self.save()
 def save(self):
  (self.root/'receipt.json').write_text(json.dumps(self.receipt),encoding='utf-8');(self.root/'plan.json').write_text(json.dumps(self.plan),encoding='utf-8')
 def tearDown(self):self.temp.cleanup()
 def package(self):return publisher.package(self.assets,self.root/'plan.json',self.root/'output')
 def test_matching_contract_preserves_audio(self):
  result=self.package();self.assertFalse(result['deployed']);self.assertEqual((self.root/'output/voice_test_f.wav').read_bytes(),self.wav)
  self.assertNotIn('speaker',json.loads((self.root/'output/catalog.json').read_text('utf-8'))['voices'][0])
 def test_existing_output_never_overwritten(self):
  self.package()
  with self.assertRaises(ValueError):self.package()
 def test_wrong_speaker_receipt_rejected(self):
  self.receipt['speaker']='spk_other';self.save()
  with self.assertRaises(ValueError):self.package()
  self.assertFalse((self.root/'output').exists())
 def test_test_audio_receipt_cannot_be_published(self):
  self.receipt['synthetic_fixture']=True;self.save()
  with self.assertRaises(ValueError):self.package()
 def test_changed_sample_cannot_be_published(self):
  (self.directory/'voice_test_f.wav').write_bytes(self.wav+b'changed')
  with self.assertRaises(ValueError):self.package()
 def test_missing_audition_review_rejected(self):
  self.entry['audition_reviewed']=False;self.save()
  with self.assertRaises(ValueError):self.package()
 def test_changed_tts_settings_rejected(self):
  self.receipt['tts_configuration_sha256']='a'*64;self.save()
  with self.assertRaises(ValueError):self.package()

if __name__=='__main__':unittest.main(verbosity=2)
