import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recheck_saved_audio as probe


class AudioRecheckTests(unittest.TestCase):
    def test_language_tags_removed_globally(self):
        expected='你好！很高兴和你聊天。'
        actual='<|zh|>你<en>好！<zh-CN>很高兴和你聊天。<|en|>'
        self.assertEqual(probe.cer(expected,actual)['cer'],0)
        self.assertEqual(probe.normalize_text('<eng>ＡＢＣ，１２３！</zh-Hans>'),'abc123')
        self.assertEqual(probe.cer('你好','你们')['cer'],.5)

    def test_resampling_preserves_duration_and_tone(self):
        import numpy as np
        samples=.2*np.sin(2*np.pi*1000*np.arange(48000)/48000)
        sent=probe.resample_to_16k(samples,48000)
        self.assertEqual(len(sent),16000)
        self.assertEqual(probe.audio_stats(samples,48000)['duration_s'],1)
        self.assertEqual(probe.audio_stats(sent,16000)['duration_s'],1)
        self.assertEqual(int(np.argmax(np.abs(np.fft.rfft(sent)))),1000)

    def test_dry_run_and_non_slurm_rejection_make_no_requests(self):
        with patch.object(probe,'transcribe') as network,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main([]),0)
            with patch.dict('os.environ',{},clear=True),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                probe.main(['--run','--expected-job-id','123'])
            network.assert_not_called()

    def test_interleaving_and_failures_are_persisted(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            output=Path(directory)/'results'
            answers=iter(['你好','你们',RuntimeError('ASR failed'),'你好','你好','你好'])
            def fake_transcribe(_):
                value=next(answers)
                if isinstance(value,Exception):raise value
                return value
            with patch.dict('os.environ',{'SLURM_JOB_ID':'123','SLURM_JOB_NODELIST':'node1'}),patch.object(probe,'prepare_input',return_value=(b'fake wav',{'expected':'你好'})),patch.object(probe,'transcribe',side_effect=fake_transcribe),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(probe.main(['--run','--expected-job-id','123','--output',str(output)]),1)
            result=json.loads((output/'result.json').read_text(encoding='utf-8'))
            self.assertEqual([r['variant'] for r in result['requests']],['baseline','candidate']*3)
            self.assertEqual(len(result['requests']),6)
            self.assertEqual(result['requests'][1]['cer'],.5)
            self.assertFalse(result['requests'][2]['success'])
            self.assertFalse(result['all_requests_succeeded'])
            self.assertEqual(result['origin_job'],'722987');self.assertEqual(result['current_job'],'123')


if __name__=='__main__':unittest.main()
