import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from browser_metrics import sanitize_metric,browser_window
from test_candidate import call_without_io


class Body:
    def __init__(self,value):self.value=value
    async def stream(self):yield self.value


class BrowserMetricTests(unittest.TestCase):
    def test_no_transcript_audio_or_tokens_survive(self):
        value={'outcome':'complete','first_media_received_s':1.5,'transcript':'SECRET','token':'TOKEN','audio':'WAV',
               'audio_clock':'not an allowed enum TOKEN','packets':[{'frames':21,'audio':'WAV'}],
               'server_timings':{'first_media_s':1.4,'text':'SECRET'}}
        result=json.dumps(sanitize_metric(value))
        for secret in ('SECRET','TOKEN','WAV'):self.assertNotIn(secret,result)
        self.assertEqual(sanitize_metric(value)['packets'],[{'frames':21}])

    def test_packet_bound_and_nonfinite_values(self):
        with self.assertRaises(ValueError):sanitize_metric({'outcome':'complete','packets':[{}]*129})
        self.assertNotIn('elapsed_s',sanitize_metric({'outcome':'failed','elapsed_s':float('nan')}))

    def test_body_cap_and_session_auth_before_persist(self):
        import app
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,patch.object(app,'ROOT',Path(folder)),patch.object(app,'KEY','test'),patch.object(app,'lease',{'id':'own'}),patch.dict('os.environ',{'SLURM_JOB_ID':'123'}):
            with self.assertRaises(HTTPException) as caught:
                call_without_io(app.browser_metrics(Body(b'x'*65537),'Bearer test'))
            self.assertEqual(caught.exception.status_code,413)
            with self.assertRaises(HTTPException) as caught:
                call_without_io(app.browser_metrics(Body(json.dumps({'session':'other','metric':{'outcome':'complete'}}).encode()),'Bearer test'))
            self.assertEqual(caught.exception.status_code,409)
            with self.assertRaises(HTTPException) as caught:
                call_without_io(app.browser_metrics(Body(b'{}'),'Bearer wrong'))
            self.assertEqual(caught.exception.status_code,401)
            self.assertFalse((Path(folder)/'results').exists())
            answer=call_without_io(app.browser_metrics(Body(json.dumps({'session':'own','metric':{'outcome':'complete','reply':'SECRET','elapsed_s':1}}).encode()),'Bearer test'))
            self.assertTrue(answer['saved'])
            saved=(Path(folder)/'results/browser-metrics-123.jsonl').read_text()
            self.assertNotIn('SECRET',saved);self.assertNotIn('own',saved)

    def test_finish_releases_only_own_lease_and_rejects_reentry(self):
        import app
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,patch.object(app,'ROOT',Path(folder)),patch.object(app,'KEY','test'),patch.object(app,'lease',{'id':'own'}),patch.object(app,'turn_task',None),patch.object(app,'renderer_task',None),patch.dict('os.environ',{'SLURM_JOB_ID':'123'}):
            root=Path(folder);(root/'results').mkdir()
            (root/'results/browser-window-123.json').write_text(json.dumps({'job_id':'123','phase':'open','deadline_epoch':time.time()+60}))
            with self.assertRaises(HTTPException):call_without_io(app.finish_validation(app.SessionRequest(session='other'),'Bearer test'))
            self.assertEqual(app.lease['id'],'own')
            self.assertTrue(call_without_io(app.finish_validation(app.SessionRequest(session='own'),'Bearer test'))['released'])
            self.assertIsNone(app.lease);self.assertTrue((root/'results/browser-window-123.done').exists())
            with self.assertRaises(HTTPException):call_without_io(app.finish_validation(app.SessionRequest(session='own'),'Bearer test'))

    def test_window_wrong_job_and_expired_are_closed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            root=Path(folder);(root/'results').mkdir();file=root/'results/browser-window-123.json'
            for state in ({'job_id':'123','phase':'open','deadline_epoch':0},{'job_id':'124','phase':'open','deadline_epoch':time.time()+60}):
                file.write_text(json.dumps(state));self.assertFalse(browser_window(root,'123')['open'])


if __name__=='__main__':unittest.main()
