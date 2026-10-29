import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from readiness import components_ready, warmup_state


def call_without_io(coroutine):
    # Session acquisition has no suspending I/O. Avoid Windows socketpair/event
    # loop creation in the restricted local runner; fail if that assumption changes.
    try:
        yielded=coroutine.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coroutine.close()
    raise AssertionError('Unexpected asynchronous I/O: '+repr(yielded))


class ReadinessTests(unittest.TestCase):
    def test_missing_corrupt_wrong_job_and_incomplete_never_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'results').mkdir()
            marker=root/'results/warmup-ready-123.json'
            self.assertFalse(warmup_state(root,'123')['ready'])
            for value in ('broken',json.dumps({'job_id':'456','success':True,'completed_stages':['text','audio']}),
                          json.dumps({'job_id':'123','success':True,'completed_stages':['text']})):
                marker.write_text(value)
                self.assertFalse(warmup_state(root,'123')['ready'])
            marker.write_text(json.dumps({'job_id':'123','success':True,'completed_stages':['text','audio']}))
            self.assertTrue(warmup_state(root,'123')['ready'])
            self.assertFalse(warmup_state(root,'123',gateway_instance='new-process')['ready'])

    def test_http_success_does_not_override_loading(self):
        ready=SimpleNamespace(status_code=200,json=lambda:{'ready':True})
        loading=SimpleNamespace(status_code=200,json=lambda:{'ready':False})
        self.assertTrue(components_ready([ready]*4))
        self.assertFalse(components_ready([ready,loading]))
        self.assertFalse(components_ready([ready,RuntimeError('offline')]))

    def test_warmup_session_is_authenticated_and_loopback_only(self):
        import app
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as folder, patch.object(app,'ROOT',Path(folder)), patch.object(app,'KEY','test'), patch.object(app,'lease',None), patch.dict('os.environ',{'FYP_REQUIRE_WARMUP':'1','SLURM_JOB_ID':'123'}):
            local=SimpleNamespace(client=SimpleNamespace(host='127.0.0.1'))
            remote=SimpleNamespace(client=SimpleNamespace(host='10.0.0.1'))
            for request,header,authorization,expected in [(local,'','Bearer test',503),(remote,'1','Bearer test',503),(local,'1','Bearer wrong',401)]:
                with self.assertRaises(HTTPException) as caught:
                    call_without_io(app.session(request,authorization,header))
                self.assertEqual(caught.exception.status_code,expected)
            acquired=call_without_io(app.session(local,'Bearer test','1'))
            self.assertIn('id',acquired)

    def test_component_wait_does_not_confuse_http_loading_with_failure(self):
        from startup_warmup import wait_components
        states=iter([{'job_id':'123','variant':'liveact','busy':False,'ready':False},
                     {'job_id':'123','variant':'liveact','busy':False,'ready':True}])
        client=SimpleNamespace(json=lambda *args,**kwargs:next(states))
        with patch('startup_warmup.time.sleep') as pause:
            wait_components(client,'123')
            pause.assert_called_once_with(2)

    def test_component_wait_rejects_busy_and_times_out(self):
        from startup_warmup import wait_components
        from warmup_probe import ProbeError
        state={'job_id':'123','variant':'liveact','busy':True,'ready':True}
        client=SimpleNamespace(json=lambda *args,**kwargs:state)
        with self.assertRaises(ProbeError):wait_components(client,'123')
        state.update(busy=False,ready=False)
        with patch('startup_warmup.time.monotonic',side_effect=[0,181]),self.assertRaises(ProbeError):
            wait_components(client,'123')


if __name__=='__main__':unittest.main()
