"""References only: no gateway, no authentication, no voice registration."""
from __future__ import annotations
from pathlib import Path
import time
import httpx
import audition_runtime as original

class ReferenceClient(original.AuditionClient):
    def __init__(self,output,omni_url,configuration_sha256,binding,deadline_epoch,*,synthetic_fixture=True):
        self.omni_url=original.local_url(omni_url)
        if not original.SHA.fullmatch(configuration_sha256):raise ValueError('missing configuration binding')
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.config=configuration_sha256;self.binding=dict(binding);self.deadline=deadline_epoch
        self.synthetic_fixture=synthetic_fixture
        self._client=httpx.Client(trust_env=False,follow_redirects=False)
        original.save(self.output/'phase.json',dict(binding=self.binding,tts_configuration_sha256=self.config,
            synthetic_fixture=self.synthetic_fixture,epoch=time.time(),phase='references',
            gateway_started=False,registered=False,public_catalog_activated=False))

    def _capture(self,attempt,url,*,payload=None,data=None,files=None,authenticated=False):
        allowed=[original.reference_request(p,s) for p in original.PROFILES for s in (1001,1002,1003)]
        if (authenticated or data is not None or files is not None or payload not in allowed
                or url!=self.omni_url+'/v1/audio/speech'):
            raise ValueError('reference-only transport scope violated')
        return super()._capture(attempt,url,payload=payload)

    def register(self,*args,**kwargs):raise ValueError('registration requires a separately reviewed phase')
    def auditions(self,*args,**kwargs):raise ValueError('comparison requires separately reviewed registered assets')
