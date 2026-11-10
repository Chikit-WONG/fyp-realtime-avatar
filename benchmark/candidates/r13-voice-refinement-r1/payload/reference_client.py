"""Six predeclared female reference observations, retaining every full response."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,threading,time
import httpx
import audition_runtime as original
import reference_contract as contract

PLAN_SHA='966059f7b13f31395e171b1f74c2ecf22faaaeed45d501b95aeb966a104bb9f5'
def load_plan():
    path=Path(__file__).resolve().parent/'reference-plan.json'
    contract.need(contract.sha(path)==PLAN_SHA,'reference plan bytes changed')
    plan=contract.read(path)
    contract.need(plan['schema']==1 and plan['phase']=='references','wrong reference phase')
    rows=plan['attempts']
    contract.need(len(rows)==6 and len({r['id'] for r in rows})==6,'six unique observations required')
    return plan

class ReferenceClient(original.AuditionClient):
    def __init__(self,output,omni_url,configuration_sha256,binding,deadline_epoch,*,synthetic_fixture=True):
        plan=load_plan()
        self.omni_url=original.local_url(omni_url)
        if not original.SHA.fullmatch(configuration_sha256):raise ValueError('missing configuration binding')
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.config=configuration_sha256;self.binding=dict(binding);self.deadline=deadline_epoch
        self.synthetic_fixture=synthetic_fixture
        self._requests=tuple((r['id'],json.dumps(r['request'],sort_keys=True,separators=(',',':'),ensure_ascii=True)) for r in plan['attempts'])
        self._next=0;self._started=False;self._active=False;self._phase_lock=threading.Lock()
        self._client=httpx.Client(trust_env=False,follow_redirects=False)
        original.save(self.output/'phase.json',dict(binding=self.binding,tts_configuration_sha256=self.config,
            synthetic_fixture=self.synthetic_fixture,epoch=time.time(),phase='references',plan_sha256=PLAN_SHA,
            gateway_started=False,registered=False,public_catalog_activated=False,old_S1_sha256=plan['old_S1_sha256']))

    def _capture(self,attempt,url,*,payload=None,data=None,files=None,authenticated=False):
        if not self._active or self._next>=len(self._requests):raise ValueError('no active predeclared observation')
        name,serialized=self._requests[self._next]
        if (authenticated or data is not None or files is not None or payload!=json.loads(serialized)
                or url!=self.omni_url+'/v1/audio/speech' or Path(attempt)!=self.output/name):
            raise ValueError('reference-only transport scope or order violated')
        # Consume before HTTP, including failed/partial attempts. There is no retry.
        self._next+=1
        return super()._capture(attempt,url,payload=payload)

    def references(self):
        if not self._phase_lock.acquire(blocking=False):raise ValueError('concurrent reference phase')
        try:
            if self._started:raise ValueError('reference phase already attempted')
            self._started=True;self._active=True;results=[]
            for index,(name,serialized) in enumerate(self._requests):
                request=json.loads(serialized);attempt=self.output/name
                common=dict(attempt_id=name,attempt_index=index,profile_intent='female',seed=request['seed'],
                    request_sha256=hashlib.sha256(serialized.encode()).hexdigest(),plan_sha256=PLAN_SHA,
                    generation_response_complete=False,listening_review_complete=False,actual_gender_verified=False,
                    naturalness_improved=None,voice_stability_improved=None,synthetic_fixture=self.synthetic_fixture)
                try:
                    raw,receipt=self._capture(attempt,self.omni_url+'/v1/audio/speech',payload=request)
                    if receipt.get('content_type','').split(';',1)[0].strip().lower() not in ('audio/wav','audio/x-wav','application/octet-stream'):
                        raise ValueError('unexpected reference response content type')
                    measurement=original.wav_info(raw,5,30)
                    with (attempt/'reference.wav').open('xb') as f:f.write(raw)
                    result=dict(common,sha256=hashlib.sha256(raw).hexdigest(),measurement=measurement,generation_response_complete=True)
                except Exception as e:
                    result=dict(common,error_type=type(e).__name__,error=str(e))
                attempt.mkdir(exist_ok=True)
                original.save(attempt/'result.json',result);results.append(result)
            original.save(self.output/'reference-results.json',results)
            return results
        finally:
            self._active=False;self._phase_lock.release()

    def register(self,*args,**kwargs):raise ValueError('registration requires a separately reviewed phase')
    def auditions(self,*args,**kwargs):raise ValueError('comparison requires separately reviewed registered assets')
