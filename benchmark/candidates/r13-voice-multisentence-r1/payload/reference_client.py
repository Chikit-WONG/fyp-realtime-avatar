"""24 predeclared private utterances; no registration or avatar mutation."""
from __future__ import annotations
from pathlib import Path
import base64, hashlib, json, re, threading, time
import httpx
import audition_runtime as original
import reference_contract as contract

PLAN_SHA='e3c7b61d1eaf25492634cc7f15eda132ae92e230671164fd74d82182926469c0'
COUNT=24
def load_plan():
    root=Path(__file__).resolve().parent
    path=root/'reference-plan.json'
    contract.need(contract.sha(path)==PLAN_SHA,'comparison plan bytes changed')
    plan=contract.read(path)
    contract.need(plan['schema']==1 and plan['phase']=='references','wrong reference phase')
    contract.need(plan['registration_allowed'] is False and plan['avatar_allowed'] is False,'experimental scope changed')
    rows=plan['attempts']
    contract.need(len(rows)==COUNT and len({r['id'] for r in rows})==COUNT,'24 unique predeclared requests required')
    expected={(t,d,m) for t in ('T1','T2','T3','T4','T5','T6') for d in ('S1','R5') for m in ('design','reference')}
    contract.need({(r['text_id'],r['direction'],r['mode']) for r in rows}==expected,'comparison cells changed')
    for r in rows:
        contract.need(re.fullmatch(r'[A-Za-z0-9-]{1,64}',r['id']) is not None,'invalid attempt identity')
        contract.need(type(r['request']['seed']) is int and r['request']['seed']==1001,'seed differs')
        contract.need(set(r['request'])=={'model','input','voice','response_format','stream','seed'},'unexpected base request')
        contract.need(r['request']['model']=='voxcpm2' and r['request']['voice']=='default' and r['request']['response_format']=='wav' and r['request']['stream'] is False,'unexpected request mode')
        text=plan['sentences'][r['text_id']]
        intended=plan['descriptions'][r['direction']]+text if r['mode']=='design' else text
        contract.need(r['request']['input']==intended,'target text differs')
    contract.need(set(plan['references'])=={'S1','R5'},'unexpected reference selection')
    for name,r in plan['references'].items():
        contract.need(r['path']=='reference-inputs/'+name+'.wav','reference path differs')
        p=root/r['path']
        contract.need(p.resolve().is_relative_to(root) and not p.is_symlink() and not p.parent.is_symlink(),'reference escapes frozen root')
        contract.need(p.stat().st_size<=4*1024*1024 and contract.sha(p)==r['sha256'],'reference bytes changed')
        info=original.wav_info(p.read_bytes(),5,30)
        contract.need(info['sample_rate']==48000,'original reference rate differs')
    return plan

def requests(plan=None):
    plan=load_plan() if plan is None else plan
    root=Path(__file__).resolve().parent;result=[]
    for row in plan['attempts']:
        request=dict(row['request'])
        if row['mode']=='reference':
            ref=plan['references'][row['direction']]
            raw=(root/ref['path']).read_bytes()
            contract.need(hashlib.sha256(raw).hexdigest()==ref['sha256'],'reference changed during request assembly')
            request['ref_audio']='data:audio/wav;base64,'+base64.b64encode(raw).decode('ascii')
        result.append((row['id'],json.dumps(request,sort_keys=True,separators=(',',':'),ensure_ascii=True)))
    return tuple(result)

def phase_succeeded(result):
    return (isinstance(result,list) and len(result)==COUNT and
        all(isinstance(r,dict) and r.get('generation_response_complete') is True for r in result) and
        [r.get('attempt_id') for r in result]==[r['id'] for r in load_plan()['attempts']])

class ReferenceClient(original.AuditionClient):
    def __init__(self,output,omni_url,configuration_sha256,binding,deadline_epoch,*,synthetic_fixture=True):
        plan=load_plan();prepared=requests(plan)
        self.omni_url=original.local_url(omni_url)
        if not original.SHA.fullmatch(configuration_sha256):raise ValueError('missing configuration binding')
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.config=configuration_sha256;self.binding=dict(binding);self.deadline=deadline_epoch
        self.synthetic_fixture=synthetic_fixture;self._plan=plan;self._requests=prepared
        self._next=0;self._started=False;self._active=False;self._phase_lock=threading.Lock()
        self._client=httpx.Client(trust_env=False,follow_redirects=False)
        original.save(self.output/'phase.json',dict(binding=self.binding,tts_configuration_sha256=self.config,
            synthetic_fixture=self.synthetic_fixture,epoch=time.time(),phase='references',plan_sha256=PLAN_SHA,
            gateway_started=False,registered=False,public_catalog_activated=False,old_S1_sha256=plan['old_S1_sha256'],
            reference_inputs=plan['references'],request_count=COUNT,scope='Private six-text design/reference diagnostic; no final voice approval.'))

    def _capture(self,attempt,url,*,payload=None,data=None,files=None,authenticated=False):
        if not self._active or self._next>=len(self._requests):raise ValueError('no active predeclared observation')
        name,serialized=self._requests[self._next]
        if (authenticated or data is not None or files is not None or payload!=json.loads(serialized)
                or url!=self.omni_url+'/v1/audio/speech' or Path(attempt)!=self.output/name):
            raise ValueError('reference-only transport scope or order violated')
        # Durable attempt directory/request log in the original transport prevents replay.
        self._next+=1
        return super()._capture(attempt,url,payload=payload)

    def references(self):
        if not self._phase_lock.acquire(blocking=False):raise ValueError('concurrent comparison phase')
        try:
            if self._started:raise ValueError('comparison phase already attempted')
            self._started=True;self._active=True;results=[]
            for index,(name,serialized) in enumerate(self._requests):
                request=json.loads(serialized);attempt=self.output/name;row=self._plan['attempts'][index]
                common=dict(attempt_id=name,attempt_index=index,text_id=row['text_id'],direction=row['direction'],mode=row['mode'],
                    profile_intent='female',seed=request['seed'],target_text=self._plan['sentences'][row['text_id']],
                    inline_reference_sha256=self._plan['references'][row['direction']]['sha256'] if row['mode']=='reference' else None,
                    request_sha256=hashlib.sha256(serialized.encode()).hexdigest(),plan_sha256=PLAN_SHA,
                    generation_response_complete=False,listening_review_complete=False,actual_gender_verified=False,
                    naturalness_improved=None,voice_stability_improved=None,synthetic_fixture=self.synthetic_fixture)
                try:
                    raw,receipt=self._capture(attempt,self.omni_url+'/v1/audio/speech',payload=request)
                    if receipt.get('content_type','').split(';',1)[0].strip().lower() not in ('audio/wav','audio/x-wav','application/octet-stream'):
                        raise ValueError('unexpected speech response content type')
                    measurement=original.wav_info(raw,.25,30)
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

    def register(self,*args,**kwargs):raise ValueError('registration is outside this experimental phase')
    def auditions(self,*args,**kwargs):raise ValueError('registered-voice auditions require a separately approved phase')
