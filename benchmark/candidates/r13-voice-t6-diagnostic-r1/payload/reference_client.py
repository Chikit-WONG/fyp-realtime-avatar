"""Draft runtime request contract for the independently prepared T6 candidate.

No CLI and no automatic launch. The candidate entry/controller still require
a new independent qualification, source manifest and actual bound Slurm job.
"""
from __future__ import annotations
from pathlib import Path
import base64
import hashlib
import json
import re
import threading
import time
import httpx
import audition_runtime as original
import reference_contract as contract
import t6_plan_adapter as data_plan

PLAN_SHA = '0e9935ae5ca5579b946f9b443e392b2c3c974d80b21857fda0750a1f99d3348d'
COUNT = 16


def load_plan():
    root = Path(__file__).resolve().parent
    path = root / 'reference-plan.json'
    contract.need(contract.sha(path) == PLAN_SHA, 'T6 runtime plan bytes changed')
    study_raw = (root / 't6-study-plan.json').read_bytes()
    contract.need(hashlib.sha256(study_raw).hexdigest() == data_plan.PLAN_SHA256, 'original study plan changed')
    study = contract.read(root / 't6-study-plan.json')
    data_plan.validate_plan(study)
    plan = contract.read(path)
    validate_plan(plan, study)
    return plan


def validate_plan(plan, study):
    root = Path(__file__).resolve().parent
    contract.need(type(plan.get('schema')) is int and plan['schema'] == 1 and plan.get('phase') == 'references',
                  'wrong T6 reference phase')
    for key in ('registration_allowed', 'avatar_allowed', 'public_catalog_allowed'):
        contract.need(plan.get(key) is False, 'T6 does not authorize ' + key)
    contract.need(plan.get('no_automatic_retries') is True and plan.get('no_audio_transforms') is True,
                  'attempt or audio preservation policy changed')
    contract.need(plan.get('comparison_plan_sha256') == data_plan.PLAN_SHA256, 'study binding mismatch')
    rows = plan.get('attempts')
    contract.need(isinstance(rows, list) and len(rows) == COUNT, 'exactly 16 predeclared T6 requests required')
    sentences = {r['condition']: r['text'] for r in study['requests']}
    contract.need(plan.get('sentences') == sentences, 'condition text differs')
    for row, expected in zip(rows, study['requests']):
        request = dict(model='voxcpm2', input=expected['text'], voice='default',
                       response_format='wav', stream=False, seed=expected['seed'])
        want = dict(id=expected['id'], text_id=expected['condition'], direction=expected['direction'],
                    mode='reference', request=request)
        contract.need(row == want and type(row['request']['seed']) is int and row['request']['stream'] is False,
                      'request order, identity, seed, pure text or mode differs')
        contract.need(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['id']) is not None, 'invalid T6 identity')
    contract.need(len({r['id'] for r in rows}) == COUNT, 'duplicate T6 identity')
    refs = plan.get('references')
    contract.need(isinstance(refs, dict) and set(refs) == {'S1', 'R5'}, 'reference set differs')
    for direction, reference in refs.items():
        want = dict(path='reference-inputs/' + direction + '.wav',
                    sha256=study['references'][direction]['sha256'],
                    original_path=study['references'][direction]['path'],
                    transformed=False, registration_approved=False)
        contract.need(reference == want and reference['transformed'] is False and reference['registration_approved'] is False,
                      'original reference identity differs')
        p = data_plan.local_path(root, reference['path'])
        data_plan.check_reference_bytes(direction, p.read_bytes())
    contract.need(plan.get('old_S1_sha256') == study['references']['S1']['sha256'], 'S1 original identity differs')


def requests(plan=None):
    checked = load_plan()
    if plan is not None:
        contract.need(plan == checked, 'caller supplied a different runtime plan')
    plan = checked
    root = Path(__file__).resolve().parent
    result = []
    for row in plan['attempts']:
        reference = plan['references'][row['direction']]
        raw = data_plan.local_path(root, reference['path']).read_bytes()
        data_plan.check_reference_bytes(row['direction'], raw)
        request = dict(row['request'])
        request['ref_audio'] = 'data:audio/wav;base64,' + base64.b64encode(raw).decode('ascii')
        result.append((row['id'], json.dumps(request, sort_keys=True, separators=(',', ':'), ensure_ascii=True)))
    return tuple(result)


def phase_succeeded(result):
    return (isinstance(result, list) and len(result) == COUNT and
            all(isinstance(r, dict) and r.get('generation_response_complete') is True for r in result) and
            [r.get('attempt_id') for r in result] == [r['id'] for r in load_plan()['attempts']])


class ReferenceClient(original.AuditionClient):
    def __init__(self,output,omni_url,configuration_sha256,binding,deadline_epoch,*,synthetic_fixture=True):
        contract.validate_binding(binding)
        contract.need(type(synthetic_fixture) is bool,'fixture flag must be explicit boolean')
        contract.need(type(deadline_epoch) in (int,float) and 0<deadline_epoch-time.time()<=contract.SOFT_SECONDS,'invalid one-hour T6 deadline')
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
            reference_inputs=plan['references'],request_count=COUNT,scope='Private 16-request T6 phrase/order/seed diagnostic; no final voice approval.'))

    def _remaining(self):
        left=self.deadline-time.time()
        if not 0<left<=contract.SOFT_SECONDS:raise TimeoutError('expired or invalid T6 job deadline')
        return min(left,180)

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
