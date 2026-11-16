"""Two authorized registrations and fifteen original authenticated previews.

The old byte-capture helper is copied unchanged into this new deployment. No
design-reference endpoint, public activation, registration retry or audio repair
is exposed by this client. Actual model qualification belongs to the new entry.
"""
from __future__ import annotations
from pathlib import Path
import json
import re
import time
import audition_transport as transport
import trial_ownership as ownership
import dual_reference_adapter as a

class RegisteredTrial:
    def __init__(self, *, root, output, gateway_url, omni_url, token, assets, voice_cache, proxy_log,
                 configuration_sha256, binding, deadline_epoch, auth_raw, source_raw,
                 originals, converted, conversion_proofs, synthetic_fixture):
        self.binding = a.validate_binding(binding)
        a.need(type(synthetic_fixture) is bool, 'explicit fixture classification required')
        a.need(type(deadline_epoch) in (float,int) and 0 < deadline_epoch-time.time() <= a.SOFT_SECONDS, 'bounded independent deadline required')
        self.root = Path(root).resolve(strict=True)
        self.output = a.path_under(self.root, output)
        self.assets = a.path_under(self.root, assets)
        self.voice_cache = a.path_under(self.root, voice_cache)
        self.proxy_log = a.path_under(self.root, proxy_log)
        for name in (output, assets, voice_cache, proxy_log):
            a.need(name.startswith('state/'+self.binding['job']+'/'), 'job-owned paths required')
        a.need(self.assets.is_dir() and self.voice_cache.is_dir() and self.proxy_log.is_file(), 'owned assets/log must exist')
        a.need(set(converted) == set(conversion_proofs) == set(a.REFS), 'both prepared registration inputs required')
        self.authorization = a.authorize(auth_raw,source_raw,originals)
        for ref in a.REFS:
            a.validate_conversion(ref,originals[ref],converted[ref],conversion_proofs[ref])
        self.converted = dict(converted)
        self.proofs = json.loads(json.dumps(conversion_proofs))
        self.deadline = deadline_epoch
        self.fixture = synthetic_fixture
        self.gateway = transport.local_url(gateway_url)
        a.need(self.gateway != transport.local_url(omni_url), 'separate gateway and model endpoints required')
        self.transport = transport.AuditionClient(self.output,omni_url,gateway_url,token,self.assets,
            self.proxy_log,configuration_sha256,self.binding,deadline_epoch,synthetic_fixture=synthetic_fixture)
        self.config = configuration_sha256
        self._used = set()

    def close(self): self.transport.close()

    def _remaining(self):
        a.need(0 < self.deadline-time.time() <= a.SOFT_SECONDS, 'trial deadline expired')

    def _claim(self, row):
        self._remaining()
        a.need(row['id'] not in self._used, 'duplicate trial request')
        # Create the durable intention before sending HTTP. Uncertain outcomes
        # always require read-only reconciliation, never a new POST.
        transport.save(self.output/(row['id']+'.intent.json'),dict(row=row,binding=self.binding,epoch=time.time()))
        self._used.add(row['id'])

    def _proxy_reference(self, ref, speaker):
        a.need(ref in a.REFS and isinstance(speaker,str)
            and re.fullmatch(r'spk_[0-9a-f]{16}',speaker), 'invalid private proxy speaker')
        directory=a.path_under(self.voice_cache,speaker)
        meta_path=a.path_under(directory,'metadata.json')
        wav_path=a.path_under(directory,'reference.wav')
        a.need(meta_path.stat().st_size <= 16384 and wav_path.stat().st_size <= a.MAX_BYTES,
            'oversized private proxy reference')
        meta_raw=meta_path.read_bytes();raw=wav_path.read_bytes();meta=a.read_json(meta_raw)
        info=a.wav(raw,rate=24000)
        original=self.authorization['references'][ref]
        a.need(meta.get('id')==speaker and meta.get('builtin') is False and meta.get('prompt_text')==''
            and type(meta.get('duration')) in (int,float) and meta['duration']==round(info['seconds'],2)
            and info['frames']*2==original['frames'], 'proxy reference identity/text/full duration mismatch')
        return dict(speaker=speaker,metadata_sha256=a.sha(meta_raw),wav_sha256=a.sha(raw),measurement=info,
            original_reference_sha256=a.REFS[ref][0],normal_original_proxy_conversion=True,
            backend_prompt_text_omitted=True,full_length=True,quality_accepted=False)

    def _verify_voice(self, voice):
        vid,speaker,asset=voice['voice_id'],voice['speaker'],voice['asset_sha256']
        stored=a.path_under(self.assets,vid+'.json').read_bytes();meta=a.read_json(stored)
        a.need(a.sha(stored)==asset and meta.get('status')=='ready' and meta.get('spk_id')==speaker,
            'ready voice changed')
        a.need(a.sha(a.path_under(self.assets,vid+'.wav').read_bytes())==voice['registered_input_sha256'],
            'registered input changed')
        a.need(self._proxy_reference(voice['reference'],speaker)==voice['proxy_reference'],
            'stored proxy reference changed')

    def _register(self, row):
        ref, vid = row['reference'], row['voice_id']
        a.need(row == next(x for x in a.plan(self.binding)['registrations'] if x['reference']==ref), 'registration changed')
        self._claim(row)
        for suffix in ('.json','.request','.wav'):
            a.need(not a.path_under(self.assets,vid+suffix).exists(), 'registration already exists or uncertain')
        raw = self.converted[ref]
        attempt = self.output/row['id']
        body, response = self.transport._capture(attempt,self.gateway+row['route'],data=row['form'],
            files={'audio':('reference.wav',raw,'audio/wav')},authenticated=True)
        a.need(response['content_type'].split(';',1)[0] == 'application/json', 'registration response is not JSON')
        returned = a.read_json(body)
        stored = a.path_under(self.assets,vid+'.json').read_bytes()
        meta = a.read_json(stored)
        fingerprint = a.sha(raw+json.dumps([row['form']['name'],'zh',a.TEXTS[0]],ensure_ascii=False).encode())
        # The unchanged facade ignores the supplied speaker suggestion and
        # VoiceStore.create generates spk_<uuid16>; bind the actual response.
        expected_speaker = meta.get('spk_id')
        a.need(meta == returned and meta.get('voice_id') == vid and meta.get('status') == 'ready'
            and meta.get('lang') == 'zh' and meta.get('backend_mode') == 'reference'
            and meta.get('prompt_text') == a.TEXTS[0] and meta.get('source_fingerprint') == fingerprint
            and isinstance(expected_speaker,str) and re.fullmatch(r'spk_[0-9a-f]{16}',expected_speaker)
            and a.path_under(self.assets,vid+'.wav').read_bytes() == raw,
            'unchanged authenticated route returned mismatched ready asset')
        proxy_reference=self._proxy_reference(ref,expected_speaker)
        result = dict(reference=ref,voice_id=vid,speaker=expected_speaker,asset_sha256=a.sha(stored),
            proxy_reference=proxy_reference,
            original_reference_sha256=a.REFS[ref][0],registered_input_sha256=a.sha(raw),
            conversion_proof=self.proofs[ref],authorization_sha256=a.AUTH_SHA,
            registered_via_unchanged_authenticated_route=True,public=False,
            listening_review_complete=False,quality_accepted=False,synthetic_fixture=self.fixture,binding=self.binding)
        transport.save(attempt/'registration.json',result)
        return result

    def _preview(self, row, voice):
        a.need(row in a.plan(self.binding)['previews'] and row['voice_id'] == voice['voice_id'], 'preview outside plan')
        self._claim(row)
        vid, speaker, asset = voice['voice_id'],voice['speaker'],voice['asset_sha256']
        if vid == 'voice_native_default':
            a.need(a.sha(speaker.encode()) == asset and re.fullmatch(r'spk_[A-Za-z0-9_]{1,96}',speaker), 'builtin binding changed')
        else:
            self._verify_voice(voice)
        a.need(self.proxy_log.stat().st_size <= 64*1024*1024, 'oversized proxy log')
        before = self.proxy_log.read_bytes()
        a.need(not before or before.endswith(b'\n'), 'unfinished original proxy line')
        attempt = self.output/row['id']
        raw, response = self.transport._capture(attempt,self.gateway+row['route'],payload=row['json'],authenticated=True)
        a.need(response['content_type'].split(';',1)[0] in ('audio/wav','audio/x-wav'), 'preview is not WAV')
        info = a.wav(raw,minimum=.5)
        a.need(self.proxy_log.stat().st_size <= 64*1024*1024, 'oversized proxy log')
        after = self.proxy_log.read_bytes()
        a.need(after.startswith(before), 'proxy log replaced/truncated')
        section = after[len(before):]
        with (attempt/'proxy-original.log').open('xb') as f:f.write(section)
        completion = transport.proxy_completion(section,speaker,row['json']['text'])
        if vid != 'voice_native_default':
            self._verify_voice(voice)
        with (attempt/'audition.wav').open('xb') as f:f.write(raw)
        return dict(id=row['id'],reference=row['reference'],voice_id=vid,speaker=speaker,text=row['json']['text'],
            asset_sha256=asset,measurement=info,audio_sha256=a.sha(raw),synthesis_complete=True,
            original_proxy_completion=completion,proxy_original_LF_start=before.count(b'\n')+1,
            binding=self.binding,tts_configuration_sha256=self.config,synthetic_fixture=self.fixture,
            preview_original_preempt=True,seed_controlled=False,speed_change=False,ordinary_text_unchanged=True,
            listening_review_complete=False,quality_accepted=False)

    def run(self, planned, builtin_speaker):
        a.validate_plan(planned,self.binding)
        a.need(isinstance(builtin_speaker,str) and re.fullmatch(r'spk_[A-Za-z0-9_]{1,96}',builtin_speaker), 'actual builtin speaker required')
        lock = a.path_under(self.root,'state/'+self.binding['job']+'/registered-trial.lock')
        with ownership.phase_lock(lock):
            intent = a.path_under(self.root,'state/'+self.binding['job']+'/registered-trial.intent.json')
            transport.save(intent,dict(binding=self.binding,plan=planned,epoch=time.time()))
            voices = {'default':dict(voice_id='voice_native_default',speaker=builtin_speaker,asset_sha256=a.sha(builtin_speaker.encode()))}
            registrations, previews = [], []
            for row in planned['registrations']:
                try:
                    result = self._register(row)
                    voices[row['reference']] = result
                except Exception as exc:
                    result = dict(reference=row['reference'],voice_id=row['voice_id'],error_type=type(exc).__name__,
                        registered_via_unchanged_authenticated_route=False,synthetic_fixture=self.fixture,binding=self.binding)
                attempt=self.output/row['id'];attempt.mkdir(exist_ok=True)
                transport.save(attempt/'result.json',result);registrations.append(result)
            for row in planned['previews']:
                if row['reference'] not in voices:
                    result = dict(id=row['id'],synthesis_complete=False,skipped=True,
                        reason='registration_not_verified',synthetic_fixture=self.fixture,binding=self.binding)
                else:
                    try:result = self._preview(row,voices[row['reference']])
                    except Exception as exc:
                        result = dict(id=row['id'],synthesis_complete=False,error_type=type(exc).__name__,
                            synthetic_fixture=self.fixture,binding=self.binding)
                attempt=self.output/row['id'];attempt.mkdir(exist_ok=True)
                transport.save(attempt/'synthesis-receipt.json',result);previews.append(result)
            result = dict(binding=self.binding,registrations=registrations,previews=previews,
                passed=all(x['registered_via_unchanged_authenticated_route'] for x in registrations)
                    and all(x['synthesis_complete'] for x in previews),
                registered_attempts=sum(x.startswith('register-') for x in self._used),
                preview_attempts=sum(not x.startswith('register-') for x in self._used),
                synthetic_fixture=self.fixture,quality_accepted=False,public_catalog_activated=False,
                client_HTTP_retries=False,upstream_retry_behavior_verified_by_client=False,epoch=time.time())
            transport.save(self.output/'trial-results.json',result)
            return result
