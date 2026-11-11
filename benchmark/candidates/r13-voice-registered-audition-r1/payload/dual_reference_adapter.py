"""Private S1/R5 trial contract. Authorization is not a listening verdict.

No allocation, model, network, registration, public catalog or mutable runtime
work occurs in this module. Its fixed authorization and original WAV hashes are
part of a future independently frozen deployment.
"""
from __future__ import annotations
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import struct
import time
import wave

AUTH_SHA = '443ae266163d8347fce3e329f0eaaaa9ae0086b06a84a5d78189ecea5e38257a'
SOURCE_SHA = '807b5f6b0eb06efbf99fe6931bb7300afdc3c8d7873d38f449eb0899d7d3f966'
MESSAGE_ID = '01a1ca48-91b3-78f2-a224-0cec03c9ea51'
REFS = {
    'S1': ('d448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978', 553004),
    'R5': ('72af53c4588b8203b0f41086599abba0c3e5277d40d1f6586c3989afd3966171', 506924),
}
TEXTS = (
    '早上好。别着急，我们先把今天最重要的一件事做好，剩下的慢慢来。',
    '你想先喝杯水，还是先聊聊今天的安排？',
    '明天下午三点半开会，预算是二百三十八元五角，记得提前十分钟到。',
    '今天辛苦了。没做好也没关系，我们休息一下，再一起想办法。',
    '做好小组项目，可以先确定目标，再把任务分给合适的人，最后定期一起检查进度，遇到问题及时沟通。',
)
SOFT_SECONDS = 3540
MAX_BYTES = 4 * 1024 * 1024
HEX = re.compile(r'[0-9a-f]{64}\Z')

def need(value, message):
    if not value: raise ValueError(message)

def sha(raw): return hashlib.sha256(raw).hexdigest()

def read_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            need(k not in result, 'duplicate JSON key')
            result[k] = v
        return result
    return json.loads(raw, object_pairs_hook=pairs)

def path_under(root, relative):
    root = Path(root)
    need(root.is_absolute() and root.resolve() == root, 'real absolute root required')
    rel = Path(relative)
    need(isinstance(relative, str) and relative and not rel.is_absolute() and '..' not in rel.parts,
         'contained relative path required')
    need(':' not in relative and '\\' not in relative, 'portable relative path required')
    for part in (root, *root.parents):
        s = part.lstat()
        need(not stat.S_ISLNK(s.st_mode) and not getattr(s, 'st_file_attributes', 0) & 0x400,
             'linked/reparse root forbidden')
    p = root
    for component in rel.parts:
        p = p / component
        if p.exists() or p.is_symlink():
            s = p.lstat()
            need(not stat.S_ISLNK(s.st_mode) and not getattr(s, 'st_file_attributes', 0) & 0x400,
                 'linked/reparse input forbidden')
    need(p.resolve().is_relative_to(root), 'path escapes root')
    return p

def validate_binding(binding):
    need(type(binding) is dict and set(binding) == {'job','reservation','payload_sha256','qualification_sha256'},
         'exact four-field binding required')
    need(isinstance(binding['job'], str) and re.fullmatch(r'[1-9][0-9]{0,9}', binding['job']), 'invalid job')
    need(isinstance(binding['reservation'], str) and re.fullmatch(r'r-[0-9a-f]{32}', binding['reservation']), 'invalid reservation')
    for k in ('payload_sha256','qualification_sha256'):
        need(isinstance(binding[k], str) and HEX.fullmatch(binding[k]), 'invalid binding hash')
    return copy.deepcopy(binding)

def wav(raw, *, rate=None, minimum=5, maximum=30):
    need(type(raw) is bytes and 44 <= len(raw) <= MAX_BYTES and raw[:4] == b'RIFF' and raw[8:12] == b'WAVE', 'bounded WAV required')
    need(struct.unpack('<I', raw[4:8])[0] + 8 == len(raw), 'incomplete/trailing WAV')
    with wave.open(io.BytesIO(raw), 'rb') as w:
        n, sr = w.getnframes(), w.getframerate()
        need(w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getcomptype() == 'NONE', 'mono PCM16 required')
        need(sr in (16000,24000,48000) and (rate is None or sr == rate) and minimum <= n/sr <= maximum, 'rate/duration mismatch')
        pcm = w.readframes(n)
        need(len(pcm) == 2*n, 'truncated PCM')
    return dict(sample_rate=sr, frames=n, seconds=n/sr, pcm_sha256=sha(pcm), sha256=sha(raw), bytes=len(raw))

def authorize(auth_raw, source_raw, originals):
    need(sha(auth_raw) == AUTH_SHA and sha(source_raw) == SOURCE_SHA, 'actual authorization source changed')
    a = read_json(auth_raw); read_json(source_raw)
    need(a['actual_user_message_id'] == MESSAGE_ID and a['reference_ids'] == ['S1','R5'], 'wrong trial authorization')
    need(a['private_registration_authorized'] is True and a['five_sentence_audition_authorized'] is True, 'trial not authorized')
    need(a['production_activation_authorized'] is False and a['audible_quality_accepted'] is False and a['agent_heard_audio'] is False,
         'trial must not fabricate quality approval')
    need(a['budget_override'] is False and a['final_preferred_voice'] is None, 'unexpected final choice or budget override')
    need(type(originals) is dict and set(originals) == set(REFS), 'both exact original references required')
    result = {}
    for ref, (expected, size) in REFS.items():
        raw = originals[ref]
        need(type(raw) is bytes and len(raw) == size and sha(raw) == expected, 'original reference differs: '+ref)
        result[ref] = wav(raw, rate=48000)
    return dict(authorization_sha256=AUTH_SHA, user_source_sha256=SOURCE_SHA, actual_message_id=MESSAGE_ID,
                references=result, private_trial_authorized=True, listening_review_complete=False,
                production_activation_authorized=False, final_preferred_voice=None)

def voice_id(ref, binding):
    validate_binding(binding); need(ref in REFS, 'unapproved reference')
    return 'voice_r13_'+binding['job']+'_'+ref.lower()+'_'+REFS[ref][0][:8]

def display_name(ref):
    need(ref in REFS, 'unapproved reference')
    return 'r13 '+ref+' private trial'

def plan(binding):
    binding = validate_binding(binding)
    registrations = [dict(id='register-'+ref, reference=ref, voice_id=voice_id(ref,binding),
        method='POST', route='/internal/voices/'+voice_id(ref,binding),
        form=dict(name=display_name(ref),lang='zh',prompt_text=TEXTS[0])) for ref in REFS]
    previews = []
    for alias in ('default','S1','R5'):
        vid = 'voice_native_default' if alias == 'default' else voice_id(alias,binding)
        for number, text in enumerate(TEXTS, 1):
            previews.append(dict(id=alias+'-T'+str(number),reference=alias,voice_id=vid,
                method='POST',route='/internal/voices/'+vid+'/preview',json=dict(text=text)))
    return dict(schema='registered-two-reference-trial-v1',binding=binding,authorization_sha256=AUTH_SHA,
                registrations=registrations,previews=previews,registration_attempt_limit=2,preview_attempt_limit=15,
                no_retry=True,seed_controlled=False,descriptions_in_preview=False,production_activation=False,
                quality_accepted=False,full_avatar_qualification_inherited=False)

def validate_plan(value, binding):
    need(value == plan(binding), 'mutated or expanded trial plan')
    return copy.deepcopy(value)

def validate_conversion(ref, original, converted, proof):
    need(ref in REFS and sha(original) == REFS[ref][0] and len(original) == REFS[ref][1], 'unapproved conversion input')
    before, after = wav(original, rate=48000), wav(converted, rate=16000)
    need(after['frames'] * 3 == before['frames'], 'registration conversion changed full duration')
    expected = dict(reference=ref,original_sha256=sha(original),converted_sha256=sha(converted),
                    original_frames=before['frames'],converted_frames=after['frames'],original_rate=48000,converted_rate=16000,
                    authorization_sha256=AUTH_SHA,full_length=True,crop=False,denoise=False,fade=False,
                    gain_change=False,speed_change=False,agent_listened=False,quality_accepted=False)
    need(type(proof) is dict and all(proof.get(k) == v and type(proof.get(k)) is type(v) for k,v in expected.items()),
         'conversion proof mismatch')
    need(proof.get('exit') == 0 and type(proof.get('exit')) is int and isinstance(proof.get('ffmpeg_sha256'),str) and HEX.fullmatch(proof['ffmpeg_sha256']),
         'successful bound conversion required')
    return after

def validate_ready(root, ready, binding, frozen, qualification_raw, environ, scope):
    validate_binding(binding)
    need(type(ready) is dict and ready.get('binding') == binding, 'ready binding mismatch')
    need(sha(qualification_raw) == binding['qualification_sha256'], 'qualification hash mismatch')
    q = read_json(qualification_raw)
    need(q.get('passed') is True and q.get('gpu_used') is False and q.get('phase') == 'registered_auditions', 'fresh registration qualification required')
    need(q.get('payload_sha256') == binding['payload_sha256'] == frozen.get('payload_sha256'), 'source binding mismatch')
    for flag in ('whole_module_compile','actual_module_imports','CPU_HTTP_WebRTC','entry','source_models','allocator','TTS_libraries','VAD','independent_final_audit'):
        need(q.get(flag) is True, 'missing qualification '+flag)
    for env_key, key in (('SLURM_JOB_ID','job'),('DH_RESERVATION','reservation'),('DH_PAYLOAD_SHA256','payload_sha256'),('DH_QUALIFICATION_SHA256','qualification_sha256')):
        need(environ.get(env_key) == binding[key], 'environment binding mismatch')
    need(scope.get('scope_verified') is True and scope.get('job') == binding['job'] and scope.get('slurm_step') == 'batch'
         and scope.get('node') == ready.get('node') and ready.get('step') == 'batch', 'actual job/node/batch required')
    for flag in ('service_ready','owned_gpu_admission','private_cache_verified','budget_reserved'):
        need(ready.get(flag) is True, 'missing runtime gate '+flag)
    need(type(ready.get('deadline_epoch')) in (int,float) and 0 < ready['deadline_epoch']-time.time() <= SOFT_SECONDS, 'invalid one-hour deadline')
    prefix = 'state/'+binding['job']+'/'
    for field in ('assets','voice_cache','proxy_log','tts_configuration_path'):
        name = ready.get(field)
        need(type(name) is str and name.startswith(prefix), 'unowned runtime path')
        need(path_under(root,name).exists(), 'missing owned runtime path')
    need(sha(path_under(root,ready['tts_configuration_path']).read_bytes()) == ready.get('tts_configuration_sha256'), 'TTS configuration changed')
    return binding
