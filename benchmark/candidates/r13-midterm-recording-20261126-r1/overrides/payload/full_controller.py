"""One new bounded allocation; reviewed voices, full avatar and original recordings.

No registration or audition POST is issued here. Every container and service is
an owned process group, including failed startup probes and the recorder.
"""
from __future__ import annotations
from datetime import datetime
import ipaddress
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_contract as c
import demo_assets
import host_step_launch
import process_owner


def reviewed_parameters(origin, environments):
    """Compare synthesis controls, not job-specific ports/cache directories."""
    excluded = {'VOXCPM_OMNI_PORT', 'VOXCPM_PORT', 'VOXCPM_OMNI_BASE_URL',
                'TTS_BASE_URL', 'HI_TTS_BASE_URL'}
    result = {}
    for old_role, role in [('environment', 'voxcpm-omni'),
                           ('proxy_environment', 'voxcpm-tts'),
                           ('gateway_environment', 'engine')]:
        wanted = {k: v for k, v in origin[old_role].items()
                  if (k.startswith(('VOXCPM_', 'TTS_', 'DH_TTS_', 'HI_TTS_'))
                      and k not in excluded)}
        actual = environments[role]
        for key, value in wanted.items():
            c.need(actual.get(key) == value, 'reviewed TTS parameter changed: '+role+'/'+key)
        result[role] = wanted
    return result


class FullRun:
    def __init__(self, binding, base):
        c.validate_binding(binding)
        self.binding, self.base = binding, base
        self.job = binding['job']
        self.root = c.ROOT/'state'/self.job
        self.root.mkdir(exist_ok=False)
        self.state = self.root/'full'
        self.children, self.logs, self.services = [], [], {}
        self.network = None
        self.deadline = time.time() + c.SOFT_SECONDS
        self.stopping = False
        self.token = secrets.token_urlsafe(48)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.events = self.root/'controller-events.jsonl'

    def event(self, phase, **data):
        row = dict(data, phase=phase)
        row.setdefault('epoch', time.time())
        with self.events.open('a', encoding='utf8') as f:
            f.write(json.dumps(row)+'\n')

    def alive(self):
        c.need(not self.stopping and time.time() < self.deadline, 'full demo stop/deadline')
        c.need(not (self.root/'stop').exists(), 'owned stop requested')
        if self.state.is_dir():
            self.base.record_memory(self.state)
        for name, process in self.services.items():
            c.need(process.poll() is None, 'owned service exited: '+name)

    def launch(self, name, command, env, *, service=False, release=None, separate_stderr=False):
        self.alive()
        log = (self.root/(name+'.log')).open('xb'); self.logs.append(log)
        err = subprocess.STDOUT
        if separate_stderr:
            err = (self.root/(name+'.stderr')).open('xb'); self.logs.append(err)
        if release:
            self.network.release(release)
        child = subprocess.Popen(command, env=env, stdout=log,
                                 stderr=err, start_new_session=True)
        self.children.append((name, child))
        if service:
            self.services[name] = child
        c.save(self.root/(name+'-launch.json'), dict(
            name=name, pid=child.pid, command=command, binding=self.binding,
            service=service, epoch=time.time(), environment_secrets_logged=False))
        return child

    def task(self, name, command, env, seconds, *, separate_stderr=False):
        child = self.launch(name, command, env, separate_stderr=separate_stderr)
        until = min(self.deadline, time.time()+seconds)
        while child.poll() is None:
            self.alive()
            c.need(time.time() < until, name+' timed out')
            time.sleep(.2)
        c.save(self.root/(name+'-exit.json'), dict(exit=child.returncode, epoch=time.time()))
        c.need(child.returncode == 0, name+' failed; raw log retained')
        return child

    def env(self, role, cpu=False):
        env = self.base.env_for(role, self.ordered, self.private, self.turn_user, self.turn_secret)
        env.update(self.effective)
        env.update(DH_RESERVATION=self.binding['reservation'],
                   DH_PAYLOAD_SHA256=self.binding['payload_sha256'],
                   DH_QUALIFICATION_SHA256=self.binding['qualification_sha256'])
        if cpu:
            env['CUDA_VISIBLE_DEVICES'] = ''
        if role == 'engine':
            env['DH_INTERNAL_API_KEY'] = self.token
            env['DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256'] = demo_assets.TTS_ORIGIN_SHA
        if role == 'turn':
            env['LD_LIBRARY_PATH'] = str(c.OLD/'turn/root/usr/lib/x86_64-linux-gnu')
        return env

    def command(self, role, body, *, cpu=False, env=None):
        args, host = self.base.base_command(role, self.job, env or self.env(role, cpu), not cpu)
        return args+body, host

    def request(self, role, path):
        url = 'http://127.0.0.1:'+str(self.base.PORTS[role])+path
        with self.opener.open(url, timeout=3) as response:
            raw = response.read(1024*1024+1)
            c.need(response.status == 200 and len(raw) <= 1024*1024, 'invalid health response')
            return json.loads(raw)

    def ready(self, role, path, seconds, predicate):
        end = min(self.deadline, time.time()+seconds)
        while time.time() < end:
            self.alive()
            try:
                data = self.request(role, path)
                if predicate(data):
                    proof = dict(body=data, role=role, path=path, epoch=time.time())
                    self.event('service-ready', **proof)
                    return proof
            except (OSError, ValueError):
                pass
            time.sleep(1)
        raise TimeoutError(role+' readiness deadline')

    def admit(self):
        import slurm_identity
        for name, key in [('SLURM_JOB_ID', 'job'), ('DH_RESERVATION', 'reservation'),
                          ('DH_PAYLOAD_SHA256', 'payload_sha256'),
                          ('DH_QUALIFICATION_SHA256', 'qualification_sha256')]:
            c.need(os.environ.get(name) == self.binding[key], 'job environment mismatch '+name)
        frozen = c.sources(c.ROOT, [__file__, c.__file__, demo_assets.__file__,
                                    process_owner.__file__, self.base.__file__])
        c.qualification(c.ROOT, frozen, self.binding)
        c.execution_freeze(c.ROOT, frozen)
        c.external_sources(c.ROOT)
        observation = slurm_identity.collect()
        c.save(self.root/'host-nss-identity.json', observation)
        slurm_identity.validate(observation)
        proc = subprocess.run(['scontrol', 'show', 'job', self.job, '--oneliner'],
                              capture_output=True, timeout=15)
        (self.root/'host-job-query.stdout').write_bytes(proc.stdout)
        (self.root/'host-job-query.stderr').write_bytes(proc.stderr)
        c.need(proc.returncode == 0, 'host job query failed')
        fields = c.validate_job(proc.stdout.decode(), self.binding, socket.gethostname(), True)
        slurm_identity.validate_scheduler_fields(fields)
        self.deadline = datetime.fromisoformat(fields['StartTime']).timestamp()+c.SOFT_SECONDS
        observed = dict(os.environ); step = observed.pop('SLURM_STEP_ID', None)
        c.need(step in (None, 'batch'), 'not the bound batch step')
        self.effective, self.scope = host_step_launch.capture(observed)
        c.need(self.scope.get('scope_verified') is True and
               self.scope.get('source') == 'actual_scontrol_batch_step' and
               self.scope.get('slurm_step') == 'batch', 'actual batch not verified')
        c.save(self.root/'job-launch.json', dict(binding=self.binding, fields=fields,
                                                scope=self.scope, epoch=time.time()))
        models = self.base.b.model_check()
        c.need(models == 95, 'model path/config admission failed')
        c.save(self.root/'models.json', dict(verified_files=models, weights_rehashed=False))
        self.base.init_state(self.state)
        demo_assets.seed(c.ROOT, self.state)
        self.ordered = ['', '', '']  # CPU-only admission, before any GPU identity call.
        self.private = socket.gethostbyname(socket.gethostname())
        c.need(ipaddress.ip_address(self.private).is_private and
               not ipaddress.ip_address(self.private).is_loopback, 'non-private node IP')
        self.turn_user, self.turn_secret = 'full-'+secrets.token_hex(8), secrets.token_urlsafe(24)
        env = self.env('engine', True); env['DH_SCHEDULER_ACCESS'] = '1'
        args, host = self.command('engine', [str(c.OLD/'conda/engine/bin/python'),
            '-I', '-B', str(c.ROOT/'payload/slurm_runtime_probe.py')], cpu=True, env=env)
        self.task('scheduler-access-check', args, host, 60)
        proof = c.read(self.root/'scheduler-access-runtime.json')
        c.need(proof.get('passed') is True and proof.get('binding') == self.binding,
               'actual container scheduler/NSS probe failed')
        self.event('normal-nss-and-scheduler-admitted-before-GPU')
        args, host = self.command('liveact', [str(c.OLD/'conda/liveact/bin/python'),
            '-I', '-B', str(c.ROOT/'payload/compile_cache.py'), '--check-container'], cpu=True)
        self.task('compile-cache-check', args, host, 60)
        cache_proof = c.read(self.state/'compile-cache-admission.json')
        c.need(cache_proof.get('passed') is True and cache_proof.get('binding') == self.binding
               and cache_proof.get('phase') == 'admission' and cache_proof.get('GPU_API_calls') == 0,
               'actual local compile cache admission failed')
        self.event('local-compile-cache-admitted-before-GPU', proof=cache_proof)
        args, host = self.command('voxcpm-omni', [str(c.OLD/'conda/voxcpm-omni/bin/python'),
            '-I', '-B', str(c.ROOT/'payload/compile_cache.py'), '--check-container', 'voxcpm-omni'], cpu=True)
        self.task('tts-compile-cache-check', args, host, 60)
        tts_cache = c.read(self.state/'compile-cache-admission-voxcpm-omni.json')
        c.need(tts_cache.get('passed') is True and tts_cache.get('binding') == self.binding
               and tts_cache.get('phase') == 'admission' and tts_cache.get('role') == 'voxcpm-omni'
               and tts_cache.get('GPU_API_calls') == 0, 'actual TTS compile cache admission failed')
        self.event('tts-local-compile-cache-admitted-before-GPU', proof=tts_cache)
        self.browser_admission()
        self.ordered = self.base.identity(self.job, self.state, self.task)
        self.network = self.base.net.PortLease()
        self.base.PORTS.update(self.network.ports)
        self.base.RELAY_MIN, self.base.RELAY_MAX = self.network.relay_min, self.network.relay_max
        c.save(self.root/'network-plan.json', self.network.public())
        self.alive()

    def tts_admission(self):
        path = c.ROOT/'reviewed-tts-origin-r1/configuration.json'
        c.need(c.sha(path) == demo_assets.TTS_ORIGIN_SHA, 'audition configuration origin changed')
        environments = {r: self.env(r) for r in ('voxcpm-omni', 'voxcpm-tts', 'engine')}
        parameters = reviewed_parameters(c.read(path), environments)
        env = self.env('voxcpm-omni', True)
        # Actual allocated-driver visibility for dynamic linking; CUDA stays uninitialized.
        args, host = self.base.base_command('voxcpm-omni', self.job, env, True)
        self.task('tts-link-check', args+[str(c.OLD/'conda/voxcpm-omni/bin/python'),
            '-B', str(c.ROOT/'payload/tts_link_probe.py')], host, 120)
        proof = c.read(self.state/'tts-link-runtime.json')
        c.need(proof['passed'] and not proof['cuda_initialized'], 'actual sampling artifact check failed')
        c.save(self.root/'tts-configuration.json', dict(
            reviewed_origin_sha256=demo_assets.TTS_ORIGIN_SHA, matched_parameters=parameters,
            runtime_environments={r: process_owner.safe_environment(e) for r, e in environments.items()},
            sampling=proof, original_authentication=True, credentials_logged=False,
            new_registration_requests=0, audition_preview_requests=0,
            new_job_source_and_qualification_not_inherited=True))

    def service(self, name, body=None, cpu=False):
        role = 'engine' if name == 'turn' else name
        if body is None:
            body = c.read(c.OLD/'upstream-default-services.json')[role]['entrypoint']
        env = self.env(name, cpu)
        args, host = self.command(role, body, cpu=cpu, env=env)
        return self.launch(name, args, host, service=True, release=name)

    def renderer_device_access(self):
        command = [str(c.OLD/'conda/liveact/bin/python'), '-I', '-B',
                   str(c.ROOT/'payload/renderer_device_access.py')]
        args, host = self.command('liveact', command)
        self.task('renderer-device-access', args, host, 90)

    def backends(self):
        b = self.base
        conf = self.state/'turn.conf'
        conf.write_text('\n'.join([
            'listening-ip='+self.private, 'relay-ip='+self.private,
            'listening-port='+str(b.PORTS['turn']), 'relay-threads=1',
            'min-port='+str(b.RELAY_MIN), 'max-port='+str(b.RELAY_MAX),
            'realm=dh041-hpc3', 'lt-cred-mech', 'user='+self.turn_user+':'+self.turn_secret,
            'no-cli', 'no-tls', 'no-dtls', 'no-tcp-relay', 'allowed-peer-ip='+self.private,
            'denied-peer-ip=0.0.0.0-255.255.255.255', 'no-multicast-peers',
            'no-software-attribute', 'log-file='+str(self.state/'turn-server.log'),
            'pidfile='+str(self.state/'turn-server.pid')])+'\n')
        conf.chmod(0o600)
        self.service('turn', [str(c.OLD/'turn/root/usr/bin/turnserver'), '-c', str(conf)], True)
        self.service('llm')
        self.ready('llm', '/v1/models', 1200,
                   lambda d: any(x.get('id') == 'gemma-4-26B-A4B-it' for x in d.get('data', [])))
        args, host = self.command('warmup', c.read(c.OLD/'upstream-default-services.json')['warmup']['entrypoint'], cpu=True)
        self.task('llm-warmup', args, host, 650)
        self.service('voxcpm-omni')
        self.ready('voxcpm-omni', '/v1/models', 900,
                   lambda d: any(x.get('id') == 'voxcpm2' for x in d.get('data', [])))
        restored = self.request('voxcpm-omni', '/v1/audio/voices')
        rows = restored.get('voices', [])
        c.need(isinstance(rows, list) and all(isinstance(x, str) for x in rows), 'voice list schema changed')
        names = set(rows)
        c.need(demo_assets.SPEAKERS <= names, 'persisted speakers were not restored; do not re-register')
        c.save(self.root/'restored-speakers.json', dict(response=restored,
            required=sorted(demo_assets.SPEAKERS), no_registration_POST=True))
        self.service('voxcpm-tts', cpu=True)
        self.ready('voxcpm-tts', '/info', 180, lambda d: d.get('model') == 'VoxCPM2'
            and d.get('engine') == 'vllm-omni' and d.get('sample_rate') == 24000
            and d.get('native_sample_rate') == 48000 and d.get('default_spk') == 'spk_bcec238c7c9543fe')
        self.warm_restored_streams(names)

    def warm_restored_streams(self, restored):
        import stream_warmup
        catalog = {v['id']: v for v in c.read(c.ROOT/demo_assets.CATALOG/'voice-catalog.json')['voices']}
        for label, identifier in demo_assets.VOICES.items():
            speaker = stream_warmup.speaker_for(self.state, catalog[identifier], restored)
            self.event('native-stream-warmup-start', voice=label)
            result = stream_warmup.run(self.opener, self.base.PORTS['voxcpm-omni'], speaker,
                                       min(self.deadline, time.time()+90), self.alive)
            self.event('native-stream-warmup-finish', voice=label, **result)

    def avatar(self):
        import gpu_admission
        devices = c.read(self.state/'gpu-identity.json')['devices'][:2]
        for device in devices:
            gpu_admission.require_idle(device['uuid'], self.root, 'renderer-before-preflight')
        tests = ['/opt/liveact/tests/test_playback_rewind.py',
                 '/opt/liveact/tests/test_chunk_schedule_api.py',
                 '/opt/liveact/tests/test_rewind_audio_wait.py']
        tests += [str(c.ROOT/'payload'/('test_'+n+'.py')) for n in (
            'cadence', 'gesture_history', 'coalesced_undo', 'resident_undo', 'history_span',
            'host_pool', 'segmented_host', 'restart_prime', 'producer_profile', 'host_allocator', 'prompt_state')]
        env = self.env('liveact'); env['PYTHONPATH'] = '/opt/liveact'
        args, host = self.command('liveact', [str(c.OLD/'conda/liveact/bin/python'),
            '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *tests], env=env)
        self.task('renderer-GPU-preflight', args, host, 240)
        for device in devices:
            gpu_admission.require_idle(device['uuid'], self.root, 'renderer-before-model')
        worker = [str(c.OLD/'conda/liveact/bin/python'), '-u', str(c.ROOT/'payload/allocator_worker.py'),
            '--ckpt_dir', '/data/models/liveact/LiveAct', '--wav2vec_dir', '/data/models/liveact/chinese-wav2vec2-base',
            '--mask_model_dir', '/data/models/liveact/BiRefNet_lite-matting', '--size', '352*608',
            '--host', '0.0.0.0', '--port', str(self.base.PORTS['liveact']), '--seed', '42',
            '--fp8_kv_cache', '--chunk-schedule', '1,2,4', '--mask_device', 'cuda:0',
            '--vae_mode', 'flash_vae', '--gemm_precision', 'fp8', '--compile_mode', 'default',
            '--artifact_root', '/state/runs', '--gallery_root', '/state/gallery',
            '--optimization-profile', 'manual', '--stream-step0-device', 'cuda:1', '--pipeline_vae_device', 'cuda:1']
        self.service('liveact', ['/bin/bash', '-c', 'cd /opt/liveact && exec '+shlex.join(worker)])
        self.ready('liveact', '/api/health', 3300, lambda d: d.get('status') == 'ok'
                   and d.get('engine_resolution') == [352, 608] and d.get('engine_world_size') == 1)
        self.service('engine')
        health = self.ready('engine', '/healthz', 1200, lambda d: d.get('ok') is True and d.get('active') is False)
        log = (self.root/'engine.log').read_text(errors='replace')
        for bad in ('FireRed text EOT unavailable', 'parked LiveAct warmup timed out',
                    'startup avatar prepare failed', 'LiveAct avatar preparation failed'):
            c.need(bad not in log, bad)
        c.save(self.root/'service-ready.json', dict(binding=self.binding, health=health,
            ports=self.base.PORTS, scope=self.scope, deadline_epoch=self.deadline,
            source_qualification=c.sha(c.ROOT/'cpu-validation-complete.json'),
            new_image_and_motion_quality_not_yet_accepted=True))

    def browser_command(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='none',
                   DH_DEMO_UPLOAD_KEY=self.token)
        command = ['bash', str(c.ROOT/'payload/run_full_browser.sh'), '--job-id', self.job,
            '--directory='+str(self.state), '--engine-port', str(self.base.PORTS['engine']),
            '--worker-port', str(self.base.PORTS['liveact'])]
        return command, env

    def browser_admission(self):
        command, env = self.browser_command()
        command = command+['--help']
        self.task('browser-launch-admission', command, env, 120)
        log = (self.root/'browser-launch-admission.log').read_text(errors='replace')
        c.need('usage: prerecorded_browser.py' in log and all(option in log for option in
               ('--job-id', '--directory', '--engine-port', '--worker-port')),
               'actual browser CLI help missing')
        proof = dict(passed=True, binding=self.binding, command=command,
            scope='Actual normal wrapper/SIF and browser module imports/CLI only; no Chromium or capture',
            GPU_API_calls=0, model_calls=0, full_recording_qualified=False)
        c.save(self.root/'browser-launch-admission.json', proof)
        self.event('browser-cli-admitted-before-GPU', proof=proof)

    def record(self):
        command, env = self.browser_command()
        self.task('full-browser', command, env, 2400)
        result = c.read(self.state/'browser-result.json')
        c.need(result['capture_complete'] is True, 'full browser evidence incomplete')
        self.event('recording-complete', all_cases_passed=result['all_cases_passed'],
                   perceptual_acceptance_pending=True)

    def run(self):
        reason, error = 'failed', None
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        def stop(*_): self.stopping = True
        for sig in previous: signal.signal(sig, stop)
        try:
            self.admit()
            self.tts_admission()
            self.renderer_device_access()
            self.backends()
            self.avatar()
            self.record()
            reason = 'full_capture_complete_review_pending'
        except BaseException as exc:
            error = type(exc).__name__+': '+str(exc)
            raise
        finally:
            try:
                process_owner.cleanup(self.children, self.root)
            finally:
                if self.network: self.network.close()
                for log in self.logs: log.close()
                c.save(self.root/'controller-end-reason.json', dict(
                    binding=self.binding, reason=reason, error=error, epoch=time.time(),
                    quality_accepted=False, new_registration_requests=0, audition_preview_requests=0))
                for sig, handler in previous.items(): signal.signal(sig, handler)


def main():
    c.need(bool(os.environ.get('SLURM_JOB_ID')), 'Slurm allocation required')
    binding = c.read(c.ROOT/'payload/job-binding.json')
    import runtime_base
    FullRun(binding, runtime_base).run()


if __name__ == '__main__':
    main()
