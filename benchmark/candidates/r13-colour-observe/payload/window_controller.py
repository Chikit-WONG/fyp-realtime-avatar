"""One bounded allocation: persistent speech backends, immutable revision steps."""
import importlib.util,ipaddress,json,os,re,secrets,shlex,signal,socket,subprocess,sys,time,urllib.request
from datetime import datetime
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import window_protocol as protocol
import runtime_base as base
import gpu_admission
import host_step_launch

class Window:
    def __init__(self):
        self.job=os.environ['SLURM_JOB_ID']
        self.binding=json.loads((P/'job-binding.json').read_text())
        assert self.binding==dict(job=self.job,reservation=os.environ['DH_RESERVATION'],payload_sha256=os.environ['DH_PAYLOAD_SHA256'])
        assert re.fullmatch(r'[1-9][0-9]*',self.job) and re.fullmatch(r'r-[0-9a-f]{32}',self.binding['reservation'])
        assert base.source_check()==self.binding['payload_sha256'] and base.b.model_check()==95
        raw=subprocess.check_output(['scontrol','show','job',self.job,'--oneliner'],text=True,timeout=15)
        f=dict(re.findall(r'(\w+)=([^ ]+)',raw))
        expected=dict(JobId=self.job,JobState='RUNNING',JobName='fyp-r13-restart-latency',Account='ckwong627',Partition='acd_u',
                      NumCPUs='24',NumNodes='1',MinMemoryNode='256G',Requeue='0',Restarts='0',WorkDir=str(base.S),
                      Command=str(P/'interactive.sbatch'),Comment=self.binding['reservation']+':'+self.binding['payload_sha256'],TimeLimit='02:00:00')
        assert all(f.get(k)==v for k,v in expected.items()),f
        assert f['UserId'].split('(')[0]=='ckwong627' and 'gres/gpu=3' in f['AllocTRES'].split(',')
        assert f['NodeList'].lower()==socket.gethostname().split('.')[0].lower()
        self.deadline=datetime.fromisoformat(f['StartTime']).timestamp()+7140
        assert time.time()<self.deadline
        self.root=base.S/'state'/self.job;self.root.mkdir()
        self.state=self.root/'window';base.ARM='window';base.init_state(self.state)
        self.mail=base.S/'commands'/self.job;self.mail.mkdir(parents=True,exist_ok=True)
        self.children={};self.logs=[];self.history=[];self.stop=False;self.network=None;self.active=None
        self.current_state=self.state;self.current_revision=None;self.current_cfg=None
        self.original_command=base.base_command
        base.base_command=self.command_for
        protocol.write(self.root/'active-arm.json',dict(job=self.job,arm='window',pid=os.getpid()))
        signal.signal(signal.SIGTERM,lambda *args:setattr(self,'stop',True))
        signal.signal(signal.SIGINT,lambda *args:setattr(self,'stop',True))

    def status(self,phase,**extra):
        protocol.write(self.state/'window-state.json',dict(binding=self.binding,phase=phase,epoch=time.time(),
            hard_deadline_epoch=self.deadline,active_revision=self.active,children={n:p.pid for n,p in self.children.items()},
            completed=self.history,**extra))

    def command_for(self,role,job,env,gpu=True):
        cmd,host=self.original_command(role,job,env,gpu)
        if self.current_revision and role in ('engine','liveact'):
            for i,v in enumerate(cmd):
                if str(P)+'/' in v and ':' in v:
                    src=v.split(':',1)[0];name=Path(src).name
                    if name in protocol.FILES:cmd[i]=str(self.current_revision/name)+v[len(src):]
        return cmd,host

    def alive(self,exempt=()):
        base.record_memory(self.state)
        if self.stop or time.time()>=self.deadline or (self.state/'stop').exists():raise TimeoutError('window stop/deadline')
        for n,p in self.children.items():
            if n not in exempt and p.poll() is not None:raise RuntimeError((n,'exited',p.returncode))

    def env(self,role):
        e=base.env_for(role,self.ordered,self.private,self.user,self.secret)
        if self.current_cfg and role in ('engine','liveact'):e.update(self.current_cfg['gateway' if role=='engine' else 'worker'])
        return e

    def launch(self,name,body=None,gpu=True):
        self.alive()
        role='engine' if name=='turn' else name
        e=self.env(role)
        if name=='liveact':e.setdefault('LIVEACT_COLOUR_PHASE_TRACE','0')
        host_step_scope=None
        if name=='liveact':
            observed_scope,host_step_scope=host_step_launch.capture(os.environ)
            e.update(observed_scope)
        if name=='turn':e['LD_LIBRARY_PATH']=str(base.OLD/'turn/root/usr/lib/x86_64-linux-gnu')
        cmd,host=base.base_command(role,self.job,e,gpu)
        if body is None:body=json.loads((base.OLD/'upstream-default-services.json').read_text())[role]['entrypoint']
        log=(self.current_state/(name+'.log')).open('xb');self.logs.append(log)
        self.network.release(name)
        child=subprocess.Popen(cmd+body,env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.children[name]=child
        if name=='liveact':
            wanted=('LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_STREAM_ARCHIVE','LIVEACT_E2E_EXPORT_RGB_CHUNKS')
            base.save(self.current_state/'decode-diagnostic-launch.json',dict(pid=child.pid,job=self.job,
                revision=self.active,worker_features={k:e.get(k) for k in wanted},
                source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','worker-step0-profile.py','pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py','colour_trace.py','fast_sr.py')},
                scope='Effective child launch environment, not a later process environment dump; each AY trace records actual stream_archive.',epoch=time.time()))
            base.save(self.current_state/'host-step-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,
                worker_features={k:e.get(k) for k in ('LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE')},
                effective_scope={k:host.get('APPTAINERENV_'+k) for k in ('SLURM_JOB_ID','SLURMD_NODENAME','SLURM_STEP_ID')},
                scope_proof=host_step_scope,source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','host_step_trace.py')},
                main_worker_only=True,producer_observer=False,epoch=time.time()))
            base.save(self.current_state/'colour-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,
                worker_features={k:e.get(k) for k in ('LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE')},
                effective_scope={k:host.get('APPTAINERENV_'+k) for k in ('SLURM_JOB_ID','SLURMD_NODENAME','SLURM_STEP_ID')},
                scope_proof=host_step_scope,source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','colour_trace.py','fast_sr.py')},
                maximum_marks=32,original_GPU_calls_unchanged=True,producer_observer=False,epoch=time.time()))
        if name=='engine':
            base.save(self.current_state/'reserve-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,
                gateway_features={k:e.get(k) for k in ('DH_RESERVE_PHASE_TRACE','DH_IDLE_READY_INVENTORY')},
                source_sha256={k:protocol.sha(self.current_revision/k) for k in ('spec_open.py','idle_pacing.py')},epoch=time.time()))
        return child

    def stop_roles(self,names):
        stopped={}
        for n in names:
            p=self.children.get(n)
            if p and p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for n in names:
            p=self.children.pop(n,None)
            if not p:continue
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=8)
            stopped[n]=dict(pid=p.pid,exit=p.returncode)
        return stopped

    def wait_http(self,role,path,seconds,predicate=lambda x:True):
        end=min(self.deadline,time.time()+seconds)
        while time.time()<end:
            self.alive()
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+str(base.PORTS[role])+path,timeout=3) as f:data=json.load(f)
                if predicate(data):return data
            except (OSError,ValueError):pass
            time.sleep(1)
        raise TimeoutError((role,path,'startup timeout'))

    def check_tts_link(self):
        self.alive()
        env=self.env("voxcpm-omni");env["CUDA_VISIBLE_DEVICES"]=""
        cmd,host=self.command_for("voxcpm-omni",self.job,env,True)
        with (self.state/"tts-link-check.log").open("xb") as log:
            x=subprocess.run(cmd+[str(base.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py")],
                env=host,stdout=log,stderr=subprocess.STDOUT,timeout=min(90,max(1,self.deadline-time.time())))
        assert x.returncode==0,"CPU CUDA linker check failed before loading shared models"
        self.alive()

    def bootstrap(self):
        self.status('identity')
        self.ordered=base.identity(self.job,self.state)
        self.network=base.net.PortLease();base.PORTS.update(self.network.ports)
        base.RELAY_MIN,base.RELAY_MAX=self.network.relay_min,self.network.relay_max
        base.save(self.state/'network-plan.json',dict(self.network.public(),job=self.job))
        self.private=socket.gethostbyname(socket.gethostname())
        assert ipaddress.ip_address(self.private).is_private and not ipaddress.ip_address(self.private).is_loopback
        self.user='window-'+secrets.token_hex(8);self.secret=secrets.token_urlsafe(24)
        conf=self.state/'turn.conf'
        conf.write_text('\n'.join(['listening-ip='+self.private,'relay-ip='+self.private,'listening-port='+str(base.PORTS['turn']),
             'relay-threads=1','min-port='+str(base.RELAY_MIN),'max-port='+str(base.RELAY_MAX),'realm=dh041-hpc3','lt-cred-mech',
             'user='+self.user+':'+self.secret,'no-cli','no-tls','no-dtls','no-tcp-relay','allowed-peer-ip='+self.private,
             'denied-peer-ip=0.0.0.0-255.255.255.255','no-multicast-peers','no-software-attribute',
             'log-file='+str(self.state/'turn-server.log'),'pidfile='+str(self.state/'turn-server.pid')])+'\n');conf.chmod(0o600)
        self.status('checking-tts-link')
        self.check_tts_link()
        self.status('loading-shared-backends')
        self.launch('turn',[str(base.OLD/'turn/root/usr/bin/turnserver'),'-c',str(conf)],False)
        self.launch('llm');self.wait_http('llm','/v1/models',1200,lambda x:any(d.get('id')=='gemma-4-26B-A4B-it' for d in x.get('data',[])))
        warm=self.launch('warmup',gpu=False);until=min(self.deadline,time.time()+650)
        while warm.poll() is None:
            self.alive(('warmup',));assert time.time()<until;time.sleep(.5)
        assert warm.returncode==0
        self.children.pop('warmup')
        self.launch('voxcpm-omni');self.wait_http('voxcpm-omni','/v1/models',900)
        self.launch('voxcpm-tts');self.wait_http('voxcpm-tts','/info',180)
        self.backend_pids={n:self.children[n].pid for n in ('llm','voxcpm-omni','voxcpm-tts','turn')}

    def recheck_renderer_identity(self):
        expected=json.loads((self.state/'gpu-identity.json').read_text())['devices'][:2]
        env=self.env('liveact');env['DH_EXPECTED_DEVICE_COUNT']='2'
        cmd,host=self.command_for('liveact',self.job,env,True)
        proc=subprocess.run(cmd+[str(base.OLD/'conda/engine/bin/python'),'-I','-B',str(P/'cuda_probe.py')],env=host,capture_output=True,text=True,timeout=45)
        assert proc.returncode==0,proc.stderr[-1500:]
        actual=json.loads(proc.stdout)
        assert actual==[{k:v for k,v in e.items() if k!='nvml'} for e in expected]
        for e in expected:
            gpu_admission.require_idle(e["uuid"],self.current_state,"renderer")
        base.save(self.current_state/'renderer-identity.json',dict(passed=True,devices=actual,backend_pids=self.backend_pids))

    def gpu_check(self,revision):
        # Run actual dual-renderer undo/scale/fence tests before loading this revision.
        env=self.env('liveact');env.update(PYTHONPATH='/opt/liveact')
        cmd,host=self.command_for('liveact',self.job,env,True)
        testpaths=['/opt/liveact/tests/test_playback_rewind.py','/opt/liveact/tests/test_chunk_schedule_api.py',
                   '/opt/liveact/tests/test_rewind_audio_wait.py']
        if 'replenish_supported_cadence' in (self.current_revision/'worker-rewind-V.py').read_text():
            testpaths.append(str(P/'test_cadence.py'))
        if self.current_cfg['worker']['LIVEACT_GESTURE_REWIND_HISTORY']=='1':testpaths.append(str(P/'test_gesture_history.py'))
        if 'last_restore_stats' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_coalesced_undo.py'))
        if 'device_storage_allowed' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_resident_undo.py'))
        if 'restore_owned_pair' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_restart_latency.py'))
        if 'history_frames=None' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_history_span.py'))
        if 'host_pool_bytes=0' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_host_pool.py'))
        if 'host_segment_latents=0' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_segmented_host.py'))
        if 'host_pin_memory=True' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_pageable_history.py'))
        if 'interrupt_prime_preview' in (self.current_revision/'worker-rewind-V.py').read_text():testpaths.append(str(P/'test_restart_prime.py'))
        testpaths.append(str(P/'test_producer_profile.py'));testpaths.append(str(P/'test_host_allocator.py'));testpaths.append(str(P/'test_prompt_state.py'))
        with (self.current_state/'gpu-preflight.log').open('xb') as log:
            proc=subprocess.Popen(cmd+[str(base.OLD/'conda/liveact/bin/python'),'-B','-m','pytest','-q','-p','no:cacheprovider',*testpaths],env=host,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.children['gpu-check']=proc;end=min(self.deadline,time.time()+180)
            while proc.poll() is None:
                self.alive(('gpu-check',));assert time.time()<end;time.sleep(.5)
            self.children.pop('gpu-check');assert proc.returncode==0,'exact two-GPU rollback preflight failed'
        base.save(self.current_state/'gpu-preflight.json',dict(passed=True,revision=revision,epoch=time.time()))

    def run(self,d):
        r,digest,cfg=protocol.revision(base.S/'revisions',d['revision'])
        assert digest==d['digest']
        protocol.features(cfg,json.loads((P/'feature-W.json').read_text()))
        # Separate revision cache/state. Fixed fixtures and model weights are read-only.
        stopped=self.stop_roles(('browser','engine','liveact'))
        if self.active:protocol.write(self.current_state/'step-services-reaped.json',dict(all_reaped=True,children=stopped))
        tag='step-'+str(len(self.history)+1).zfill(3)+'-'+d['revision']
        base.ARM=tag;self.current_state=self.root/tag;base.init_state(self.current_state)
        self.current_revision=r;self.current_cfg=cfg;self.active=d['revision']
        self.status('loading-revision',step=tag,command=d)
        assert all(self.children[n].pid==pid for n,pid in self.backend_pids.items())
        self.recheck_renderer_identity()
        self.gpu_check(d['revision'])
        worker=[str(base.OLD/'conda/liveact/bin/python'),'-u',str(P/'allocator_worker.py'),'--ckpt_dir','/data/models/liveact/LiveAct','--wav2vec_dir','/data/models/liveact/chinese-wav2vec2-base',
                '--mask_model_dir','/data/models/liveact/BiRefNet_lite-matting','--size','352*608','--host','0.0.0.0','--port',str(base.PORTS['liveact']),
                '--seed','42','--fp8_kv_cache','--chunk-schedule','1,2,4','--mask_device','cuda:0','--vae_mode','flash_vae','--gemm_precision','fp8','--compile_mode','default',
                '--artifact_root','/state/runs','--gallery_root','/state/gallery','--optimization-profile','manual','--stream-step0-device','cuda:1','--pipeline_vae_device','cuda:1']
        self.launch('liveact',['/bin/bash','-c','cd /opt/liveact && exec '+shlex.join(worker)])
        self.wait_http('liveact','/api/health',2400,lambda x:x.get('status')=='ok' and x.get('engine_resolution')==[352,608] and x.get('engine_world_size')==1)
        self.launch('engine');health=self.wait_http('engine','/healthz',1200)
        log=(self.current_state/'engine.log').read_text(errors='replace')
        for bad in ['FireRed text EOT unavailable','parked LiveAct warmup timed out','startup avatar prepare failed','LiveAct avatar preparation failed']:
            assert bad not in log,bad
        base.save(self.current_state/'service-ready.json',dict(job=self.job,revision=d['revision'],revision_digest=digest,ports=base.PORTS,
                output_resolution=[352,608],ready_epoch=time.time(),deadline_epoch=self.deadline,backend_pids=self.backend_pids,health=health))
        self.status('recording',step=tag,command=d)
        with (self.current_state/'browser.log').open('xb') as log:
            proc=subprocess.Popen(['bash',str(P/'run_browser.sh'),d['revision'],str(self.current_state),str(base.PORTS['engine']),
                  '--suite',d['suite'],'--job-id',self.job],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.children['browser']=proc;end=min(self.deadline,time.time()+1200)
            while proc.poll() is None:
                self.alive(('browser',));assert time.time()<end,'browser timeout';time.sleep(.5)
            self.children.pop('browser')
            assert proc.returncode==0,'browser evidence failed'
        proof=json.loads((self.current_state/'browser-result.json').read_text())
        assert proof['usable'],'audio/video evidence incomplete'
        row=dict(step=tag,revision=d['revision'],revision_digest=digest,suite=d['suite'],command_id=d['id'],
                 epoch=time.time(),evidence_sha256=protocol.sha(self.current_state/'browser-result.json'),
                 all_cases_passed=proof['all_cases_passed'],backend_pids=self.backend_pids)
        protocol.write(self.current_state/'step-complete.json',row);self.history.append(row)
        protocol.write(self.mail/(d['id']+'.receipt.json'),row)
        self.status('awaiting-next-revision',idle_deadline_epoch=min(self.deadline,time.time()+900),step=tag)

    def close(self,reason):
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        stopped=self.stop_roles(tuple(reversed(list(self.children))))
        if self.network:self.network.close()
        for f in self.logs:f.close()
        protocol.write(self.state/'processes-reaped.json',dict(all_reaped=not self.children,children=stopped,epoch=time.time()))
        protocol.write(self.state/'controller-end-reason.json',dict(type=reason,epoch=time.time()))
        self.status('stopped',reason=reason)

def main():
    w=Window();reason='Completed'
    try:
        w.bootstrap()
        completed=time.time();seen=set()
        while True:
            w.alive()
            pending=sorted(p for p in w.mail.glob('*.command.json') if p.name not in seen)
            if pending:
                p=pending[0];d=protocol.command(json.loads(p.read_text()),w.binding);seen.add(p.name)
                if d['op']=='stop':break
                w.run(d);completed=time.time()
            else:
                lease=w.mail/'lease.json'
                until=protocol.idle_expiry(json.loads(lease.read_text()) if lease.exists() else None,w.binding,completed,time.time(),w.deadline)
                if time.time()>=until:reason='IdleLeaseExpired';break
                time.sleep(1)
    except BaseException as e:
        reason=type(e).__name__+': '+str(e)
        raise
    finally:w.close(reason)
if __name__=='__main__':main()
