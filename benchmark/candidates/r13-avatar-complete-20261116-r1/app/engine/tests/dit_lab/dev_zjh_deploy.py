"""Retain the verified mount patches with the original GPU/container configuration."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path('/data/cache/dh-engine/dev-zjh-20261019')
SOURCE=Path('/data/cache/dh-engine/liveact-720')
BACKUP='dh2-webrtc-liveact-before-dev-zjh-20261019'


def restore_restart(ctrl, original):
    policy=original['HostConfig']['RestartPolicy']
    value=policy['Name'] or 'no'
    if value=='on-failure' and policy.get('MaximumRetryCount'):
        value+=':'+str(policy['MaximumRetryCount'])
    ctrl.docker('update','--restart='+value,ctrl.WORKER)


def main():
    spec=importlib.util.spec_from_file_location('dev_zjh_controller',ROOT/'controller.py')
    ctrl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctrl)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollback',action='store_true')
    parser.add_argument('--sync-override',action='store_true')
    args=parser.parse_args()
    if args.sync_override:
        original=json.loads((ROOT/'worker-inspect.json').read_text())[0]
        files=original['Config']['Labels'].get('com.docker.compose.project.config_files','').split(',')
        choices={Path(p) for p in files if Path(p).name=='test720.override.yaml'}
        assert len(choices)==1, 'expected one existing 720 override'
        target=next(iter(choices))
        backup=ROOT/'test720.override.before.yaml'
        assert not backup.exists(), 'override backup already exists'
        before=target.read_text()
        env=json.loads((ROOT/'retained-env.json').read_text())
        lines=before.splitlines(True)
        service=next(i for i,line in enumerate(lines) if line.rstrip()=='  liveact:')
        stop=next((i for i in range(service+1,len(lines)) if lines[i].startswith('  ') and not lines[i].startswith('   ') and lines[i].strip()),len(lines))
        insertion=next(i+1 for i in range(service+1,stop) if lines[i].rstrip()=='    environment:')
        assert not any(key+':' in ''.join(lines[service:stop]) for key in env), 'override already contains trial flags'
        backup.write_text(before);backup.chmod(0o600)
        lines[insertion:insertion]=[f'      {key}: "{value}"\n' for key,value in env.items()]
        target.write_text(''.join(lines))
        metadata=dict(path=str(target),backup=str(backup),before_sha256=hashlib.sha256(before.encode()).hexdigest(),after_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),added_environment=list(env))
        (ROOT/'deployment-override.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print('existing deployment override updated with the verified feature flags',flush=True)
        return
    if args.rollback:
        backup=json.loads(subprocess.check_output(['docker','inspect',BACKUP]))[0]
        original=json.loads((ROOT/'worker-inspect.json').read_text())[0]
        assert backup['Id']==original['Id'], 'backup does not match original worker'
        assert ctrl.get('http://127.0.0.1:8080/healthz')['active'] is False, 'active session; wait before rollback'
        ctrl.docker('stop',ctrl.ENGINE)
        ctrl.docker('stop','-t','60',ctrl.WORKER)
        ctrl.docker('rm',ctrl.WORKER)
        ctrl.docker('rename',BACKUP,ctrl.WORKER)
        restore_restart(ctrl,original)
        ctrl.install('before')
        if (ROOT/'deployment-override.json').exists():
            metadata=json.loads((ROOT/'deployment-override.json').read_text())
            Path(metadata['path']).write_bytes(Path(metadata['backup']).read_bytes())
        ctrl.docker('start',ctrl.WORKER);ctrl.ready();ctrl.docker('start',ctrl.ENGINE)
        print('original container configuration and source restored',flush=True)
        return
    engine=json.loads(subprocess.check_output(['docker','inspect',ctrl.ENGINE]))[0]
    assert not engine['State']['Running'], 'gateway must be stopped before retention'
    assert subprocess.run(['docker','inspect',BACKUP],capture_output=True).returncode!=0,'backup already exists'
    original=json.loads((ROOT/'worker-inspect.json').read_text())[0]
    now=json.loads(subprocess.check_output(['docker','inspect',ctrl.WORKER]))[0]
    assert now['Id']==original['Id'],'original worker changed during trial'
    ctrl.stop_trial();ctrl.docker('stop','-t','60',ctrl.WORKER)
    ctrl.install('pair')
    for name in ('dev_zjh_gemm_trial.py','sage_v_fusion_trial.py'):
        target='sage_v_fusion.py' if name.startswith('sage') else name
        shutil.copyfile(ROOT/name,SOURCE/'liveact_experiments'/target)
    libraries={
        'sage-build/liveact_sage_v_fusion_sm120.so':'liveact_sage_v_fusion_sm120.so',
        'gemm-build/m128/dev_zjh_gemm_m128.so':'dev-zjh/m128/dev_zjh_gemm_m128.so',
        'gemm-build/m256/dev_zjh_gemm_m256.so':'dev-zjh/m256/dev_zjh_gemm_m256.so',
    }
    for src,dst in libraries.items():
        target=SOURCE/'liveact_experiments/kernels'/dst
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/src,target)
    env={
        'LIVEACT_SAGE_V_FUSED':'1',
        'LIVEACT_SAGE_V_LIBRARY':'/cache/liveact-720/liveact_experiments/kernels/liveact_sage_v_fusion_sm120.so',
        'LIVEACT_FP4_ATTN_EPILOGUE':'1',
        'LIVEACT_FP4_CROSS_KV_WIDE':'1',
        'LIVEACT_DEV_ZJH_GEMM_DIR':'/cache/liveact-720/liveact_experiments/kernels/dev-zjh',
        'LIVEACT_DEV_ZJH_VERIFY':'0',
    }
    cfg=dict(original['Config'])
    cfg['Env']=[s for s in cfg['Env'] if s.split('=',1)[0] not in env]+[k+'='+v for k,v in env.items()]
    cfg['HostConfig']=original['HostConfig']
    ctrl.docker('rename',ctrl.WORKER,BACKUP)
    try:
        conn=ctrl.DockerConnection('localhost')
        conn.request('POST','/v1.47/containers/create?name='+ctrl.WORKER,json.dumps(cfg),{'Content-Type':'application/json'})
        response=conn.getresponse();body=response.read();conn.close()
        if response.status>=300:raise RuntimeError((response.status,body.decode()[:500]))
        ctrl.docker('start',ctrl.WORKER);ctrl.ready()
        ctrl.record('retained-prime',ctrl.WORKER)
        ctrl.record('retained-1',ctrl.WORKER)
        ctrl.record('retained-2',ctrl.WORKER)
        ctrl.docker('update','--restart=no',BACKUP)
        manifest={}
        paths=list(ctrl.FILES)+['liveact_experiments/dev_zjh_gemm_trial.py','liveact_experiments/sage_v_fusion.py']
        paths+=['liveact_experiments/kernels/'+v for v in libraries.values()]
        for rel in paths:manifest[rel]=hashlib.sha256((SOURCE/rel).read_bytes()).hexdigest()
        (ROOT/'retained-source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (ROOT/'retained-env.json').write_text(json.dumps(env,indent=2)+'\n')
        print('retained verified source and prebuilt extensions; gateway remains stopped for browser trace',flush=True)
    except BaseException:
        if subprocess.run(['docker','inspect',ctrl.WORKER],capture_output=True).returncode==0:
            ctrl.docker('stop','-t','60',ctrl.WORKER);ctrl.docker('rm',ctrl.WORKER)
        ctrl.docker('rename',BACKUP,ctrl.WORKER);restore_restart(ctrl,original);ctrl.install('before')
        ctrl.docker('start',ctrl.WORKER);ctrl.ready();ctrl.docker('start',ctrl.ENGINE)
        raise


if __name__=='__main__':main()
