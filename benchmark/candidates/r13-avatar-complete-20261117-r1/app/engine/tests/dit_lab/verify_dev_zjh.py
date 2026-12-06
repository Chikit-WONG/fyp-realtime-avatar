"""Audit retained source, original GPU assignments, and the precise env delta."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT=Path('/data/cache/dh-engine/dev-zjh-20261019')
SOURCE=Path('/data/cache/dh-engine/liveact-720')


def inspect(name):
    return json.loads(subprocess.check_output(['docker','inspect',name]))[0]


def main():
    report={}
    expected=json.loads((ROOT/'retained-env.json').read_text())
    for label,name in [('worker','dh2-webrtc-liveact-1'),('engine','dh2-webrtc-engine-1')]:
        before=json.loads((ROOT/(label+'-inspect.json')).read_text())[0]
        after=inspect(name)
        a,b=before['Config'],after['Config']
        row=dict(image_same=before['Image']==after['Image'],host_config_same=before['HostConfig']==after['HostConfig'],
                 config_except_env_same={k:v for k,v in a.items() if k!='Env'}=={k:v for k,v in b.items() if k!='Env'},
                 running=after['State']['Running'],health=after['State'].get('Health',{}).get('Status'))
        old_env=dict(v.split('=',1) for v in a['Env']);new_env=dict(v.split('=',1) for v in b['Env'])
        changes={key:new_env.get(key) for key in old_env.keys()|new_env.keys() if old_env.get(key)!=new_env.get(key)}
        row['changed_environment']=sorted(changes)
        assert changes==(expected if label=='worker' else {}),'unexpected environment change'
        assert row['image_same'] and row['host_config_same'] and row['config_except_env_same'] and row['running']
        if label=='engine':assert new_env.get('DH_AV_TRACE')!='1'
        else:assert new_env['LIVEACT_DEV_ZJH_VERIFY']=='0'
        report[label]=row
    manifest=json.loads((ROOT/'retained-source-manifest.json').read_text())
    for rel,sha in manifest.items():assert hashlib.sha256((SOURCE/rel).read_bytes()).hexdigest()==sha,rel
    assert hashlib.sha256((SOURCE/'liveact_experiments/fused_kv_inputs.py').read_bytes()).hexdigest()=='85b458bb0a6cd4236d073c892e6dd5d7f61b86a08f7240c2aedad522819b7f63'
    report['source_manifest_matches']=True
    report['existing_kv_fusion_unchanged']=True
    assert hashlib.sha256((SOURCE/'liveact_experiments/kernels/dit_tile_m256_native.so').read_bytes()).hexdigest()=='c4024fe5d4bcccdc69bcf4b816d673d4f03eb2721795546378569f634ea0d69f'
    report['existing_m256_library_unchanged']=True
    report['healthz']=json.load(urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=4))
    assert report['healthz']==dict(ok=True,active=False)
    report['worker_api']=json.load(urllib.request.urlopen('http://127.0.0.1:5010/api/health',timeout=4))
    assert report['worker_api']['engine_resolution']==[416,720]
    backup=inspect('dh2-webrtc-liveact-before-dev-zjh-20261019')
    assert not backup['State']['Running'] and backup['HostConfig']['RestartPolicy']['Name']=='no'
    report['backup_stopped_restart_disabled']=True
    override=json.loads((ROOT/'deployment-override.json').read_text())
    assert hashlib.sha256(Path(override['path']).read_bytes()).hexdigest()==override['after_sha256']
    report['deployment_override_matches']=True
    (ROOT/'final-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
