"""Prepare explicit public service commands/configs; never launch a process.

GPU slots are allocation-relative placeholders, not guessed NVML indices. An
operator must map them to verified UUIDs in its own supervised Slurm allocation.
The resulting plan is intentionally not a shell script that can run on login.
"""
import argparse,hashlib,json
from pathlib import Path
from tools.compose_configs import compose
import yaml


def prepare(root,run):
    root=Path(root).resolve();run=Path(run).resolve();project=root/'project';source=root/'sources/OpenAvatarChat';models=root/'models'
    if root not in run.parents or run==project:raise ValueError('Run directory must be new and inside the independent runtime')
    required=[project/'services/liveact_server.py',project/'benchmark/server.py',project/'assets/generated/neutral-front-avatar-v1.png',source/'src/demo.py']
    required += [root/'envs'/name/'conda-meta/history' for name in ['flashhead','musetalk','cosyvoice','liveact','vlm']]
    if not all(path.is_file() for path in required):raise ValueError('Incomplete public runtime preparation')
    run.mkdir(exist_ok=False);configs=run/'configs';configs.mkdir()
    for renderer in ['flashhead','musetalk','liveact']:
        (configs/(renderer+'.yaml')).write_text(yaml.safe_dump(compose(source,project,models,renderer),allow_unicode=True,sort_keys=False))
    paths=[str(project),str(source/'src'),str(source)]
    def module(environment,name,args,slots,cwd=project):
        code='import os,sys,runpy;sys.path[:0]='+repr(paths)+';os.chdir('+repr(str(cwd))+');sys.argv='+repr([name]+list(map(str,args)))+';runpy.run_module('+repr(name)+',run_name="__main__")'
        return {'environment':environment,'gpu_slots':slots,'argv':[str(root/'envs'/environment/'bin/python'),'-I','-B','-c',code]}
    common={
        'tts':module('cosyvoice','services.cosyvoice_server',['--source',source/'src/handlers/tts/cosyvoice/CosyVoice','--models',models/'CosyVoice-300M-SFT','--port','18231'],[2]),
        'vlm':module('vlm','vllm.entrypoints.openai.api_server',['--model',models/'Qwen2.5-VL-7B-Instruct','--served-model-name','public-qwen-vl',
            '--host','127.0.0.1','--port','18232','--gpu-memory-utilization','0.5','--max-model-len','4096','--max-num-seqs','2',
            '--enforce-eager','--seed','73','--generation-config','vllm','--override-generation-config',json.dumps({'temperature':0,'max_new_tokens':256}),
            '--limit-mm-per-prompt',json.dumps({'image':1,'video':0})],[2])}
    live_args=['--standalone','--nnodes=1','--nproc_per_node=2','--module','services.liveact_server',
        '--source',root/'sources/SoulX-LiveAct','--checkpoint',models/'LiveAct','--wav2vec',models/'chinese-wav2vec2-base',
        '--reference',project/'assets/generated/neutral-front-avatar-v1.png','--receipt',run/'liveact-ready.json']
    live=module('liveact','torch.distributed.run',live_args,[0,1])
    # torchrun's fresh worker processes also need the new public project path.
    live['extra_environment']={'PYTHONPATH':str(project)}
    stages={}
    for renderer in ['flashhead','musetalk','liveact']:
        env='musetalk' if renderer=='musetalk' else 'flashhead'
        code='import os,sys,runpy;sys.path[:0]='+repr(paths)+';os.chdir('+repr(str(source))+');sys.argv='+repr(['demo.py','--config',str(configs/(renderer+'.yaml'))])+';runpy.run_path('+repr(str(source/'src/demo.py'))+',run_name="__main__")'
        stages[renderer]={'renderer_worker':live if renderer=='liveact' else None,
            'oac':{'environment':env,'gpu_slots':[0],'argv':[str(root/'envs'/env/'bin/python'),'-I','-B','-c',code]}}
    fixtures=module('flashhead','tools.make_pilot_fixtures',['--output',run/'fixtures'],[])
    hashes={str(path.relative_to(project)):hashlib.sha256(path.read_bytes()).hexdigest() for directory in ['adapters','services','tools','benchmark']
        for path in sorted((project/directory).rglob('*')) if path.is_file() and '__pycache__' not in path.parts}
    hashes['assets/generated/neutral-front-avatar-v1.png']=hashlib.sha256((project/'assets/generated/neutral-front-avatar-v1.png').read_bytes()).hexdigest()
    plan={'schema_version':1,'common_services':common,'renderer_stages':stages,'fixture_generation':fixtures,'own_source_hashes':hashes,
        'source_directory':str(source),'project_directory':str(project),'run_directory':str(run),
        'execution_authorized':False,'gpu_started':False,'requires':['fresh browser qualification','direct budget approval','exact-job reservation binding',
        'H100 allocation UUID, SM90, memory, MIG and idle checks','school container wrapper with independent Conda','bounded supervision and cleanup'],
        'note':'Prepared commands only. Container/GPU/Slurm supervision is an operational layer; do not run these on a login node.'}
    (run/'commands.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    return {'prepared':True,'run_directory':str(run),'source_files_hashed':len(hashes),'renderers':list(stages),'gpu_started':False,
        'commands_sha256':hashlib.sha256((run/'commands.json').read_bytes()).hexdigest()}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runtime-root',type=Path,required=True);parser.add_argument('--run-directory',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.runtime_root,args.run_directory)))
