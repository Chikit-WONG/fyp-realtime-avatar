"""Hash/AST-pinned in-memory native streaming reload adapter; no source writes."""
import ast
import copy
import hashlib
import os
from pathlib import Path
import sys
import types

DEMO_SHA256='5a1b905c3cdbea63152db9d416dfcd018f5974aff7f2ca99b33c68d6faf4b637'
RUNNER_SHA256='e45dce3c3942741b3fbd554c2c4ebe97e222c3f4c4c05ee89fad93e00f7956e0'
RUN_HOOK='_fyp_pcm_run_demo'


def require(ok,message):
    if not ok:raise ValueError(message)


def dump(node):return ast.dump(node,include_attributes=False)


OLD_RELOAD="""if plan['path']!=fyp_audio_path:
    audio_ori,sr_ori=torchaudio.load(plan['path'])
    audio_resampled,_=resample_audio(audio_ori,sr_ori,fps)
    audio_embedding=get_embedding(audio_resampled[0],self.wav2vec_feature_extractor,self.audio_encoder,device=self.device)
    fyp_audio_path=plan['path']
"""
NEW_RELOAD="""if _fyp_pcm_state is not None:
    _fyp_pcm_audio=_fyp_pcm_prepare(plan,_fyp_pcm_state,group=self.control_pg if self.use_dist else None,use_dist=self.use_dist,broadcast_wall_ms=_fyp_pcm_broadcast_ms)
    _fyp_pcm_record(task_id,plan['claim_id'],_fyp_pcm_state.last_timings)
    if _fyp_pcm_audio is not None:
        audio_ori,sr_ori=_fyp_pcm_audio
        audio_resampled,_=resample_audio(audio_ori,sr_ori,fps)
        audio_embedding=get_embedding(audio_resampled[0],self.wav2vec_feature_extractor,self.audio_encoder,device=self.device)
        fyp_audio_path=plan['path']
else:
    RELOAD_MARKER
"""


def transform_demo_source(raw):
    require(isinstance(raw,bytes) and hashlib.sha256(raw).hexdigest()==DEMO_SHA256,'Native demo bytes drifted')
    tree=ast.parse(raw.decode('utf8'));original=copy.deepcopy(tree)
    require(not any(isinstance(n,ast.Name) and n.id.startswith('_fyp_pcm_') for n in ast.walk(tree)),'Snapshot injection already present')
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DistributedVideoEngine']
    require(len(classes)==1,'Expected one complete native engine class')
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name=='generate_and_push']
    require(len(methods)==1,'Expected one complete native generation method')
    method=methods[0]
    reload_dump=dump(ast.parse(OLD_RELOAD).body[0])
    matches=[]
    for parent in ast.walk(method):
        for field,value in ast.iter_fields(parent):
            if isinstance(value,list):
                for i,node in enumerate(value):
                    if isinstance(node,ast.If) and dump(node)==reload_dump:matches.append((value,i,node))
    require(len(matches)==1,'Expected exactly one original streaming reload statement')
    body,index,old=matches[0]
    replacement=ast.parse(NEW_RELOAD).body[0];replacement.orelse=[copy.deepcopy(old)]
    body[index]=replacement
    audio_path_dump=dump(ast.parse('fyp_audio_path=audio_path').body[0])
    paths=[]
    for parent in ast.walk(method):
        for field,value in ast.iter_fields(parent):
            if isinstance(value,list):
                paths.extend((value,i) for i,n in enumerate(value)
                    if isinstance(n,ast.stmt) and dump(n)==audio_path_dump)
    require(len(paths)==1,'Expected direct initial path state')
    state=ast.parse('_fyp_pcm_state=_fyp_pcm_state_from_params(params,audio_path) if fyp_streaming else None').body[0]
    paths[0][0].insert(paths[0][1]+1,state)
    broadcast_dump=dump(ast.parse('if self.use_dist:\n    dist.broadcast_object_list(plan,src=0,group=self.control_pg)').body[0])
    broadcasts=[i for i,n in enumerate(body) if isinstance(n,ast.If) and dump(n)==broadcast_dump]
    require(len(broadcasts)==1,'Expected one original streaming plan broadcast')
    at=broadcasts[0]
    before=ast.parse('_fyp_pcm_broadcast_started=time.perf_counter()').body[0]
    after=ast.parse('_fyp_pcm_broadcast_ms=(time.perf_counter()-_fyp_pcm_broadcast_started)*1000').body[0]
    body.insert(at,before);body.insert(at+2,after)
    imports=ast.parse('from audio_snapshot import state_from_params as _fyp_pcm_state_from_params, prepare_plan_audio as _fyp_pcm_prepare\nfrom fyp_liveact_bridge import record_snapshot_timing as _fyp_pcm_record').body
    tree.body[0:0]=imports
    # Invert exactly our five structural changes and compare EVERY AST node.
    check=copy.deepcopy(tree)
    del check.body[:2]
    cls=next(n for n in check.body if isinstance(n,ast.ClassDef) and n.name=='DistributedVideoEngine')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='generate_and_push')
    for parent in ast.walk(fn):
        for field,value in ast.iter_fields(parent):
            if isinstance(value,list):
                value[:]=[n for n in value if not isinstance(n,ast.stmt) or dump(n) not in (dump(state),dump(before),dump(after))]
                for i,n in enumerate(value):
                    if isinstance(n,ast.If) and dump(n)==dump(replacement):value[i]=copy.deepcopy(old)
    require(dump(check)==dump(original),'Unexpected AST edits outside explicit streaming snapshot adapter')
    ast.fix_missing_locations(tree)
    return (ast.unparse(tree)+'\n').encode('utf8')


def patch_runner_tree(tree):
    """Apply AFTER the existing UUID/cache insert_prepare, leaving it intact."""
    signature=dump(ast.parse("runpy.run_path(str(source / 'demo.py'), run_name='__main__')").body[0].value)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and dump(n)==signature]
    require(len(calls)==1,'Expected exactly one pinned native runpy entry')
    calls[0].func=ast.Name(id=RUN_HOOK,ctx=ast.Load())
    return ast.fix_missing_locations(tree)


def execute_as_main(raw,filename):
    """Match runpy temporary __main__ semantics used by fyp_install."""
    name='__main__';prior=sys.modules.get(name);argv0=sys.argv[0]
    module=types.ModuleType(name)
    module.__dict__.update(__name__=name,__file__=str(filename),__package__='',
        __cached__=None,__loader__=None,__spec__=None)
    sys.modules[name]=module;sys.argv[0]=str(filename)
    try:
        exec(compile(raw,str(filename),'exec'),module.__dict__)
        return module.__dict__.copy()
    finally:
        if prior is None:sys.modules.pop(name,None)
        else:sys.modules[name]=prior
        sys.argv[0]=argv0


def run_demo(path,run_name='__main__'):
    require(run_name=='__main__','Native run name changed')
    expected=Path(os.environ['LIVEACT_ROOT'])/'source/LiveAct/demo.py'
    path=Path(path)
    require(path==expected and path.is_file() and not path.is_symlink() and path.resolve()==path,'Unexpected pinned native source')
    return execute_as_main(transform_demo_source(path.read_bytes()),path)
