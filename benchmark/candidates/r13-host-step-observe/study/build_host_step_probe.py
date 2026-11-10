"""Create an independent observer copy; reverse-AST proof removes only additions."""
import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
BASE=P/'deployment/r13-backend-observe-20261109-r1/revisions/AX'


def callmark(name, stamp=None):
    return ast.parse('_fyp_host_step.mark(_fyp_host_trace, '+repr(name)+(', '+stamp if stamp else '')+')').body[0]


def iscall(node, name):
    value=node.value if isinstance(node,(ast.Assign,ast.Expr)) else None
    if isinstance(value,ast.Subscript): value=value.value
    return isinstance(value,ast.Call) and ast.unparse(value.func)==name


class MarkCalls(ast.NodeTransformer):
    def __init__(self): self.sync=0; self.counts={}
    def visit(self,node):
        result=super().visit(node)
        if not isinstance(result,ast.stmt): return result
        names={'self._configure_cache_stage':('configure_start','configure_end'),
               'self.wan_i2v_model':('model_start','model_return'),
               'advance_denoise_step':('advance_start','advance_return')}
        for target,(start,end) in names.items():
            if iscall(result,target):
                self.counts[target]=self.counts.get(target,0)+1
                return [callmark(start),result,callmark(end)]
        if iscall(result,'torch.cuda.synchronize'):
            self.sync+=1; name='pre_sync' if self.sync==1 else 'tail_sync'
            return [callmark(name+'_start'),result,callmark(name+'_end')]
        if isinstance(result,ast.Assign) and isinstance(result.targets[0],ast.Name):
            name=result.targets[0].id
            if name=='step_started': return [result,callmark('original_timer_start','step_started')]
            if name=='wan_elapsed_ms': return [result,callmark('original_timer_end','step_started + wan_elapsed_ms / 1000')]
        if isinstance(result,ast.Return): return [callmark('function_return_ready'),result]
        return result


class RemoveObserver(ast.NodeTransformer):
    def visit_Import(self,node):
        return None if any(a.asname=='_fyp_host_step' for a in node.names) else node
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call) and ast.unparse(node.value.func).startswith('_fyp_host_step.'): return None
        return self.generic_visit(node)
    def visit_Assign(self,node):
        if isinstance(node.targets[0],ast.Name) and node.targets[0].id=='_fyp_host_trace': return None
        return self.generic_visit(node)
    def visit_Try(self,node):
        if any(isinstance(h,ast.ExceptHandler) and h.name=='_fyp_host_error' for h in node.handlers):
            out=[]
            for n in node.body:
                x=self.visit(n)
                if isinstance(x,list): out.extend(x)
                elif x is not None: out.append(x)
            return out
        return self.generic_visit(node)
    def visit_FunctionDef(self,node):
        if node.name=='_denoise_one_step':
            indices=[i for i,x in enumerate(node.args.kwonlyargs) if x.arg=='_fyp_phase_scope']
            for i in reversed(indices): del node.args.kwonlyargs[i]; del node.args.kw_defaults[i]
        return self.generic_visit(node)
    def visit_Call(self,node):
        node.keywords=[x for x in node.keywords if x.arg!='_fyp_phase_scope']
        return self.generic_visit(node)


def build(target):
    assert not target.exists(),'Independent probe directory must be new'
    manifest=json.loads((BASE/'manifest.json').read_text())['files']
    for name,digest in manifest.items(): assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest
    raw=(BASE/'worker-demo-V.py').read_bytes()
    text='\n'.join(x.rstrip(b'\r').decode('utf8') for x in raw.split(b'\n'))
    original=ast.parse(text); new=copy.deepcopy(original)
    fn=next(n for n in ast.walk(new) if isinstance(n,ast.FunctionDef) and n.name=='_denoise_one_step')
    line_start,line_end=fn.lineno,fn.end_lineno
    transformer=MarkCalls(); fn=transformer.visit(fn)
    assert transformer.sync==2 and transformer.counts=={'self._configure_cache_stage':1,'self.wan_i2v_model':2,'advance_denoise_step':1}
    fn.args.kwonlyargs.append(ast.arg(arg='_fyp_phase_scope')); fn.args.kw_defaults.append(ast.Constant(None))
    doc=fn.body[0]; body=fn.body[1:]
    init=ast.parse('_fyp_host_trace = _fyp_host_step.begin(self, _fyp_phase_scope, stage, stage_index, step_index)').body[0]
    guard=ast.parse('try:\n    pass\nexcept BaseException as _fyp_host_error:\n    _fyp_host_step.fail(_fyp_host_trace, type(_fyp_host_error).__name__)\n    raise\nfinally:\n    _fyp_host_step.finish(_fyp_host_trace, _fyp_phase_scope)').body[0]
    guard.body=body; fn.body=[doc,init,guard]; ast.fix_missing_locations(fn)
    new_fn='\n'.join('    '+x if x else '' for x in ast.unparse(fn).split('\n'))
    lines=text.split('\n'); candidate='\n'.join(lines[:line_start-1]+new_fn.split('\n')+lines[line_end:])
    needle='                step_kwargs = dict(\n'
    assert candidate.count(needle)==1
    candidate=candidate.replace(needle,needle+'                    _fyp_phase_scope=(run_id, rewind_controller),\n')
    tree=ast.parse(candidate)
    # Insert after all future imports (or before first ordinary import).
    first=next(n.lineno-1 for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) and not (isinstance(n,ast.ImportFrom) and n.module=='__future__'))
    lines=candidate.split('\n'); lines.insert(first,'import host_step_trace as _fyp_host_step'); candidate='\n'.join(lines)
    tree=ast.parse(candidate)
    reversed_tree=RemoveObserver().visit(copy.deepcopy(tree))
    assert ast.dump(original)==ast.dump(reversed_tree),'Observer removal must restore exact original AST'
    compile(candidate,'independent-worker','exec')
    target.mkdir(parents=True)
    for name in manifest:
        if name!='worker-demo-V.py': (target/name).write_bytes((BASE/name).read_bytes())
    (target/'worker-demo-V.py').write_text(candidate,encoding='utf8',newline='\n')
    (target/'host_step_trace.py').write_bytes(Path(__file__).with_name('host_step_trace.py').read_bytes())
    proof=dict(base='816064 AX frozen source (read-only)',base_manifest_sha256=hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),
               base_worker_sha256=hashlib.sha256(raw).hexdigest(),base_raw_LF_function=[line_start,line_end],
               independent_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in target.iterdir()},
               reverse_AST_equal=True,original_sync_calls_in_method=2,model_call_sites=2,
               default_enabled=False,flag='LIVEACT_HOST_STEP_PHASE_TRACE',marks_cap=32,
               active_job=None,reservation=None,CPU_qualified=False,GPU_qualified=False,
               scope='Main-worker denoise function only. Producer remains original; not dual-owner capture qualification. Host boundaries only; backend/reserve source retained byte-for-byte from AX.')
    (target.parent/(target.name+'-build.json')).write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    print(json.dumps(proof))

if __name__=='__main__': build(Path(sys.argv[1]))
