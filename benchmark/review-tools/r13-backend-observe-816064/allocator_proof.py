from pathlib import Path
import json,sys
J=Path(sys.argv[1]).resolve();R=J/'review';assert (R/'blind-observations.json').exists();out={}
for s in J.glob('step-*'):
 label=s.name.split('-',2)[2];d=json.loads((s/'allocator-runtime.json').read_text());assert d['passed'] and d['cuda_initialized'] is False
 assert label in ('AW','AX') and d['pinned_use_cuda_host_register'] is True and d['pinned_num_register_threads']==8
 out[label]=d
(R/'allocator-proof.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
