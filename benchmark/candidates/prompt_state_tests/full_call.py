from pathlib import Path
import json,sys
W=Path(__file__).resolve().parents[3];sys.path.insert(0,str(W))
from benchmark.r13_full_call import report
job=Path(sys.argv[1]).resolve();data=report(job)
(job/'review/full-call-audit.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
print(json.dumps({'calls':sum(len(v) for v in data.values())}))
