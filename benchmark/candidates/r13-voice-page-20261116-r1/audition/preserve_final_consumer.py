"""Read the completed CPU consumer's original bytes; never repeat its check."""
from pathlib import Path
import base64, hashlib, importlib.util, json, time

H = Path(__file__).resolve().parent
D = H / 'final-consumer-byte-proof-r1'
assert not D.exists()
spec = importlib.util.spec_from_file_location('consumer_transport', H / 'stage.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
names = ['state/999936/final-qualification-consumer.json',
         'cpu-final-consumer-r1/receipt.json',
         'cpu-final-consumer-r1/final_qualification_consumer.py']
program = 'ROOT=' + repr(stage.ROOT) + '\nNAMES=' + repr(names) + '\n' + '''
from pathlib import Path
import base64,hashlib,json
r=Path(ROOT)
rows={}
for name in NAMES:
    raw=(r/name).read_bytes()
    rows[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
print(json.dumps(rows))
'''
response = stage.transport().run(program, 45)
rows = json.loads(response)
assert set(rows) == set(names)
D.mkdir()
proof = H / 'final-qualification-consumer.json'
before = proof.read_bytes()
(D / 'local-derived-before.json').write_bytes(before)
downloaded = {}
for name, row in rows.items():
    raw = base64.b64decode(row.pop('base64'), validate=True)
    assert len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256']
    dst = D / 'originals' / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    downloaded[name] = raw
original = downloaded[names[0]]
assert json.loads(original) == json.loads(before)
assert downloaded[names[2]] == (H / 'final_qualification_consumer.py').read_bytes()
p = json.loads(original)
qsha = hashlib.sha256((H / 'cpu-validation-complete.json').read_bytes()).hexdigest()
assert p['passed'] and p['qualification_sha256'] == qsha
assert p['actual_final_qualification_document'] and not p['qualification_functions_patched']
assert p['actual_GPU'] == p['actual_HTTP'] == p['actual_registrations'] == p['actual_previews'] == 0
proof.write_bytes(original)
receipt = dict(passed=True, original_remote_files=rows,
    local_derived_before_sha256=hashlib.sha256(before).hexdigest(),
    original_sha256=hashlib.sha256(original).hexdigest(),
    semantic_equality=True, remote_originals_unchanged=True,
    checks_repeated=0, GPU_or_models_started=0, epoch=time.time())
(D / 'receipt.json').write_bytes((json.dumps(receipt, indent=2)+'\n').encode())
print(json.dumps(receipt))
