"""Record only the new local draft; no remote lifecycle operations."""
from pathlib import Path
import hashlib
import json
import subprocess
import time

P = Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project').resolve(strict=True)
W = Path(__file__).resolve().parent
S = P / 'deployment/r13-voice-multisentence-study-20261111-r1'
F = S / 't6-feedback-study-20261111-r1'
N = P / 'deployment/r13-voice-t6-diagnostic-20261111-r1'
OLD = P / 'deployment/r13-voice-multisentence-20261111-r1'
R = N / 'local-runtime-probes-r1'
POLL = F / 'heartbeats/20261111-063113-r1'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read(path):
    return json.loads(path.read_bytes().decode('utf-8-sig'))

def save(path, value):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')

def rel(path):
    return path.relative_to(P).as_posix()

failure_dir = N / 'local-handoff-failure-r1'
assert not failure_dir.exists()
failure_dir.mkdir()
original_script = W / 'save_t6_controller_local.py'
(failure_dir / 'save_t6_controller_local.py').write_bytes(original_script.read_bytes())
failure_stderr = """Traceback (most recent call last):
  File "C:\\Users\\chikitwong\\.codex\\visualizations\\2026\\10\\15\\01a13f97-ac02-7713-8014-cdfc72af42a5\\save_t6_controller_local.py", line 49, in <module>
    assert sha((N / name).read_bytes()) == row['sha256'], name
                                           ~~~^^^^^^^^^^
TypeError: string indices must be integers, not 'str'
"""
(failure_dir / 'stderr.log').write_text(failure_stderr, encoding='utf8')
save(failure_dir / 'receipt.json', {
    'script_sha256': sha(original_script.read_bytes()), 'returncode': 1,
    'stderr_sha256': sha((failure_dir / 'stderr.log').read_bytes()),
    'stderr_capture_scope': 'Exact visible traceback text copied from exec_command result; not a redirected raw process-byte log.',
    'phase': 'Local handoff metadata writer, before any project write or process query.',
    'cause': 'The draft source manifest stores each value as a SHA string; initial writer assumed a nested sha256 object.',
    'correction': 'Read the actual manifest shape and compare the direct string; candidate source and 19 tests unchanged.',
    'new_validation_failure': False, 'HPC_or_GPU_action': False,
    'scope': 'Preserved tooling failure; not a runtime or model synthesis failure.', 'epoch': time.time()
})

build = read(N / 'build-receipt.json')
validation = read(R / 'receipt.json')
poll = read(POLL / 'checks.json')
assert build['passed'] and build['compiled_modules'] == 170 and build['candidate_source_files'] == 223
assert validation['passed'] and validation['tests'] == 19 and validation['subordinate_negative_cases'] == 27
assert validation['failures'] == validation['errors'] == 0
assert validation['actual_loopback_HTTP_requests'] == 48
assert all(row['server_thread_exited'] for row in validation['HTTP_fixtures'])
assert validation['actual_model_synthesis_requests'] == validation['actual_GPU_jobs'] == validation['actual_reservations'] == 0
assert validation['full_qualification'] is validation['frozen'] is validation['staged'] is False
assert validation['predecessor_unchanged'] and validation['completed_predecessor_files_verified'] == 221
assert poll['passed'] and poll['monitors_absent'] and poll['locks_free']
assert poll['budget_commitment'] == '442.952009'
assert sha((N / 'candidate-source-manifest.json').read_bytes()) == validation['source_manifest_sha256']
assert sha((R / 'test_t6_candidate_local.py').read_bytes()) == validation['test_sha256']
assert sha((F / 't6-diagnostic-plan.json').read_bytes()) == '78d3fa8372ba919079d8d7e476a6f22d1387d7e6409b08b6276397692c0947a4'
manifest = read(N / 'candidate-source-manifest.json')
for name, row in manifest['files'].items():
    assert sha((N / name).read_bytes()) == row, name
for filename in ('voice-source-manifest.json', 'cpu-validation-complete.json', 'job.json', 'reservation.json',
                 'uploaded.json', 'payload/job-binding.json'):
    assert not (N / filename).exists(), filename
old_manifest = read(OLD / 'voice-source-manifest.json')
for name, row in old_manifest['files'].items():
    expected = row['sha256'] if isinstance(row, dict) else row
    assert sha((OLD / name).read_bytes()) == expected, name

query = (
    "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
    "$rows=@(Get-CimInstance Win32_Process | Where-Object { "
    "$_.Name -match '^pythonw?\\.exe$' -and ("
    "$_.CommandLine -match '(?:test_t6_candidate_local|build_t6_candidate|poll_t6_local_20261111_063113)\\.py' -or "
    "$_.CommandLine -match 'r13-voice-t6-diagnostic-20261111-r1[\\\\/](?:monitor|operator|export|payload[\\\\/]reference_(?:controller|entry))\\.py'"
    ") } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); "
    "ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
)
proc = subprocess.run(['powershell', '-NoProfile', '-Command', query], capture_output=True,
                      text=True, encoding='utf8', timeout=30)
assert proc.returncode == 0, proc.stderr
rows = json.loads(proc.stdout)
assert rows == [], rows
save(R / 'local-process-check.json', {
    'passed': True, 'query': query, 'returncode': proc.returncode,
    'stdout': proc.stdout, 'stderr': proc.stderr, 'actual_full_commands': rows,
    'scope': 'Read-only Windows full command lines for this draft builder/test/poll and candidate runtime processes.',
    'all_fixture_HTTP_threads_exited': True, 'epoch': time.time()
})
next_action = (
    'Continue from the new independent T6 candidate, not the completed 822300 deployment. '
    'Adapt the new complete qualification harness and native installed protocol/adapter/tokenizer probe for all 16 reference-only requests, '
    'including the 1002/1003 seeds and predeclared early/late repeats. '
    'Prepare new revision/source manifests, then stage only the independent candidate for CPU-only qualification; '
    'new complete AX/AY, HTTP/WebRTC, entry, source/model, allocator, TTS/VAD, whole-module compile/actual import, '
    'cleanup and independent final audit are still required. Final execution freeze, private source publication and a fresh budget gate '
    'must precede any reservation or GPU. Do not rerun unchanged local probes or any completed-job qualification. '
    'No model requests, registration, catalogue/production change, extra request, automatic retry or buffer transfer.'
)
scope = {
    'state': 'T6_CONTROLLER_LOCAL_PROBES_CHECKED_FULL_QUALIFICATION_REQUIRED',
    'path': rel(N), 'continuation': rel(N / 'continuation.json'),
    'execution_plan': rel(N / 'reference-execution-plan.json'),
    'runtime_plan': rel(N / 'payload/reference-plan.json'),
    'runtime_plan_sha256': sha((N / 'payload/reference-plan.json').read_bytes()),
    'source_study': rel(F), 'original_study_plan_sha256': sha((F / 't6-diagnostic-plan.json').read_bytes()),
    'source_manifest': rel(N / 'candidate-source-manifest.json'),
    'source_manifest_sha256': validation['source_manifest_sha256'],
    'source_manifest_is_execution_freeze': False,
    'candidate_source_files': 223, 'whole_modules_compiled': 170,
    'controller_implemented': True, 'operator_implemented': True,
    'monitor_implemented': True, 'export_implemented': True,
    'actual_import_scope': 'New Windows client/controller/entry/operator/monitor/export modules; no torch/CUDA/model.',
    'local_validation': rel(R / 'receipt.json'), 'local_tests': 19, 'negative_subcases_within_tests': 27,
    'actual_loopback_HTTP_requests': 48, 'HTTP_scope': 'Three sequences of 16 silent synthetic-PCM fixture responses.',
    'partial_HTTP_scope': 'First response interrupted after exactly 1000 bytes; all bytes retained, no retry; remaining declared attempts recorded.',
    'lifecycle_scope': 'Terminal, settlement, export and ambiguous submission cases use explicit scheduler/lifecycle fixtures.',
    'request_count': 16, 'distinct_request_body_hashes': 14,
    'predeclared_identical_request_pairs': [[1, 16], [2, 15]],
    'registration_performed': False, 'authentication_changed': False, 'public_catalog_changed': False, 'production_changed': False,
    'original_audio_changed': False, 'new_real_voice_samples': 0, 'model_loaded': False, 'CUDA_initialized': False,
    'new_GPU_jobs': 0, 'new_reservations': 0, 'binding': None, 'job': None,
    'full_qualification': False, 'staged': False, 'frozen': False, 'execution_allowed': False,
    'new_source_published': False, 'predecessor_frozen_files_unchanged': 221,
    'read_only_status': rel(POLL / 'receipt.json'), 'process_check': rel(R / 'local-process-check.json'),
    'limitations': validation['limitations'], 'next': next_action, 'epoch': time.time()
}
save(N / 'local-preparation-complete.json', scope)
save(N / 'qualification-work-plan.json', {
    'execution_allowed': False, 'full_qualification': False, 'staged': False, 'frozen': False,
    'scope': 'Work remaining for this new independent candidate; read-only predecessor templates are not new receipts.',
    'completed_this_stage': ['New draft runtime/controller/lifecycle', '170 whole modules compiled',
                             '19 Windows local tests with explicit fixture scope and 48 actual loopback HTTP requests'],
    'next': next_action,
    'template_adaptations_required': [
        {'template': rel(OLD / 'payload/test_reference_deployment.py'),
         'new_scope': 'New candidate root; 16 requests and exact seeds [1001]*10+[1002]*2+[1003]*2+[1001]*2; actual Linux owned-process cleanup and competing-process lock.'},
        {'template': rel(OLD / 'payload/native_multisentence_probe.py'),
         'new_scope': '16 actual installed protocol/adapter/tokenizer prompts, all native inline reference, no ref_text; resolver/engine fixtures explicit; CUDA uninitialized.'},
        {'template': rel(OLD / 'check_reference.py'),
         'new_scope': 'New independent reference/native/T6 validation and actual module imports; preserve original runtime/scope/entry/voice/gateway checks and explicit fixtures.'},
        {'template': rel(OLD / 'run-cpu-qualification.py'),
         'new_scope': 'New candidate/revisions/source manifests and separate qualification run; full AX/AY, HTTP/WebRTC, allocator/TTS/VAD/browser/source/model qualification.'},
        {'template': rel(OLD / 'finalize-cpu-qualification.py'),
         'new_scope': 'Audit only new actual CPU receipts, new counts/native16/hash bindings, all process cleanup, original budget policy; do not inherit old success.'}
    ],
    'templates_executed_this_turn': False, 'old_qualification_reused': False,
    'required_before_GPU': ['New complete qualification', 'Independent final audit', 'Execution freeze and source publication',
                            'Real current budget gate', 'New independent reservation/binding'],
    'epoch': time.time()
})

backup = N / 'handoff-before'
backup.mkdir()
updates = {}
targets = [F / 'continuation.json', F / 'preparation-complete.json', S / 'continuation.json',
           N / 'continuation.json', N / 'reference-execution-plan.json']
for path in targets:
    raw = path.read_bytes()
    target_rel = rel(path)
    dest = backup / target_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as stream:
        stream.write(raw)
    doc = json.loads(raw.decode('utf-8-sig'))
    doc['pending_t6_candidate'] = scope
    doc['latest_read_only_receipt'] = rel(POLL / 'receipt.json')
    doc['updated_epoch'] = time.time()
    doc['automation_prompt_update_pending'] = True
    if path.name == 'continuation.json':
        doc['next'] = next_action
        if 'next_check' in doc:
            doc['next_check'] = next_action
        doc['active_work']['pending_t6_candidate'] = scope
        doc['active_work']['next'] = next_action
        assert doc['active_work'].get('binding') is None and doc['active_work'].get('job') is None
    if path == N / 'continuation.json':
        doc['state'] = scope['state']
        doc['active_work']['phase'] = 'local_probes_checked_full_qualification_required'
        doc['active_work']['state'] = scope['state']
    elif path == N / 'reference-execution-plan.json':
        doc['state'] = scope['state']
        doc['missing'] = [
            'New actual HPC CPU imports and native protocol/adapter/tokenizer validation for all 16 requests.',
            'New complete AX/AY, CPU HTTP/WebRTC, entry, source/model, allocator, TTS/VAD/browser qualification.',
            'Independent final audit, final source manifest/execution freeze, private source publication and live budget gate.'
        ]
    if path == S / 'continuation.json':
        doc['historical_payload_fields_scope'] = 'Any previous source_payload_sha256/qualification_sha256 fields refer only to completed 822300; the pending T6 candidate has no qualification or GPU binding.'
    encoded = (json.dumps(doc, ensure_ascii=False, indent=2) + '\n').encode('utf8')
    assert path.read_bytes() == raw, target_rel
    path.write_bytes(encoded)
    assert path.read_bytes() == encoded
    updates[target_rel] = {
        'backup': dest.relative_to(N).as_posix(), 'before_sha256': sha(raw), 'after_sha256': sha(encoded)
    }
save(backup / 'manifest.json', updates)
(N / 'save_local_handoff.py').write_bytes(Path(__file__).read_bytes())
save(POLL / 'local-preparation-receipt.json', {
    'path': rel(N / 'local-preparation-complete.json'), 'sha256': sha((N / 'local-preparation-complete.json').read_bytes()),
    'new_GPU_jobs': 0, 'new_reservations': 0, 'execution_allowed': False,
    'full_qualification': False, 'handoff_updates': updates,
    'budget_commitment_cny_at_readonly_poll': '442.952009', 'epoch': time.time()
})
assert sha((F / 't6-diagnostic-plan.json').read_bytes()) == scope['original_study_plan_sha256']
print(json.dumps({'passed': True, 'new_candidate': rel(N), 'local_tests': 19,
                  'full_qualification': False, 'staged': False, 'frozen': False,
                  'actual_local_processes': len(rows), 'handoff_files': len(updates),
                  'new_GPU_jobs': 0, 'new_reservations': 0}))



