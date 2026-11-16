"""Prepare an exact reviewable source/text package without changing Git."""
from pathlib import Path
import hashlib, json, re, subprocess, time

N = Path(__file__).resolve().parent
P = N.parent.parent
R = N.parent / 'r13-voice-registered-audition-20261116-r3'
G = P / 'fyp-realtime-avatar'
D = N / 'publication-preparation-r1'
PREFIX = 'benchmark/candidates/r13-voice-page-20261116-r1'
sha = lambda raw: hashlib.sha256(raw).hexdigest()
read = lambda path: json.loads(path.read_bytes())
def git(*args):
    return subprocess.check_output(['git', '-C', str(G), *args])
head = git('rev-parse', 'HEAD').decode().strip()
index = git('diff', '--cached', '--raw', '-z')
assert head == 'b3b17b730f722c68d9256ec02a50498db30af01f'
assert sha(index) == '82e5d4d3b4c56584b4c80532aa9fa47d6d2f4a1ca73d87321053e10e299257f0'
assert len([x for x in git('diff', '--cached', '--name-only', '-z').split(b'\0') if x]) == 132
assert not (G/PREFIX).exists() and not D.exists()
source = read(R/'voice-source-manifest.json')
freeze = read(R/'execution-freeze-manifest.json')
q = read(R/'cpu-validation-complete.json')
proof = read(R/'final-qualification-consumer.json')
assert freeze['files'] == source['files'] and freeze['execution_frozen']
assert source['kind'] == 'CPU_CANDIDATE_SOURCE_SNAPSHOT' and source['execution_frozen'] is False
assert q['passed'] and read(R/'qualification-uploaded.json')['passed']
assert read(R/'independent-final-audit.json')['passed']
for name, digest in {**source['files'], **q['evidence']}.items():
    assert sha((R/name).read_bytes()) == digest, name
assert proof['passed'] and proof['qualification_sha256'] == sha((R/'cpu-validation-complete.json').read_bytes())
assert proof['actual_final_qualification_document'] and not proof['qualification_functions_patched']
assert read(R/'final-consumer-byte-proof-r1/receipt.json')['original_sha256'] == sha((R/'final-qualification-consumer.json').read_bytes())
assert not (R/'job.json').exists() and not (R/'reservation.json').exists()
staged = read(N/'validation/gateway-r1/source-manifest.json')['files']
current = {f.relative_to(N/'app').as_posix(): dict(bytes=f.stat().st_size, sha256=sha(f.read_bytes()))
           for f in (N/'app').rglob('*') if f.is_file()}
assert set(current) == set(staged)
assert [name for name in current if current[name]['sha256'] != staged[name]['sha256']] == ['engine/tests/test_image_voice_session.py']
assert read(N/'validation/gateway-r4/receipt.json')['exit'] == 0
assert b'11 passed' in (N/'validation/gateway-r4/stdout.raw').read_bytes()
assert read(N/'validation/http-r1/receipt.json')['exit'] == 0
assert read(N/'validation/browser-r2/result.json')['passed']

D.mkdir()
base = D/'package'/PREFIX
base.mkdir(parents=True)
rows, omitted = {}, {}
binary = {'.wav','.mp3','.mp4','.webm','.png','.jpg','.jpeg','.so','.zip','.pyc','.pyd','.dll'}
def copy(src, rel):
    assert src.is_file() and src.resolve().is_relative_to(P.resolve())
    raw = src.read_bytes()
    if src.suffix.lower() in binary or '.so.' in src.name:
        omitted[rel] = dict(bytes=len(raw), sha256=sha(raw), source=src.relative_to(P).as_posix())
        return
    raw.decode('utf-8-sig')
    assert b'\0' not in raw, rel
    dst = base/rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    rows[PREFIX+'/'+rel] = dict(bytes=len(raw), sha256=sha(raw), source=src.relative_to(P).as_posix(), derived=False)
def generated(rel, value):
    raw = (value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()
    dst = base/rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    rows[PREFIX+'/'+rel] = dict(bytes=len(raw), sha256=sha(raw), derived=True)

names = set(source['files']) | set(q['evidence'])
names |= {'cpu-validation-complete.json','voice-source-manifest.json','qualification-uploaded.json',
          'qualification-transfer-manifest.json','qualification-source-staged.json','cpu-transfer-manifest.json',
          'final-qualification-consumer.json','source-freeze-receipt.json'}
names |= {f.name for f in R.glob('*.py') if f.name not in {'prepare_private_publication.py','publish_private_candidate.py'}}
for directory in ('tests','provenance','local-schema-r2','local-controller-run-r1','local-controller-run-r2',
                  'local-lifecycle-run-r2','lifecycle-budget-correction-r1','qualification-byte-alignment-r1',
                  'final-consumer-run-r1','final-consumer-byte-proof-r1','independent-audit-run-r1'):
    names |= {f.relative_to(R).as_posix() for f in (R/directory).rglob('*') if f.is_file() and f.suffix != '.pyc'}
for name in sorted(names): copy(R/name, 'audition/'+name)

initial = read(N/'provenance/base-before-feature.json')['files']
overlays = set(read(N/'provenance/voice-overlay.json'))
overlays |= {name for name,row in current.items() if initial.get(name) != row['sha256']}
for name in sorted(overlays): copy(N/'app'/name, 'interactive-page/app/'+name)
for directory in ('provenance','tests','validation'):
    for f in sorted((N/directory).rglob('*')):
        if f.is_file() and f.suffix.lower() in {'.json','.py','.raw','.log','.txt','.cjs','.js','.png','.zip'}:
            copy(f, 'interactive-page/'+f.relative_to(N).as_posix())
copy(N/'browser-validation/check-ui.cjs', 'interactive-page/browser-validation/check-ui.cjs')
for name in ('stage_cpu_gateway.py','run_cpu_gateway.py','run_cpu_gateway_r2.py','run_cpu_gateway_r3.py',
             'run_cpu_gateway_r4.py','stage_pytest_tooling.py','repair_cpu_gateway_harness.py',
             'correct_image_test_fixture.py','prepare_private_update.py','cost-plan-current.json'):
    copy(N/name, 'interactive-page/'+name)
for name in ('verdict.json','export-byte-proof.json'):
    copy(P/'output/r13-voice-registered-audition-20261112-r2/job-844368/review'/name, 'previous-failure/'+name)
generated('interactive-page/current-source-manifest.json', dict(
    kind='CPU_PAGE_SOURCE_SNAPSHOT', files=current, source_files=len(current), base_files=len(initial),
    base_commit=head, retained_voice_overlay_source='provenance/voice-overlay.json',
    changed_from_initial_overlay=sorted(overlays), source_scope='Page gateway/HTTP/browser CPU validation only; full avatar qualification pending',
    uploaded_gateway_snapshot='validation/gateway-r1/source-manifest.json',
    post_upload_change='Only engine/tests/test_image_voice_session.py fixture metadata; read-only overlay verified in gateway-r4',
    execution_frozen=False, full_avatar_qualified=False, actual_GPU=False))
generated('interactive-page/validation-scope.json', dict(
    actual_HTTP_tests_passed=17, headless_browser_cases_passed=5,
    gateway_r3=dict(passed=98,failed=1,errors=11,deselected=2),
    gateway_r4=dict(new_image_voice_cases_passed=11, test_only_metadata_corrected=True),
    preserved_limitation='The remaining prior sample-list test expects 16 Hindi WAV assets omitted from the Git archival base; authentication 401 assertions passed. Two GPU2 deployment/network tests are outside this CPU package.',
    real_entire_gateway_import=True, real_FastAPI_WebSocket=True, real_image_apply_and_wait=True,
    model_and_session_outcomes_are_fixtures=True, no_physical_microphone_or_audible_review=True,
    full_avatar_GPU_qualified=False, playable_interactive_service_delivered=False))
generated('admission-review.json', dict(
    audition_qualification_sha256=sha((R/'cpu-validation-complete.json').read_bytes()),
    audition_source_manifest_sha256=sha((R/'voice-source-manifest.json').read_bytes()),
    execution_freeze_sha256=sha((R/'execution-freeze-manifest.json').read_bytes()),
    final_consumer_sha256=sha((R/'final-qualification-consumer.json').read_bytes()),
    final_document_gap_closed_on_CPU=True, full_avatar_qualified=False,
    new_GPU_execution_allowed=False,
    remaining_admission_gates=['Exact-package private main publication and byte proof','Live source/qualification/normal NSS and empty-lane checks','Current authorized600 budget and new1H100/60min reservation','Held batch byte identity before one release; unique monitor'],
    preserve_old132=True, original403_publication=head))
generated('omitted-assets.json', omitted)
generated('.gitattributes', '* -text\nREADME*.md text eol=lf\n')
generated('README.md', '''# Registered voice repair and interactive image/voice selection

Job844368 loaded the models and passed real normal-NSS/RUNNING/GPU/health checks, then failed before any registration because the client expected an older qualification JSON layout. It produced no new auditions or demo; all owned processes were reaped and its782seconds cost0.521334CNY. [Original verdict](previous-failure/verdict.json).

The independent r3 audition candidate uses one strict qualification schema. Its235runtime sources/177Python modules passed20fresh CPU gates. [Qualification](audition/cpu-validation-complete.json), [scope](audition/semantic-qualification.json), [independent audit](audition/independent-final-audit.json), [separate execution freeze](audition/execution-freeze-manifest.json). The earlier CPU snapshot keeps its original non-frozen label. An additional [actual final-document consumer](audition/final-qualification-consumer.json) passed through actual gateway.main and registered_entry.run with source/evidence checks and full ffmpeg conversions unpatched. Scheduler/ready/Trial transport are explicit fixtures: zero HTTP registrations, GPU or model loads. [Exact remote original-byte proof](audition/final-consumer-byte-proof-r1/receipt.json).

The page adds image catalog/upload/selection and voice selection/preview. Choices are pinned for a session; ending unlocks both; disconnecting during image preparation cancels owned work. Upload keeps the existing authenticated route. The default image remains the exact official_neutral original. [Page snapshot](interactive-page/current-source-manifest.json), [scope and preserved failures](interactive-page/validation-scope.json).17real HTTP tests,5headless Edge fixture cases,98prior gateway cases and11new integration cases have passing evidence. The original failures and test-only repairs remain separate. One old Hindi sample-list test lacks its16omitted media assets; two private GPU2 deployment tests are out of scope. Models/session outcomes and browser microphone/signaling/audio are fixtures. These results do not qualify or deliver a real full-avatar service.

Next: exact private publication, live gates and one new1H100/60-minute audition capped2.40CNY, with exactly two registrations and15previews, no retries. Voice quality is not accepted and no final preferred voice is selected. Full avatar deployment still needs separate source composition/qualification. The proposed3H100/120-minute full demo cap is14.40CNY; combined caps16.80CNY under the authorized600total/550compute/50buffer. [Cost plan](interactive-page/cost-plan-current.json), [admission conditions](admission-review.json).

The new matched S1/R5 demos retain direct QA, active-speech interruption, complete action, action stop and action interruption followed by complete new QA, including original p11/p12. Both audio sides, original speed, waits, stalls, failures, natural tails, silent-mouth and cancellation-leak checks remain. Previous38groups/528chapters stay unchanged.

This package contains only source/text and provenance, including documented failures. [Binary/media omissions](omitted-assets.json) remain locally/HPC; it is not a standalone deployment. Old132staged files remain separate. Preparation does not stage, commit or push.
''')
generated('README.zh-CN.md', '''# 登记试听修复与页面换图、换音色

844368已实际通过正常NSS、RUNNING、GPU身份和模型健康检查，随后因客户端仍读取旧资格JSON结构，在登记前失败；没有新试听或demo。归属进程已全部退出，782秒结算0.521334元。[原失败证明](previous-failure/verdict.json)保留。

新独立r3使用统一严格资格结构，235份运行源码、177个Python模块完成20项全新CPU检查。[资格](audition/cpu-validation-complete.json)、[范围](audition/semantic-qualification.json)、[独立终审](audition/independent-final-audit.json)、[单独执行冻结](audition/execution-freeze-manifest.json)。原CPU快照仍保留未冻结标签。额外的[真实最终文件入口检查](audition/final-qualification-consumer.json)将最终资格文件送入实际gateway.main和registered_entry.run，真实核源码/证据SHA并全长ffmpeg转换，未替换资格函数；调度、ready和Trial传输明确为替身，真实HTTP登记、GPU、模型均为0。[远端原字节证明](audition/final-consumer-byte-proof-r1/receipt.json)。

页面已实现图片目录、上传、选择、预览以及声音选择、试听；开始交互时固定选择，结束后可更换，准备过程中断开会清理归属任务。上传沿用原认证。默认图仍是指定official_neutral原图。[页面源码快照](interactive-page/current-source-manifest.json)、[验证范围与保留失败](interactive-page/validation-scope.json)。17项真实HTTP检查、5项Edge替身场景、98项原网关检查和11项新增集成检查已有通过证据，初失败及测试修正分开保存。原Hindi样例列表仍缺Git包未含的16段媒体；2项GPU2私有部署检查不属此范围。模型/Session和浏览器麦克风、信令、播放仍是替身，不能据此宣布真实数字人服务已完成。

下一步先完成本包私有发布及实时门，再进行最多1张H100、60分钟、2.40元的新试听：严格2次登记、15次preview，无重试。尚无声音质量通过或最终音色优选。完整数字人仍需独立源码组合及资格；计划3张H100、120分钟，上限14.40元。两项上限合计16.80元，使用已授权600元总额、550元计算、50元缓冲。[费用方案](interactive-page/cost-plan-current.json)、[运行前条件](admission-review.json)。

S1/R5完整新demo保留直接问答、旧声进行时打断、完整动作、动作中停止、动作中打断后完整新问答及原p11/p12。保留双方原声原速、全部等待卡顿失败、自然尾、静默嘴动和取消泄漏核验。旧38组528章不改。

本包仅源码、文本及失败证明；[省略的媒体/二进制](omitted-assets.json)保留本地/HPC，本包不可单独直接部署。原132暂存独立保留，本次准备不暂存、提交或推送。
''')

assert git('diff','--cached','--raw','-z') == index and git('rev-parse','HEAD').decode().strip() == head
links = []
for name in ('README.md','README.zh-CN.md'):
    for link in re.findall(r'\]\(([^)]+)\)', (base/name).read_text(encoding='utf8')):
        assert '://' not in link and (base/link).is_file(), link
        links.append(link)
for name,row in rows.items():
    raw = (D/'package'/name).read_bytes()
    assert sha(raw) == row['sha256'] and len(raw) == row['bytes']
plan = dict(repository='https://github.com/Chikit-WONG/fyp-realtime-avatar', branch='main',
    base_HEAD=head, destination_prefix=PREFIX, files=rows, file_count=len(rows), bytes=sum(r['bytes'] for r in rows.values()),
    new_media_files=0, qualification_sha256=sha((R/'cpu-validation-complete.json').read_bytes()),
    local_package=(D/'package').relative_to(P).as_posix(), existing_pending_staged_files=132,
    existing_staged_raw_sha256=sha(index), Git_index_unchanged=True, commit_or_push=False,
    GitHub_authorization_for_this_new_package_received=False, exact403_already_published=head, epoch=time.time())
(D/'plan.json').write_bytes((json.dumps(plan,ensure_ascii=False,indent=2)+'\n').encode())
verification=dict(passed=True,files=len(rows),bytes=plan['bytes'],new_media_files=0,
    relative_links_checked=len(links),existing132_unchanged=True,plan_sha256=sha((D/'plan.json').read_bytes()))
(D/'verification.json').write_bytes((json.dumps(verification,indent=2)+'\n').encode())
print(json.dumps(verification))
