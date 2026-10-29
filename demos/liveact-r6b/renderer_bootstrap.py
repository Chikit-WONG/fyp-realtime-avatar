"""Explicit, process-local UUID compatibility for the unchanged frozen G renderer.

The only inserted statement is after the original pre-torch rank cache setup.
The original file is hash-checked and executed in memory; it is never rewritten.
"""
import ast
import copy
import errno
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
import uuid

MANUAL_ROOT = Path('/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8')
RUNTIME_ROOT = Path('/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3')
RENDERER_SHA256 = 'e45dce3c3942741b3fbd554c2c4ebe97e222c3f4c4c05ee89fad93e00f7956e0'
CACHE_SHA256 = 'd8be5783061340d671417741f3c93838bf9e03f3a5699f8d3b55481eeb7be8ee'
FP8_SHA256 = '77baeac4cbfe13f401851d398582ce0609c1c89871fc24b267d141879619f69d'
DEMO_SHA256 = '5a1b905c3cdbea63152db9d416dfcd018f5974aff7f2ca99b33c68d6faf4b637'
CONDA_ROOT = Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs')
W8A8 = 'vllm.model_executor.layers.quantization.utils.w8a8_utils'
INJECTED_NAME = '_fyp_explicit_uuid_prepare_rank'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned_bytes(path, expected):
    require(path.is_file() and not path.is_symlink(), 'Missing ordinary pinned source: ' + str(path))
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, 'Frozen source digest changed: ' + str(path))
    return data


def ordinary_owned_directory(path):
    """No symlink traversal; only the user's explicitly named runtime folders."""
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and not path.is_symlink() and path.resolve() == path,
            'Expected ordinary owned directory: ' + str(path))
    require(not any(parent.is_symlink() for parent in path.parents), 'Symlink ancestor refused')


def writable_path_context(environment):
    require(environment.get('FYP_MANUAL_ROOT') == str(MANUAL_ROOT)
            and environment.get('LIVEACT_ROOT') == str(RUNTIME_ROOT), 'Unexpected path-probe roots')
    job = environment.get('SLURM_JOB_ID', '')
    require(re.fullmatch(r'[1-9][0-9]*', job) is not None, 'Missing current path-probe job')
    out = MANUAL_ROOT / 'results' / job
    for directory in (MANUAL_ROOT, MANUAL_ROOT / 'results', out,
                      RUNTIME_ROOT / 'source/LiveAct'):
        ordinary_owned_directory(directory)
    return job, out


def prepare_writable_paths():
    """Host-side preparation: create ONLY two fresh job-scoped subdirectories."""
    job, out = writable_path_context(os.environ)
    require(not any(out.iterdir()), 'Job output must be fresh before writable-path setup')
    for name in ('uploads', 'hls_output'):
        # The original destinations must already exist; never create/modify them.
        ordinary_owned_directory(RUNTIME_ROOT / 'source/LiveAct' / name)
    for name in ('uploads', 'hls_output'):
        (out / name).mkdir(mode=0o700)
        ordinary_owned_directory(out / name)
    return {'job_id': job, 'prepared': True, 'job_output': str(out)}


def writable_roundtrip(source, target):
    ordinary_owned_directory(source)
    ordinary_owned_directory(target)
    first, second = source.stat(), target.stat()
    require((first.st_dev, first.st_ino) == (second.st_dev, second.st_ino),
            'Writable target is not bound to the exact job folder')
    require(not (os.statvfs(target).f_flag & os.ST_RDONLY), 'Job target mount is read-only')
    name = '.fyp-path-probe-' + uuid.uuid4().hex
    directory = target / name
    directory.mkdir(mode=0o700)  # Exercise the same task-directory creation as /fyp/render.
    target_file = directory / 'roundtrip.bin'
    source_file = source / name / 'roundtrip.bin'
    payload = b'FYP job-isolated runtime-path probe\n'
    created = False
    try:
        fd = os.open(target_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        created = True
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        require(source_file.read_bytes() == payload, 'Job upload readback differs')
    finally:
        if created:
            target_file.unlink()
        directory.rmdir()  # Only our empty probe directory; never recursively delete.
    return {'source': str(source), 'target': str(target), 'same_inode': True,
            'task_directory_created': True, 'write_read_roundtrip': True, 'probe_removed': True}


def readonly_probe(path):
    require(os.statvfs(path).f_flag & os.ST_RDONLY, 'Frozen source mount is not read-only')
    # Do not truncate, create, or write any old source bytes, even on failure.
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
    except OSError as error:
        require(error.errno == errno.EROFS, 'Expected a read-only mount error for frozen source')
    else:
        os.close(fd)
        raise ValueError('Frozen source unexpectedly allowed a write-only open; no bytes were written')
    return {'path': str(path), 'mount_readonly': True, 'write_open_rejected_errno': errno.EROFS,
            'old_source_bytes_written': 0}


def probe_writable_paths():
    """Container/real Conda stdlib only; no CUDA, torch, models, or GPU allocation."""
    job, out = writable_path_context(os.environ)
    require(Path(sys.prefix).resolve() == CONDA_ROOT / 'liveact'
            and Path(sys.base_prefix).resolve() == CONDA_ROOT / 'liveact'
            and Path(sys.executable).resolve().is_relative_to(CONDA_ROOT / 'liveact')
            and (CONDA_ROOT / 'liveact/conda-meta/history').is_file(), 'Expected actual frozen LiveAct Conda')
    demo = RUNTIME_ROOT / 'source/LiveAct/demo.py'
    pinned_bytes(demo, DEMO_SHA256)
    protected = [RUNTIME_ROOT / name for name in ('source', 'models', 'deployment', 'vendor')]
    protected.append(CONDA_ROOT)
    for directory in protected:
        require(os.statvfs(directory).f_flag & os.ST_RDONLY, 'Protected mount became writable: ' + str(directory))
    readonly = readonly_probe(demo)
    rows = [writable_roundtrip(out / name, RUNTIME_ROOT / 'source/LiveAct' / name)
            for name in ('uploads', 'hls_output')]
    pinned_bytes(demo, DEMO_SHA256)
    reference=None
    if os.environ.get('FYP_REFERENCE_VALIDATION_PLAN'):
        sys.path.insert(0,str(RUNTIME_ROOT/'deployment'))
        sys.path.insert(0,str(MANUAL_ROOT/'deployment'))
        reference=load_reference_overlay()
    return {'job_id': job, 'root': str(MANUAL_ROOT), 'passed': True, 'gpu_used': False,
            'kind': 'actual_apptainer_conda_path_probe', 'writable_paths': rows,
            'readonly_source': readonly, 'protected_readonly_mounts': [str(p) for p in protected],
            'demo_sha256': DEMO_SHA256, 'old_source_unchanged': True,
            'reference_policy_validation':reference,'finished_epoch': time.time()}


def context(environment):
    require(environment.get('FYP_MANUAL_ROOT') == str(MANUAL_ROOT)
            and environment.get('LIVEACT_ROOT') == str(RUNTIME_ROOT), 'Unexpected G/manual root')
    job = environment.get('SLURM_JOB_ID', '')
    require(re.fullmatch(r'[1-9][0-9]*', job) is not None, 'Missing current Slurm job')
    rank = environment.get('LOCAL_RANK')
    require(rank in ('0', '1') and environment.get('RANK') == rank
            and environment.get('WORLD_SIZE') == '2', 'Expected two local renderer ranks')
    require(environment.get('FYP_BACKEND') == 'cudnn_norm'
            and environment.get('FYP_AUDIO_ADMISSION') == 'validated_stream'
            and environment.get('FYP_FIRST_BUFFER_S') in ('.55', '0.55'), 'Frozen G settings changed')
    require(environment.get('FYP_CONTINUITY_SPLICE') == '1'
            and environment.get('FYP_CONTINUITY_MAX_AHEAD_FRAMES') == '64'
            and environment.get('FYP_CONTINUITY_SESSION_LIMIT_SECONDS') == '180',
            'R6b continuity limits differ')
    return job, int(rank)


def insert_prepare(source):
    """Reject drift; prove all other AST nodes and their order remain identical."""
    tree = ast.parse(source)
    original = ast.dump(tree, include_attributes=False)
    require(not any(isinstance(n, ast.Name) and n.id == INJECTED_NAME for n in ast.walk(tree)),
            'Bootstrap name already present')
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main']
    require(len(mains) == 1, 'Expected one original renderer main')
    body = mains[0].body
    marker = ast.dump(ast.parse('cache_module.configure_rank_cache(report)').body[0], include_attributes=False)
    matches = [i for i, node in enumerate(body) if ast.dump(node, include_attributes=False) == marker]
    require(len(matches) == 1, 'Expected one direct pre-torch cache configuration')
    index = matches[0] + 1
    require(not any(isinstance(n, (ast.Import, ast.ImportFrom))
                    and any(a.name == 'torch' or a.name.startswith('triton') for a in n.names)
                    for node in body[:index] for n in ast.walk(node)), 'CUDA import moved ahead of rank cache')
    added = ast.parse(INJECTED_NAME + "(stage='renderer', cache_report_dir=report)").body[0]
    ast.copy_location(added, body[index - 1])
    body.insert(index, added)
    check = copy.deepcopy(tree)
    checked_main = next(n for n in check.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    del checked_main.body[index]
    require(ast.dump(check, include_attributes=False) == original, 'Unexpected AST change beyond explicit prepare')
    return ast.fix_missing_locations(tree)


def verify_cache(report_dir, job, rank):
    path = Path(report_dir) / f'hopper-cache-rank-{rank}.json'
    require(path.is_file() and not path.is_symlink(), 'Original rank cache receipt missing')
    value = json.loads(path.read_text())
    require(value.get('job_id') == job and value.get('rank') == rank
            and value.get('pid') == os.getpid()
            and value.get('configured_before_torch_and_triton') is True,
            'Cache receipt does not belong to this pre-torch worker')
    for name in ('TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH'):
        configured = value.get('directories', {}).get(name)
        require(configured and os.environ.get(name) == configured
                and Path(configured).is_dir() and str(configured).startswith('/tmp/liveact-hopper-'),
                'Rank cache environment changed')
    require('torch' not in sys.modules and 'triton' not in sys.modules,
            'Explicit compatibility must follow cache setup and precede torch/Triton')


def verify_visible_devices(proof):
    from cuda_gpu_identity import CudaDriver, pci_identity
    driver = CudaDriver()
    driver.initialize()
    require(driver.count() == 2, 'Renderer must see exactly its two proven GPUs')
    actual = [driver.device(index) for index in range(2)]
    for found, expected in zip(actual, proof['cuda_devices'][1:]):
        require(found['uuid'].lower() == expected['uuid'].lower()
                and pci_identity(found['pci_bus_id']) == pci_identity(expected['pci_bus_id']),
                'Container CUDA device differs from allocation UUID/PCI proof')
    return actual


def load_reference_overlay():
    """Pin modules before the frozen renderer prepends its original import paths."""
    folder=MANUAL_ROOT/'deployment'
    modules={}
    for name in ('reference_anchor','reference_catalog','continuity_splice','native_audio_timing','audio_snapshot','fyp_liveact_bridge'):
        path=folder/(name+'.py')
        require(path.is_file() and not path.is_symlink() and path.resolve()==path, 'Unsafe fixed-reference overlay source')
        prior=sys.modules.get(name)
        if prior is not None:
            require(Path(getattr(prior,'__file__','')).resolve()==path, 'Foreign overlay module already imported: '+name)
            module=prior
        else:
            spec=importlib.util.spec_from_file_location(name,path)
            require(spec is not None and spec.loader is not None, 'Cannot load exact reference overlay')
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module
            try:spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name,None)
                raise
        require(Path(module.__file__).resolve()==path, 'Reference overlay import resolved elsewhere')
        modules[name]=module
    catalog=modules['reference_catalog'].ReferenceCatalog.from_environment()
    require(catalog.path==MANUAL_ROOT/'assets/references/catalog.json', 'Catalog is outside the submitted package')
    anchor=catalog.get().anchor
    plan=modules['fyp_liveact_bridge'].validation_plan
    require(plan.job_id==os.environ['SLURM_JOB_ID'] and plan.plan_sha256==os.environ['FYP_REFERENCE_VALIDATION_SHA256'],
            'Reference overlay plan identity differs')
    return {'pose_policy':'anchored_reference','reference_input_sha256':anchor.input_sha256,
            'catalog_sha256':catalog.sha256,
            'references':{entry.id:entry.sha256 for entry in catalog.entries.values()},
            'validation_plan_sha256':plan.plan_sha256,'validation_plan_job_id':plan.job_id,
            'module_paths':{name:module.__file__ for name,module in modules.items()}}


def prepare_rank(*, stage, cache_report_dir):
    """Shared real import gate for both tiny preflight and the full renderer."""
    job, rank = context(os.environ)
    require(stage in ('renderer', 'fp8-preflight'), 'Unexpected compatibility stage')
    verify_cache(cache_report_dir, job, rank)
    import uuid_nvml_compat as compat
    proof = compat.load_report(os.environ['FYP_GPU_IDENTITY_REPORT'],
                               os.environ['FYP_GPU_IDENTITY_SHA256'], os.environ)
    visible = verify_visible_devices(proof)
    pinned_bytes(RUNTIME_ROOT / 'source/LiveAct/fp8_gemm.py', FP8_SHA256)
    receipt = compat.install(report_path=os.environ['FYP_GPU_IDENTITY_REPORT'],
                             report_sha256=os.environ['FYP_GPU_IDENTITY_SHA256'])
    # install() imports torch only AFTER the original rank cache setup. Its
    # pinned vLLM class now translates only these two UUIDs for NVML metadata.
    from vllm.platforms import current_platform
    cuda_module = importlib.import_module('vllm.platforms.cuda')
    require(type(current_platform) is cuda_module.NvmlCudaPlatform,
            'Active vLLM platform differs from the explicitly patched class')
    require('device_id_to_physical_device_id' in type(current_platform).__dict__,
            'UUID metadata conversion was not installed')
    capabilities = [tuple(current_platform.get_device_capability(index)) for index in range(2)]
    require(capabilities == [(9, 0), (9, 0)], 'Expected H100 capability on both renderer GPUs')
    # Force the EXACT imports that failed in job 751534 before model loading.
    w8a8 = importlib.import_module(W8A8)
    require(w8a8.CUTLASS_FP8_SUPPORTED is True, 'Real vLLM FP8 capability import failed')
    fp8 = importlib.import_module('fp8_gemm')
    require(Path(fp8.__file__).resolve() == (RUNTIME_ROOT / 'source/LiveAct/fp8_gemm.py').resolve()
            and callable(fp8.FP8Linear) and callable(fp8.FP8GemmOptions), 'Wrong FP8Linear implementation')
    receipt.update(stage=stage, rank=rank, passed=True, real_w8a8_import=True,
                   real_fp8linear_import=True, cuda_devices=visible,
                   capabilities=[list(value) for value in capabilities],
                   cutlass_fp8_supported=w8a8.CUTLASS_FP8_SUPPORTED,
                   cutlass_block_fp8_supported=w8a8.CUTLASS_BLOCK_FP8_SUPPORTED,
                   fp8_source_sha256=FP8_SHA256, finished_epoch=time.time())
    if stage=='renderer':
        receipt['reference_policy_validation']=load_reference_overlay()
    target = MANUAL_ROOT / 'results' / job / f'compat-{stage}-rank{rank}.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'stage': stage, 'rank': rank, 'uuid_compat_imports_passed': True}), flush=True)
    return fp8


def configure_preflight_cache(report_dir):
    path = RUNTIME_ROOT / 'vendor/SoulX-LiveAct_CuDNN/scripts/hopper_runtime_cache.py'
    pinned_bytes(path, CACHE_SHA256)
    spec = importlib.util.spec_from_file_location('_fyp_preflight_rank_cache', path)
    require(spec is not None and spec.loader is not None, 'Cannot load original cache helper')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.configure_rank_cache(Path(report_dir))


def main():
    context(os.environ)
    path = RUNTIME_ROOT / 'deployment/run_renderer.py'
    tree = insert_prepare(pinned_bytes(path, RENDERER_SHA256).decode('utf-8'))
    snapshot_mode=os.environ.get('FYP_AUDIO_PLAN_SNAPSHOT','0')
    require(snapshot_mode in ('0','1'),'Invalid explicit PCM snapshot mode')
    snapshot_patch=None
    if snapshot_mode=='1':
        patch_path=MANUAL_ROOT/'deployment/patch_demo.py'
        require(patch_path.is_file() and not patch_path.is_symlink() and patch_path.resolve()==patch_path,'Unsafe PCM source adapter')
        spec=importlib.util.spec_from_file_location('_fyp_pcm_native_patch',patch_path)
        require(spec is not None and spec.loader is not None,'PCM source adapter unavailable')
        snapshot_patch=importlib.util.module_from_spec(spec);spec.loader.exec_module(snapshot_patch)
        tree=snapshot_patch.patch_runner_tree(tree)
    namespace = {'__name__': '__main__', '__file__': str(path),
                 '__builtins__': __builtins__, INJECTED_NAME: prepare_rank}
    if snapshot_patch is not None:namespace[snapshot_patch.RUN_HOOK]=snapshot_patch.run_demo
    sys.argv[0] = str(path)
    exec(compile(tree, str(path), 'exec'), namespace)


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare-job-paths']:
        print(json.dumps(prepare_writable_paths()))
    elif sys.argv[1:] == ['--probe-job-paths']:
        print(json.dumps(probe_writable_paths()))
    else:
        main()
