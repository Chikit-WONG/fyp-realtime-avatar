"""Candidate process-local compatibility for the observed old vLLM NVML API.

Nothing runs on import. This never assigns CUDA_VISIBLE_DEVICES, changes Conda,
loads weights, or changes tensor computations. A future renderer bootstrap must
call install() in each torchrun child before any quantization-module import.
"""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


BASE_ROOT = '/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8'
CONDA_SITE_PACKAGES = ('/data/user/ckwong627/workdir/fyp-senior-study-20261015/'
                       'liveact-candidate/envs/liveact/lib/python3.12/site-packages')
UUID = re.compile(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}')
SOURCE_PINS = {
    'vllm/platforms/interface.py': 'ff142312173c173dae20a8303cd10f9c29fa255862396655b6888d2fdb73fae5',
    'vllm/platforms/cuda.py': '7123a2fbdc64712832979a14b6a3766c3ea415b226909f771e02167e39a5f34f',
    'vllm/platforms/__init__.py': '48bf2526618f5f435394dfd4ba52cf21ee71acfd1d0eb4bf45ba3c784727dcc7',
    'vllm/__init__.py': 'ec99b5ce98760e00a254442f7d7268239c956ac4ac97c3b345796dac5ae3e565',
    'vllm/version.py': '8f9fe3a55ea572950892ae7a245daec494b4d932631bfee71abce3bdfee9b432',
    'vllm/model_executor/layers/quantization/utils/w8a8_utils.py': 'd655271a707e3890a554bf945bee8de58612e7f7d535529c90b7035946109610',
    'vllm-0.11.0.dist-info/METADATA': '7faa4f3a4a2588709bc8e7bf3bb0fd80c4f0a22ef559ada8e34793f4ada36e8f',
}


class CompatibilityError(ValueError):
    """ValueError is deliberate: old vLLM must not swallow this as RuntimeError."""


def require(condition, message):
    if not condition:
        raise CompatibilityError(message)


def canonical_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    require(isinstance(value, str) and UUID.fullmatch(value) is not None,
            'Only complete physical GPU UUIDs are supported; MIG is refused')
    return value.lower()


def canonical_pci(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    require(isinstance(value, str), 'Missing PCI identity')
    match = re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])', value)
    require(match is not None, 'Invalid PCI identity')
    return tuple(int(part, 16) for part in match.groups())


def validate_report(report, environment):
    job = environment.get('SLURM_JOB_ID', '')
    require(re.fullmatch(r'[1-9][0-9]*', job) is not None, 'Missing current Slurm job')
    require(report.get('job_id') == job and report.get('root') == BASE_ROOT,
            'GPU proof belongs to another job or deployment')
    require(report.get('passed') is True and report.get('cuda_device_count') == 3,
            'The unchanged strict three-GPU probe must pass first')
    allocated = report.get('ordered_uuids')
    require(isinstance(allocated, list) and len(allocated) == 3, 'Expected three proven GPUs')
    normalized = tuple(canonical_uuid(value) for value in allocated)
    require(len(set(normalized)) == 3, 'Duplicate proven UUID')
    devices = report.get('cuda_devices', [])
    require(len(devices) == 3 and [d.get('ordinal') for d in devices] == [0, 1, 2],
            'Unexpected original CUDA ordinal proof')
    require(tuple(canonical_uuid(d.get('uuid')) for d in devices) == normalized,
            'CUDA UUID proof differs from allocation order')
    require(len({canonical_pci(d.get('pci_bus_id')) for d in devices}) == 3,
            'Duplicate physical PCI identity')
    queries = report.get('nvml_queries', [])
    require(len(queries) == 3, 'Missing per-GPU NVML proof')
    for index, query in enumerate(queries):
        checked = query.get('validated', {})
        require(query.get('returncode') == 0 and
                canonical_uuid(checked.get('uuid')) == normalized[index] and
                checked.get('mig_mode') == 'Disabled' and
                canonical_pci(checked.get('pci_bus_id')) == canonical_pci(devices[index].get('pci_bus_id')),
                'NVML proof does not match a physical non-MIG allocated GPU')
    # Frozen G assigns the first GPU to speech/LLM and the last two to renderer.
    expected_mask = ','.join(allocated[1:])
    require(environment.get('CUDA_VISIBLE_DEVICES') == expected_mask,
            'Renderer mask differs from its two proven allocated UUIDs')
    return expected_mask, tuple(devices[1:])


def load_report(path, expected_sha256, environment):
    path = Path(path)
    job = environment.get('SLURM_JOB_ID', '')
    expected = Path(BASE_ROOT) / 'logs' / ('gpu-identity-' + job + '.json')
    require(path == expected and path.is_file() and not path.is_symlink(),
            'Unexpected GPU proof path')
    require(re.fullmatch(r'[0-9a-f]{64}', expected_sha256 or '') is not None,
            'Missing frozen allocation proof digest')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected_sha256, 'GPU proof digest changed')
    report = json.loads(data)
    validate_report(report, environment)
    return report


def resolve_indices(nvml, devices):
    """Query the two allowed UUIDs only; never enumerate or guess an index."""
    rows = []
    nvml.nvmlInit()
    try:
        for device in devices:
            identifier = device['uuid']
            handle = nvml.nvmlDeviceGetHandleByUUID(identifier)
            require(not nvml.nvmlDeviceIsMigDeviceHandle(handle), 'MIG handles are unsupported')
            require(tuple(nvml.nvmlDeviceGetMigMode(handle)) == (0, 0), 'MIG mode is not disabled')
            require(canonical_uuid(nvml.nvmlDeviceGetUUID(handle)) == canonical_uuid(identifier),
                    'UUID lookup returned another GPU')
            pci = nvml.nvmlDeviceGetPciInfo(handle).busId
            require(canonical_pci(pci) == canonical_pci(device['pci_bus_id']),
                    'NVML PCI identity differs from CUDA allocation proof')
            index = nvml.nvmlDeviceGetIndex(handle)
            require(type(index) is int and 0 <= index < 65536, 'Invalid NVML index')
            reverse = nvml.nvmlDeviceGetHandleByIndex(index)
            require(canonical_uuid(nvml.nvmlDeviceGetUUID(reverse)) == canonical_uuid(identifier),
                    'NVML index round trip returned another GPU')
            rows.append({'uuid': identifier, 'nvml_index': index, 'pci_bus_id': device['pci_bus_id']})
    finally:
        nvml.nvmlShutdown()
    require(len({row['nvml_index'] for row in rows}) == len(rows), 'Duplicate NVML physical index')
    return tuple(rows)


def patch_platform(cuda_module, report, environment):
    mask, devices = validate_report(report, environment)
    platform = cuda_module.NvmlCudaPlatform
    require(cuda_module.CudaPlatform is platform, 'Expected existing NVML CUDA platform; no fallback')
    require(platform.device_control_env_var == 'CUDA_VISIBLE_DEVICES', 'Unexpected platform contract')
    require('device_id_to_physical_device_id' not in platform.__dict__,
            'This platform already overrides device conversion; refuse double patch')
    rows = resolve_indices(cuda_module.pynvml, devices)
    indices = tuple(row['nvml_index'] for row in rows)
    job = environment['SLURM_JOB_ID']

    def physical_id(cls, device_id):
        require(cls is platform, 'Unexpected platform subclass')
        require(environment.get('SLURM_JOB_ID') == job and
                environment.get('CUDA_VISIBLE_DEVICES') == mask, 'Job or renderer mask changed')
        require(type(device_id) is int and 0 <= device_id < len(indices),
                'Visible CUDA ordinal is outside this renderer allocation')
        return indices[device_id]

    # Only the old metadata-ID conversion changes; no compute methods are replaced.
    platform.device_id_to_physical_device_id = classmethod(physical_id)
    return {'job_id': job, 'original_renderer_mask': mask, 'nvml_mapping': list(rows),
            'patched_class': 'vllm.platforms.cuda.NvmlCudaPlatform',
            'patched_method': 'device_id_to_physical_device_id'}


def verify_sources(site_packages):
    site_packages = Path(site_packages)
    for relative, expected in SOURCE_PINS.items():
        path = site_packages / relative
        require(path.is_file() and not path.is_symlink(), 'Missing ordinary pinned vLLM source')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                'Observed vLLM source changed: ' + relative)


def install(*, report_path, report_sha256):
    """Explicit future bootstrap API, pinned to the observed Conda vLLM 0.11.0."""
    site_packages = Path(CONDA_SITE_PACKAGES)
    report = load_report(report_path, report_sha256, os.environ)
    verify_sources(site_packages)
    require('vllm.model_executor.layers.quantization.utils.w8a8_utils' not in sys.modules,
            'Install compatibility before importing quantization modules')
    spec = importlib.util.find_spec('vllm')
    require(spec is not None and spec.origin is not None and
            Path(spec.origin).resolve() == (site_packages / 'vllm/__init__.py').resolve(),
            'vLLM resolution differs from the pinned Conda installation')
    cuda_module = importlib.import_module('vllm.platforms.cuda')
    expected = Path(site_packages) / 'vllm/platforms/cuda.py'
    require(Path(cuda_module.__file__).resolve() == expected.resolve(), 'Imported vLLM came from another path')
    require(cuda_module.NvmlCudaPlatform.get_device_capability.cache_info().currsize == 0,
            'Capability cache was populated before the compatibility patch')
    receipt = patch_platform(cuda_module, report, os.environ)
    receipt.update(vllm_version='0.11.0', source_sha256=dict(SOURCE_PINS))
    return receipt
