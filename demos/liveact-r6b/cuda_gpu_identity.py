"""Candidate allocation-only GPU identity preflight. No torch or CUDA contexts.

Preserves Slurm's inherited CUDA_VISIBLE_DEVICES while asking the CUDA Driver
API which devices that mask actually exposes. NVML is queried only by the UUIDs
returned by CUDA, never by guessed ordinals or SLURM_JOB_GPUS.
The same identity protocol passed on HPC3 job 751534; this manual integration is new. This module makes no driver calls on import.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

EXPECTED_ROOT = '/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8'
UUID_RE = re.compile(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}')
MIN_MIB, MAX_MIB = 75 * 1024, 82 * 1024
QUERY = 'uuid,name,memory.used,memory.total,mig.mode.current,pci.bus_id,driver_version'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inherited_mask(env):
    raw = env.get('CUDA_VISIBLE_DEVICES')
    require(isinstance(raw, str) and bool(raw), 'Missing inherited CUDA_VISIBLE_DEVICES')
    tokens = raw.split(',')
    require(len(tokens) == 3 and all(token and token == token.strip() for token in tokens),
            'Inherited CUDA mask must contain exactly three nonempty identifiers')
    identities = []
    for token in tokens:
        require(re.fullmatch(r'[0-9]+', token) is not None or UUID_RE.fullmatch(token) is not None,
                'Unsupported inherited CUDA identifier; no MIG, prefixes, ranges or guessed expansion')
        identities.append(str(int(token)) if token.isdecimal() else token.lower())
    require(len(set(identities)) == 3, 'Inherited CUDA identifiers are not distinct')
    return raw


def validate_environment(root, job_id, env):
    require(root == EXPECTED_ROOT and env.get('FYP_MANUAL_ROOT') == root, 'Unexpected candidate root')
    require(re.fullmatch(r'[1-9][0-9]*', job_id or '') is not None
            and env.get('SLURM_JOB_ID') == job_id, 'Expected matching Slurm job identity')
    inherited_mask(env)


class CUuuid(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte * 16)]


class CudaDriver:
    """Only device-enumeration APIs; no context, memory, stream or kernel APIs."""
    def __init__(self):
        self.library = ctypes.CDLL('libcuda.so.1')
        signatures = {
            'cuInit': [ctypes.c_uint],
            'cuDeviceGetCount': [ctypes.POINTER(ctypes.c_int)],
            'cuDeviceGet': [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
            'cuDeviceGetUuid_v2': [ctypes.POINTER(CUuuid), ctypes.c_int],
            'cuDeviceGetName': [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
            'cuDeviceGetPCIBusId': [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
            'cuDeviceTotalMem_v2': [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int],
        }
        for name, args in signatures.items():
            function = getattr(self.library, name)  # Missing API is an error, never a fallback.
            function.argtypes, function.restype = args, ctypes.c_int

    def call(self, name, *args):
        result = getattr(self.library, name)(*args)
        if result != 0:
            raise RuntimeError(f'CUDA Driver API {name} failed with code {result}')

    def initialize(self):
        self.call('cuInit', 0)

    def count(self):
        value = ctypes.c_int()
        self.call('cuDeviceGetCount', ctypes.byref(value))
        return value.value

    def device(self, ordinal):
        device = ctypes.c_int()
        self.call('cuDeviceGet', ctypes.byref(device), ordinal)
        identifier = CUuuid(); name = ctypes.create_string_buffer(256)
        pci = ctypes.create_string_buffer(64); total = ctypes.c_size_t()
        self.call('cuDeviceGetUuid_v2', ctypes.byref(identifier), device.value)
        self.call('cuDeviceGetName', name, len(name), device.value)
        self.call('cuDeviceGetPCIBusId', pci, len(pci), device.value)
        self.call('cuDeviceTotalMem_v2', ctypes.byref(total), device.value)
        return {'ordinal': ordinal, 'uuid': 'GPU-' + str(uuid.UUID(bytes=bytes(identifier.bytes))),
                'name': name.value.decode('utf-8', errors='strict'),
                'pci_bus_id': pci.value.decode('ascii', errors='strict'), 'total_bytes': total.value}


def pci_identity(value):
    found = re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])', value)
    require(found is not None, 'Invalid PCI bus identifier')
    return tuple(int(item, 16) for item in found.groups())


def number(value, field):
    require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', value) is not None, 'Non-numeric ' + field)
    return Decimal(value)


def parse_nvml(stdout, device):
    rows = list(csv.reader(io.StringIO(stdout)))
    require(len(rows) == 1 and len(rows[0]) == 7, 'Expected exactly one complete NVML record per CUDA UUID')
    identifier, name, used, total, mig, pci, driver = [item.strip() for item in rows[0]]
    require(UUID_RE.fullmatch(identifier) is not None and identifier.lower() == device['uuid'].lower(),
            'NVML returned a different or unsupported UUID')
    require(re.search(r'\bH100\b', name) is not None and re.search(r'\b80GB\b', name) is not None,
            'Expected explicit full H100 80GB model; no inference from a similar name')
    require(mig == 'Disabled', 'MIG must be explicitly Disabled, not unknown or enabled')
    memory_used, memory_total = number(used, 'memory.used'), number(total, 'memory.total')
    require(memory_used <= 2000, 'Pre-existing GPU memory exceeds 2000 MiB')
    require(MIN_MIB <= memory_total <= MAX_MIB, 'NVML capacity is not the expected 80GB class')
    require(pci_identity(pci) == pci_identity(device['pci_bus_id']), 'CUDA/NVML PCI identity mismatch')
    require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)+', driver) is not None, 'Invalid NVIDIA driver version')
    return {'uuid': identifier, 'name': name, 'memory_used_mib': str(memory_used),
            'memory_total_mib': str(memory_total), 'mig_mode': mig, 'pci_bus_id': pci, 'driver_version': driver}


def batch_check(runner, devices, report):
    """Exercise unchanged r4 startup/metadata command shapes before delegation.

    The single-device queries remain the identity authority. These additional
    queries ensure a comma-separated UUID selector produces exactly all three
    records in the same two formats consumed by frozen r4 downstream code.
    """
    identifiers = [device['uuid'] for device in devices]
    report['batch_queries'] = {}
    for label, query in (('startup', 'name,memory.used'), ('metadata', 'uuid')):
        command = ['nvidia-smi', '--id=' + ','.join(identifiers), '--query-gpu=' + query,
                   '--format=csv,noheader' + (',nounits' if label == 'startup' else '')]
        item = {'command': command}
        report['batch_queries'][label] = item
        try:
            result = runner(command, text=True, encoding='utf-8', capture_output=True, timeout=15, check=False)
        except subprocess.TimeoutExpired as error:
            item['error'] = 'timeout'
            raise RuntimeError('NVML batch UUID query timed out') from error
        item.update(returncode=result.returncode, stdout=result.stdout[:4096], stderr=result.stderr[:4096])
        require(result.returncode == 0 and not result.stderr.strip(), 'NVML batch UUID query failed')
        rows = list(csv.reader(io.StringIO(result.stdout)))
        require(len(rows) == 3, 'NVML batch UUID query did not return exactly three records')
        if label == 'startup':
            for row in rows:
                require(len(row) == 2, 'Invalid NVML batch startup record')
                name, used = (item.strip() for item in row)
                require(re.search(r'\bH100\b', name) is not None and re.search(r'\b80GB\b', name) is not None,
                        'Unexpected GPU model in batch startup query')
                require(number(used, 'memory.used') <= 2000, 'Pre-existing GPU memory exceeds 2000 MiB in batch query')
            item['validated'] = {'count': len(rows)}
        else:
            require(all(len(row) == 1 for row in rows), 'Invalid NVML batch UUID record')
            actual = [row[0].strip() for row in rows]
            require(all(UUID_RE.fullmatch(item) is not None for item in actual)
                    and {item.lower() for item in actual} == {item.lower() for item in identifiers},
                    'NVML batch UUID set differs from the three CUDA devices')
            item['validated'] = {'uuids': actual}


def probe(driver, runner, env, report):
    original = inherited_mask(env)
    report.update(original_cuda_visible_devices=original,
                  original_cuda_device_order=env.get('CUDA_DEVICE_ORDER'),
                  slurm_job_gpus_diagnostic_only=env.get('SLURM_JOB_GPUS'),
                  slurm_step_gpus_diagnostic_only=env.get('SLURM_STEP_GPUS'),
                  cuda_devices=[], nvml_queries=[], passed=False)
    driver.initialize()
    count = driver.count(); report['cuda_device_count'] = count
    require(count == 3, f'CUDA exposes {count} devices, expected exactly three; no mask rewriting attempted')
    for ordinal in range(count):
        device = driver.device(ordinal)
        require(device.get('ordinal') == ordinal and UUID_RE.fullmatch(device.get('uuid', '')) is not None,
                'Invalid CUDA device identity')
        require(re.search(r'\bH100\b', device.get('name', '')) is not None, 'CUDA model is not H100')
        total = device.get('total_bytes')
        require(type(total) is int and MIN_MIB * 1024**2 <= total <= MAX_MIB * 1024**2,
                'CUDA capacity is not full 80GB class; MIG/non-80G is not accepted')
        pci_identity(device['pci_bus_id'])
        report['cuda_devices'].append(device)
    identifiers = [device['uuid'].lower() for device in report['cuda_devices']]
    require(len(set(identifiers)) == 3 and len({pci_identity(d['pci_bus_id']) for d in report['cuda_devices']}) == 3,
            'CUDA did not expose three unique full physical GPU identities')
    for device in report['cuda_devices']:
        command = ['nvidia-smi', '--id=' + device['uuid'], '--query-gpu=' + QUERY,
                   '--format=csv,noheader,nounits']
        item = {'uuid_requested': device['uuid'], 'command': command}
        report['nvml_queries'].append(item)
        try:
            result = runner(command, text=True, encoding='utf-8', capture_output=True, timeout=15, check=False)
        except subprocess.TimeoutExpired as error:
            item['error'] = 'timeout'
            raise RuntimeError('NVML UUID query timed out') from error
        item.update(returncode=result.returncode, stdout=result.stdout[:4096], stderr=result.stderr[:4096])
        require(result.returncode == 0, 'NVML UUID query returned nonzero exit code')
        require(not result.stderr.strip(), 'NVML UUID query produced unexpected diagnostics')
        item['validated'] = parse_nvml(result.stdout, device)
    require(len({q['validated']['driver_version'] for q in report['nvml_queries']}) == 1, 'Driver versions disagree')
    batch_check(runner, report['cuda_devices'], report)
    require(env.get('CUDA_VISIBLE_DEVICES') == original, 'Inherited CUDA mask changed during probe')
    report['ordered_uuids'] = [device['uuid'] for device in report['cuda_devices']]
    report['passed'] = True
    return report


def save_new(path, value):
    require(not path.exists() and not path.is_symlink(), 'Refusing to overwrite preflight evidence')
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    # Single operator under a unique Slurm job ID; use no-overwrite link publication.
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    validate_environment(args.root, args.job_id, os.environ)
    root = Path(args.root)
    require(root.is_dir() and not root.is_symlink() and root.resolve() == root, 'Candidate root is not the expected ordinary directory')
    expected = root / 'logs' / f'gpu-identity-{args.job_id}.json'
    require(args.out == expected and expected.parent.is_dir() and expected.parent.resolve() == expected.parent
            and not expected.parent.is_symlink() and not expected.exists() and not expected.is_symlink(),
            'Expected fresh job-scoped preflight evidence path')
    report = {'schema_version': 1, 'job_id': args.job_id, 'root': args.root,
              'started_epoch': time.time(), 'passed': False,
              'context_creation': 'No CUDA context/memory/kernel APIs or torch used',
              'status': 'candidate_probe_not_previously_validated_on_real_HPC3_GPUs'}
    result = 0
    try:
        probe(CudaDriver(), subprocess.run, os.environ, report)
    except Exception as error:
        report.update(error_class=type(error).__name__, error=str(error), passed=False)
        result = 2
    report['finished_epoch'] = time.time()
    save_new(expected, report)
    print(json.dumps({'job_id': args.job_id, 'passed': report['passed'], 'report': str(expected),
                      'error': report.get('error')}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'passed': False, 'error_class': type(error).__name__, 'error': str(error)}), file=sys.stderr)
        raise SystemExit(2)
