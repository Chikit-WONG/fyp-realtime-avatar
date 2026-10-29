#!/usr/bin/env python3
"""CPU full-integrity receipt, then fast stat verification before the single GPU run.

This is an integrity record for this user's experiment, not a signed security boundary.
It does not submit jobs, reserve money, download files, or import a GPU library.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

ROOT = Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015')
FIXTURES = {
    'pose.jpg': '4d3b6fb18974843cea9818fac5357ea7f0f96f7ccb47da7a7c330803c9a1b9cb',
    'avatar.png': '83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4',
    'render.wav': '8fed0d26a91ea58d89f10e017708f52e9ae4a664f8ad6b51fc32e7a96d08514c',
    'render-first-3.88s.wav': '18662277e5050fad44201903a0ba04739d4261b511d28a52583d6007b810ecef',
}
TOOLS = ('ltx_expected_model_files.json', 'ltx_benchmark.py', 'ltx_gpu_preflight.py', 'ltx_integrity_cpu.sh',
         'ltx_paired_gpu.sbatch', 'ltx_cpu_validation.json', 'ltx_archive_inventory.json',
         'ltx_installed_freeze.txt', 'ltx_conda_explicit.txt',
         'ltx_validate_mux_cpu.py', 'ltx_mux_cpu_validation.json')


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def safe_path(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts or path.is_symlink():
        raise ValueError('Unsafe or symbolic-link input: ' + relative)
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError('Missing/out-of-root input: ' + relative)
    return path


def file_stat(path):
    value = path.stat()
    return {key: getattr(value, 'st_' + key) for key in ('size', 'dev', 'ino', 'mtime_ns', 'ctime_ns')}


def expected_records(root):
    manifest = json.loads((root / 'tools/ltx_expected_model_files.json').read_text())
    if manifest['schema'] != 1 or len(manifest['files']) != 19:
        raise ValueError('Expected exactly 19 locked model/config files')
    records = {item['relative']: dict(item) for item in manifest['files']}
    if len(records) != 19:
        raise ValueError('Duplicate model manifest entry')
    inventory = json.loads((root / 'tools/ltx_archive_inventory.json').read_text())
    original = {name: item for name, item in inventory.items() if name.startswith('source/')}
    if len(original) != 137:
        raise ValueError('Unexpected staged source inventory')
    records.update({name: {'size': item['bytes'], 'sha256': item['sha256']} for name, item in original.items()})
    records.update({'data/eval/liveact-v8-paired/' + name: {'sha256': value} for name, value in FIXTURES.items()})
    records.update({'tools/' + name: {} for name in TOOLS})
    records['envs/public-ltx23-conda/conda-meta/history'] = {}
    return records


def verify_receipt(root, receipt_path):
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('schema') != 1 or receipt.get('status') != 'complete_sha256_verified' or receipt.get('root') != str(root):
        raise ValueError('Invalid integrity receipt')
    expected = expected_records(root)
    if set(receipt['files']) != set(expected):
        raise ValueError('Receipt coverage differs from current manifest/source/tools')
    device_differences = {}
    compare_fields = ('size', 'ino', 'mtime_ns', 'ctime_ns')
    for relative, record in receipt['files'].items():
        path = safe_path(root, relative)
        actual = file_stat(path)
        expected_stat = record['stat']
        differences = {key: {'expected': expected_stat[key], 'actual': actual[key]}
                       for key in compare_fields if actual[key] != expected_stat[key]}
        if differences:
            raise ValueError('Input changed since full SHA verification: ' + relative + '; ' + json.dumps({
                'field_differences': differences,
                'device_number': {'expected': expected_stat['dev'], 'actual': actual['dev']},
            }, sort_keys=True))
        # st_dev identifies this OS instance's mounted device, not a portable
        # shared-filesystem identity. Keep it as explicit diagnostic evidence.
        if actual['dev'] != expected_stat['dev']:
            key = (expected_stat['dev'], actual['dev'])
            entry = device_differences.setdefault(key, {
                'expected_dev': key[0], 'actual_dev': key[1], 'file_count': 0, 'example_paths': []})
            entry['file_count'] += 1
            if len(entry['example_paths']) < 3:
                entry['example_paths'].append(relative)
        if expected[relative].get('sha256', record['sha256']) != record['sha256']:
            raise ValueError('Receipt hash differs from locked manifest: ' + relative)
    print(json.dumps({'status': 'portable_stat_verified', 'hostname': platform.node(),
                      'files': len(receipt['files']), 'strict_fields': list(compare_fields),
                      'device_number_differences': list(device_differences.values())}), flush=True)
    return receipt


def write_receipt(root, receipt_path):
    if os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Run full 79 GB SHA verification on CPU before requesting the GPU allocation')
    if receipt_path.exists():
        raise FileExistsError('Receipt already exists; verify it or choose a new receipt filename')
    validation = json.loads((root / 'tools/ltx_cpu_validation.json').read_text())
    if validation.get('status') != 'passed' or validation.get('cuda_initialized') is not False:
        raise ValueError('Independent CPU imports/fixtures validation has not passed')
    mux_validation = json.loads((root / 'tools/ltx_mux_cpu_validation.json').read_text())
    if (mux_validation.get('status') != 'passed' or mux_validation.get('cuda_initialized') is not False
            or mux_validation.get('original_mono_unchanged') is not True
            or mux_validation.get('benchmark_sha256') != sha256(root / 'tools/ltx_benchmark.py')):
        raise ValueError('CPU channel/shape/mux validation does not match the current benchmark')
    expected = expected_records(root)
    # Fail quickly for unfinished downloads before reading tens of GB of completed files.
    for relative, item in expected.items():
        path = safe_path(root, relative)
        if item.get('size', path.stat().st_size) != path.stat().st_size:
            raise ValueError('Incomplete/wrong-size input: ' + relative)
    started = time.monotonic()
    verified = {}
    for relative, item in expected.items():
        path = safe_path(root, relative)
        before = file_stat(path)
        actual = sha256(path)
        if item.get('sha256', actual) != actual or file_stat(path) != before:
            raise ValueError('SHA mismatch or concurrent mutation: ' + relative)
        if item.get('official_digest_kind') == 'git-sha1':
            body = path.read_bytes()
            git_sha = hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
            if git_sha != item['official_digest']:
                raise ValueError('Official Git blob mismatch: ' + relative)
        verified[relative] = {'sha256': actual, 'stat': before}
        if relative.startswith('models/'):
            print(json.dumps({'verified': relative, 'bytes': before['size']}), flush=True)
    receipt = {'schema': 1, 'status': 'complete_sha256_verified', 'root': str(root),
               'created_at_unix': time.time(), 'elapsed_seconds': time.monotonic() - started,
               'model_files': 19, 'source_files': 137, 'gpu_used': False, 'files': verified}
    # Exclusive creation never replaces an existing receipt.
    with receipt_path.open('x', encoding='utf-8') as output:
        json.dump(receipt, output, indent=2)
        output.write('\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--write-receipt', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if root != ROOT:
        parser.error('This plan is pinned to its isolated experiment root')
    receipt_path = args.receipt or root / 'tools/ltx_integrity_receipt.json'
    if not receipt_path.resolve().is_relative_to(root):
        parser.error('Receipt must be inside this experiment root')
    result = write_receipt(root, receipt_path) if args.write_receipt else verify_receipt(root, receipt_path)
    print(json.dumps({'status': result['status'], 'mode': 'full_sha_write' if args.write_receipt else 'stat_verify',
                      'receipt': str(receipt_path), 'receipt_sha256': sha256(receipt_path),
                      'files': len(result['files']), 'gpu_used': False}), flush=True)


if __name__ == '__main__':
    main()
