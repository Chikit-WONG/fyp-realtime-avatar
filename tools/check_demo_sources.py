"""Verify imported baseline source bytes without loading models or starting jobs.

Use before branching from a baseline. Intentional implementation changes belong
in a candidate branch with their own validation; never silently rewrite this lock.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', help='Only check one directory, e.g. dh-engine-r13')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'demos/source-manifest.json').read_text(encoding='utf8'))
    checked, errors = 0, []
    for row in manifest['files']:
        rel = Path(row['path'])
        if args.demo and rel.parts[1] != args.demo:
            continue
        path = root/rel
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            errors.append({'path':row['path'], 'error':'unsafe path'})
            continue
        if not path.is_file():
            errors.append({'path':row['path'], 'error':'missing'})
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            errors.append({'path':row['path'], 'error':'changed since baseline import'})
        checked += 1
    if not checked:
        errors.append({'error':'no matching source files'})
    print(json.dumps({'passed':not errors, 'checked':checked, 'errors':errors,
                      'gpu_used':False, 'runtime_dependencies_verified':False}, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
