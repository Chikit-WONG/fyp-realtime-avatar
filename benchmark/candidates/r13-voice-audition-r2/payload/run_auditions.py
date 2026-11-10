"""Execute one qualified private voice phase without allocating or launching.

Whole-module compilation, the digest of the complete source manifest, actual
executing modules, current Slurm scope and a job-wide OS lock all precede HTTP.
This entry remains unusable until an independently qualified controller creates
the required binding and ready receipts. It never changes a public catalog.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audition_runtime as a
import audition_entry_guard as guard
import host_step_launch


def run(args):
    root = Path(args.deployment)
    def read(name):
        return a.unique_json(a.contained(root, name).read_bytes())
    ready = read(args.ready)
    qualification = read('cpu-validation-complete.json')
    frozen = read('voice-source-manifest.json')
    binding = read('job-binding.json')
    if ready.get('binding') != binding:
        raise ValueError('controller and job binding conflict')
    guard.verify_entry(root, frozen, binding,
        [__file__, a.__file__, guard.__file__, host_step_launch.__file__], a)
    _env, scope = host_step_launch.capture(os.environ)
    a.validated_live(root, ready, qualification, frozen, scope, os.environ)
    guard.verify_phase(ready, binding, args.action, args.output, a)
    assets = a.contained(root, ready['assets'])
    proxy_log = a.contained(root, ready['proxy_log'])
    output = a.contained(root, args.output)
    lock = a.contained(root, 'state/' + binding['job'] + '/audition.lock')
    with guard.phase_lock(lock):
        # Recheck the ready asset and immutable source after acquiring ownership.
        if (read(args.ready) != ready or read('job-binding.json') != binding or
                read('cpu-validation-complete.json') != qualification or
                read('voice-source-manifest.json') != frozen):
            raise ValueError('runtime binding changed while acquiring phase ownership')
        guard.verify_entry(root, frozen, binding,
            [__file__, a.__file__, guard.__file__, host_step_launch.__file__], a)
        a.validated_live(root, ready, qualification, frozen, scope, os.environ)
        client = a.AuditionClient(output, ready['omni_url'], ready['gateway_url'],
            os.environ.get('DH_INTERNAL_API_KEY', ''), assets, proxy_log,
            ready['tts_configuration_sha256'], binding, ready['deadline_epoch'], synthetic_fixture=False)
        try:
            if args.action == 'references':
                return client.references()
            if args.action == 'register':
                review = read(args.review)
                raw = a.contained(root, args.reference).read_bytes()
                return client.register(args.voice_id, raw, review, args.name)
            return client.auditions(args.voice_id, args.speaker, args.asset_sha256)
        finally:
            client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('references', 'register', 'auditions'))
    p.add_argument('--deployment', required=True)
    p.add_argument('--ready', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--review'); p.add_argument('--reference'); p.add_argument('--name')
    p.add_argument('--voice-id'); p.add_argument('--speaker'); p.add_argument('--asset-sha256')
    args = p.parse_args()
    if args.action == 'register' and not all((args.review, args.reference, args.name, args.voice_id)):
        p.error('registration requires reviewed reference and voice metadata')
    if args.action == 'auditions' and not all((args.voice_id, args.speaker, args.asset_sha256)):
        p.error('auditions require the exact registered voice binding')
    result = run(args)
    print(json.dumps(result, ensure_ascii=False))
    if not guard.phase_succeeded(args.action, result):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
