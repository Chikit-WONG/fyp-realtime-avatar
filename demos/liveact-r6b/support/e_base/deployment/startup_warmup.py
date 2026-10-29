"""Warm an existing candidate job and atomically publish its readiness marker.

Invoked by candidate.sbatch before exposing an interactive ready state. No GPU
allocation, credential lookup, model change, or reset is performed here.
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import warmup_probe as probe


class ComponentsClient(probe.Client):
    gateway_instance = None
    def json(self, path, payload=None, timeout=None):
        state = super().json(path, payload, timeout)
        if path == '/health':
            if state.get('candidate') not in {'v8-warmup-metrics-v1', 'liveact-validated-stream-r3'}:
                raise probe.ProbeError('Warmup requires the isolated candidate gateway.')
            instance=state.get('gateway_instance')
            if not instance or self.gateway_instance is not None and self.gateway_instance!=instance:
                raise probe.ProbeError('Candidate gateway restarted during warmup.')
            self.gateway_instance=instance
            # The probe's readiness test must use component loading while its
            # own successful inference is what establishes final readiness.
            state['ready'] = state.get('components_ready') is True
        return state


def wait_components(client, job_id, timeout=180):
    deadline=time.monotonic()+timeout
    while True:
        state=client.json('/health',timeout=15)
        if str(state.get('job_id'))!=str(job_id) or state.get('variant')!='liveact':
            raise probe.ProbeError('Candidate job or renderer does not match.')
        if state.get('busy') is not False:
            raise probe.ProbeError('Candidate already has a conversation; warmup will not interrupt it.')
        if state.get('ready') is True:return
        if time.monotonic()>=deadline:
            raise probe.ProbeError('Components did not become inference-ready before the startup timeout.')
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--gateway', type=probe.gateway_url, default='http://127.0.0.1:19220')
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9]+', args.job_id):
        raise probe.ProbeError('Expected numeric Slurm job ID.')
    token = os.environ.get('FYP_DEMO_KEY', '')
    if not token:
        raise probe.ProbeError('Caller-provided FYP_DEMO_KEY is missing.')
    from PIL import Image
    audio, metadata = probe.read_audio(args.audio)
    root = args.root.resolve()
    run_label = os.environ.get('FYP_RUN_LABEL', '')
    if run_label and not re.fullmatch(r'[a-z][a-z0-9_-]{0,31}', run_label):
        raise probe.ProbeError('Invalid warmup run label.')
    output = root / 'results' / ('startup-warmup-' + args.job_id +
                               ('-' + run_label if run_label else ''))
    output.mkdir(parents=True, exist_ok=False)
    client = ComponentsClient(args.gateway, token, 180)
    client.extra_headers = {'X-FYP-Warmup': '1'}
    wait_components(client, args.job_id)
    config = argparse.Namespace(expected_job_id=args.job_id, timeout=180,
                                expected_transcript='', max_cer=.25)
    report = {'job_id': args.job_id, 'run_label':run_label, 'gateway_instance':client.gateway_instance,'input_audio': metadata, 'success': False,
              'measurements': [], 'completed_stages': [],
              'camera_warmup': 'not tested', 'browser_playback': 'not measured'}
    for stage, inputs in [('text', {'text': '请只说：你好。'}),
                          ('audio', {'audio': probe.base64.b64encode(audio).decode('ascii')})]:
        for repeat in range(2):
            record = probe.run_one(client, config, stage, repeat, inputs,
                                   output / (stage + '-' + str(repeat)), Image)
            report['measurements'].append(record)
            (output / 'result.json').write_text(json.dumps(probe.redact(report, token), ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'stage': stage, 'repeat': repeat, 'success': record['success'],
                              'first_media_s': record.get('first_media_received_s')}, ensure_ascii=False), flush=True)
            if not record['success']:
                return 1
        report['completed_stages'].append(stage)
    report.update(success=True, completed_utc=datetime.now(timezone.utc).isoformat())
    (output / 'result.json').write_text(json.dumps(probe.redact(report, token), ensure_ascii=False, indent=2), encoding='utf-8')
    marker = root / 'results' / ('warmup-ready-' + args.job_id + '.json')
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps({name: report[name] for name in
                                    ('job_id', 'gateway_instance','success', 'completed_stages', 'completed_utc')}) + '\n', encoding='utf-8')
    temporary.replace(marker)
    print('Real text/audio inference passed; candidate readiness published.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(probe.safe_error(exc), file=sys.stderr)
        raise SystemExit(1)
