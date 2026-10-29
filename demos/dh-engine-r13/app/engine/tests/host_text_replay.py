"""Replay frozen synthetic conversation text; not a full-duplex acceptance test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from engine import asr_context
from engine.host_prompt import compose_host_prompt


def histories(probe, persona):
    inputs = probe['inputs']
    history = [{'role': 'system', 'content': compose_host_prompt(persona)}]
    result = []
    for index, item in enumerate(inputs):
        stop = inputs[index + 1]['start'] if index + 1 < len(inputs) else probe['observationEnd']
        events = [e for e in probe['events'] if item['start'] <= e['at'] < stop]
        finals = [e['text'] for e in events if e['type'] == 'asr_final']
        replies = [e['text'] for e in events if e['type'] == 'llm_done']
        if len(finals) != 1 or len(replies) != 1:
            raise ValueError('Ambiguous probe turn; cannot reconstruct text history')
        result.append([dict(m) for m in history])
        history += [{'role': 'user', 'content': finals[0]},
                    {'role': 'assistant', 'content': replies[0]}]
    return result


def messages_for(history, text):
    messages = [dict(m) for m in history]
    messages[0]['content'] += '\n\n' + asr_context.reply_hint(text, 'zh')
    interpret = getattr(asr_context, 'reply_text', lambda value, language: value)
    return messages + [{'role': 'user', 'content': interpret(text, 'zh')}]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe', required=True, type=Path)
    p.add_argument('--scenarios', required=True, type=Path)
    p.add_argument('--cases', required=True, type=Path)
    p.add_argument('--url', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--key-file', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Output must be fresh')
    probe = json.loads(args.probe.read_text())
    scenarios = json.loads(args.scenarios.read_text())
    history = histories(probe, scenarios['persona'])
    headers = {'Content-Type': 'application/json'}
    if args.key_file:
        headers['Authorization'] = 'Bearer ' + args.key_file.read_text().strip()
    rows = []
    for case in json.loads(args.cases.read_text()):
        messages = messages_for(history[case['turn_index']], case['text'])
        body = {'model': args.model, 'messages': messages, 'max_tokens': 256,
                'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        started = time.monotonic()
        request = urllib.request.Request(args.url.rstrip('/') + '/chat/completions',
                                         data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.load(response)
        row = {**case, 'response': result['choices'][0]['message']['content'],
               'finish_reason': result['choices'][0].get('finish_reason'),
               'usage': result.get('usage'), 'response_model': result.get('model'),
               'model_user_text': messages[-1]['content'],
               'elapsed_ms': round((time.monotonic() - started) * 1000, 1),
               'request_sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    output = {'scope': __doc__, 'limitations': 'Frozen text only; no live clock, feedback, ASR, TTS or media. Human semantic review required.',
              'model': args.model, 'cases': rows}
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
