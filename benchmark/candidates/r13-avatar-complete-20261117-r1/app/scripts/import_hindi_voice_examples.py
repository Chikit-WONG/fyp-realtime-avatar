"""Copy the five bundled clone examples into a persistent voice directory."""
import argparse
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def import_examples(destination):
    destination = Path(destination).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    added = []
    for source in sorted((ROOT / 'examples' / 'hindi_voices').glob('spk_*')):
        target = destination / source.name
        if target.exists():
            continue
        shutil.copytree(source, target)
        added.append(source.name)
    return added


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voices-dir', default=os.getenv('CHATTERBOX_VOICES_DIR', str(ROOT / 'voices_chatterbox')))
    args = parser.parse_args()
    added = import_examples(args.voices_dir)
    print(f'Imported {len(added)} example voices; existing voices were preserved.')
