"""Worker logs belong to the configured runtime artifacts, not source code."""
from pathlib import Path


def open_pipeline_vae_log(artifact_root):
    path = Path(artifact_root).resolve() / 'pipeline-vae.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open('a', encoding='utf-8')
