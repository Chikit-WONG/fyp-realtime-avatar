import ast
from pathlib import Path

from liveact_experiments.worker_logging import open_pipeline_vae_log


def test_pipeline_log_uses_runtime_directory_with_readonly_source(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir(mode=0o555)
    monkeypatch.chdir(source)
    runtime = tmp_path / 'state/runs'
    with open_pipeline_vae_log(runtime) as log:
        log.write('decoder ready\n')
    assert (runtime / 'pipeline-vae.log').read_text() == 'decoder ready\n'
    assert not list(source.iterdir())


def test_worker_restart_appends_to_existing_log(tmp_path):
    for line in ('first\n', 'restart\n'):
        with open_pipeline_vae_log(tmp_path) as log:
            log.write(line)
    assert (tmp_path / 'pipeline-vae.log').read_text() == 'first\nrestart\n'


def test_demo_passes_configured_artifact_root_to_log_opener():
    demo = Path(__file__).resolve().parents[1] / 'demo.py'
    calls = [node for node in ast.walk(ast.parse(demo.read_text()))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == 'open_pipeline_vae_log']
    assert len(calls) == 1
    assert ast.unparse(calls[0].args[0]) == 'args.artifact_root'
