from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest

from liveact_experiments import web_api


def test_parallel_status_publishers_use_independent_temporary_files(tmp_path, monkeypatch):
    target = tmp_path/'status.json'
    replacing = threading.Barrier(2, timeout=3)
    replace = web_api.os.replace
    temporary_names = []
    def simultaneous(source, destination):
        temporary_names.append(str(source))
        replacing.wait()
        replace(source, destination)
    monkeypatch.setattr(web_api.os, 'replace', simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(web_api._atomic_json, target, {'stage': n}) for n in [1,2]]
        for result in results:
            result.result(timeout=5)
    assert len(set(temporary_names)) == 2
    assert json.loads(target.read_text()) in [{'stage':1},{'stage':2}]
    assert list(tmp_path.iterdir()) == [target]


def test_replace_failure_preserves_previous_json_and_cleans_temporary(tmp_path, monkeypatch):
    target = tmp_path/'status.json'
    target.write_text('{"stage":1}')
    def fail(*args):
        raise OSError('replace unavailable')
    monkeypatch.setattr(web_api.os, 'replace', fail)
    with pytest.raises(OSError, match='replace unavailable'):
        web_api._atomic_json(target, {'stage':2})
    assert json.loads(target.read_text()) == {'stage':1}
    assert list(tmp_path.iterdir()) == [target]
