import importlib.util
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def python_entry(path, body):
    source = path.with_suffix(".py")
    source.write_text(body)
    path.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " " + shlex.quote(str(source)) + ' "$@"\n')
    path.chmod(0o755)


@pytest.fixture
def install_fixture(tmp_path):
    (tmp_path / "scripts").mkdir()
    for name in ["install_envs.sh", "install_tts_vllm_env.sh", "start_server.sh"]:
        shutil.copy2(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    stub = tmp_path / "uv-stub"
    python_entry(stub, '''
import json,os,pathlib,sys
args=sys.argv[1:]
with open(os.environ["INSTALL_LOG"],"a") as out:
    out.write(json.dumps(args)+"\\n")
if args[0]=="venv":
    target=pathlib.Path(args[-2])/"bin"/"python"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.touch()
    target.chmod(0o755)
elif args[0]=="pip":
    target=args[args.index("--python")+1]
    if not pathlib.Path(target).exists(): sys.exit(17)
    if target==os.environ.get("FAIL_INSTALL_ENV"): sys.exit(42)
''')
    env = {**os.environ, "ROADMAP_UV": str(stub), "INSTALL_LOG": str(tmp_path / "calls.jsonl")}
    return tmp_path, env


def test_fresh_install_creates_main_environment_before_installing(install_fixture):
    root, env = install_fixture
    result = subprocess.run(["bash", "scripts/install_envs.sh"], cwd=root, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
    main_create = next(i for i, args in enumerate(calls) if args[0] == "venv" and ".venv" in args)
    main_install = next(i for i, args in enumerate(calls) if ".venv/bin/python" in args)
    assert main_create < main_install
    assert (root / ".venv-vllm/bin/python").exists()


@pytest.mark.parametrize("script,target", [
    ("install_envs.sh", ".venv-tts/bin/python"),
    ("install_tts_vllm_env.sh", ".venv-tts-vllm/bin/python"),
])
def test_dependency_failure_is_reported_and_stops_installation(install_fixture, script, target):
    root, env = install_fixture
    result = subprocess.run(["bash", "scripts/" + script], cwd=root,
                            env={**env, "FAIL_INSTALL_ENV": target}, capture_output=True)
    assert result.returncode == 42
    assert not (root / ".venv/bin/python").exists()
    assert not (root / ".venv-vllm/bin/python").exists()


def test_mock_install_does_not_create_model_environments(install_fixture):
    root, env = install_fixture
    result = subprocess.run(["bash", "scripts/install_envs.sh", "--mock"], cwd=root, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (root / ".venv/bin/python").exists()
    assert not (root / ".venv-tts").exists()
    assert not (root / ".venv-vllm").exists()
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2
    assert calls[-1][-1] == "requirements/mock.txt"


def test_mock_launcher_disables_avatar_even_if_shell_enabled_it(install_fixture):
    root, env = install_fixture
    entry = root / ".venv/bin/uvicorn"
    entry.parent.mkdir(parents=True)
    python_entry(entry, "import os,json\nprint(json.dumps({k:os.getenv(k) for k in ['ASR_IMPL','LIVEACT_ENABLED','LIVEACT_PERSISTENT','TTS_PREWARM_OPENERS']}))\n")
    result = subprocess.run(["bash", "scripts/start_server.sh"], cwd=root,
                            env={**env, "MODE": "mock", "LIVEACT_ENABLED": "true", "TLS": "0"},
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {
        "ASR_IMPL": "mock", "LIVEACT_ENABLED": "false",
        "LIVEACT_PERSISTENT": "false", "TTS_PREWARM_OPENERS": "false",
    }


@pytest.mark.parametrize("name", ["check_avatar_ws", "check_streaming_reply"])
def test_explicit_integration_modules_can_be_imported_without_connecting(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/integration" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
