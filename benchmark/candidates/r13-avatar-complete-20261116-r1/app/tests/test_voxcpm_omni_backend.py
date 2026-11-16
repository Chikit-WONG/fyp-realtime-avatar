"""vLLM-Omni VoxCPM2 backend: launcher wiring and the Roadmap-facing contract.

Text-level checks in the same style as tests/test_liveact_launch_config.py: they
keep the two backends switchable and make sure the facade still answers what
server/tts/cosyvoice_client.py expects.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_start_voxcpm_dispatches_on_backend_without_touching_the_python_path():
    source = (ROOT / "scripts/start_voxcpm.sh").read_text()
    assert 'VOXCPM_BACKEND:=omni' in source
    assert 'exec scripts/start_voxcpm_omni.sh "$@"' in source
    # python 后端的老路径保持原样，回退开关才有意义（包在 third_party/VoxCPM/voxcpm）。
    assert 'third_party/VoxCPM' in source
    assert 'scripts/voxcpm_server.py' in source


def test_engine_launcher_pins_engine_flags_and_voice_storage():
    source = (ROOT / "scripts/start_voxcpm_omni_engine.sh").read_text()
    assert "--omni" in source
    assert "--served-model-name" in source
    assert "--gpu-memory-utilization" in source
    assert "--max-num-seqs" in source
    assert "VOXCPM_OMNI_DEPLOY_CONFIG-voxcpm2.yaml" in source
    assert 'SPEAKER_SAMPLES_DIR="${VOXCPM_OMNI_SPEAKER_DIR:-$PWD/voices_voxcpm_omni}"' in source
    assert 'VLLM_OMNI_SPEAKER_REGISTRATION_POLICY' in source
    # 端口分工：8105 是兼容口，8106 是引擎内部口。
    assert 'PORT="${VOXCPM_OMNI_PORT:-8106}"' in source


def test_engine_launcher_only_rewrites_diffusion_settings_when_they_differ():
    source = (ROOT / "scripts/start_voxcpm_omni_engine.sh").read_text()
    assert 'if [[ "$STEPS" != "10" || "$CFG" != "2.0" ]]' in source
    assert "scripts/voxcpm_omni_settings.py" in source
    assert "--verify" in source
    assert 'export PYTHONPATH="$OVERLAY' in source


def test_supervisor_waits_for_the_engine_and_reaps_it():
    source = (ROOT / "scripts/start_voxcpm_omni.sh").read_text()
    assert 'VOXCPM_OMNI_STARTUP_TIMEOUT_SEC:-600' in source
    assert 'curl -fsS "$BASE_URL/health"' in source
    assert "trap cleanup EXIT INT TERM" in source
    assert 'wait "$PROXY_PID"' in source


def test_installer_keeps_vllm_and_vllm_omni_in_one_env_and_one_version():
    source = (ROOT / "scripts/install_voxcpm_omni_env.sh").read_text()
    assert 'VLLM_VERSION="${VLLM_VERSION:-0.30.0}"' in source
    assert 'VLLM_OMNI_VERSION="${VLLM_OMNI_VERSION:-0.30.0}"' in source
    assert '"vllm==$VLLM_VERSION" --torch-backend=auto' in source
    assert '"vllm-omni==$VLLM_OMNI_VERSION"' in source
    assert '"voxcpm>=2.0"' in source
    assert "soxr" in source


def test_overlay_helper_refuses_to_guess_when_the_talker_changed():
    source = (ROOT / "scripts/voxcpm_omni_settings.py").read_text()
    assert "self._inference_timesteps = 10" in source
    assert "self._cfg_value = 2.0" in source
    assert "no longer matches the known literals" in source
    assert "lib/python*/site-packages/vllm_omni" in source


def test_facade_keeps_the_cosyvoice_surface():
    source = (ROOT / "scripts/voxcpm_omni_proxy.py").read_text()
    for route in ('@app.get("/info")', '@app.get("/speakers")', '@app.post("/tts")',
                  '@app.post("/clone")', '@app.delete("/speakers/{spk_id}")'):
        assert route in source
    # 客户端靠 /info 里的 model 名和 sample_rate 决策。
    assert '"model": "VoxCPM2"' in source
    assert '"clone_requires_text": False' in source
    assert "from chatterbox_voices import MAX_UPLOAD_BYTES, VoiceStore" in source
    # 参考音以注册音色的方式进引擎，而不是每个请求带 ref_audio。
    assert '"/v1/audio/speech"' in source
    assert '"/v1/audio/voices"' in source
    assert '"ref_audio"' not in source


def test_env_example_documents_the_backend_switch_and_ports():
    example = (ROOT / ".env.example").read_text()
    assert "VOXCPM_BACKEND=omni" in example
    assert "VOXCPM_OMNI_PORT=8106" in example
    assert "VOXCPM_PORT=8105" in example
    assert "VOXCPM_OMNI_VENV=" in example
    assert "VOXCPM_OMNI_GPU_MEMORY_UTILIZATION=" in example
    # 音色以 main 的 TTS_SPK_ID 为准，omni 后端不改变默认音色。
    assert "TTS_SPK_ID=spk_bcec238c7c9543fe" in example
