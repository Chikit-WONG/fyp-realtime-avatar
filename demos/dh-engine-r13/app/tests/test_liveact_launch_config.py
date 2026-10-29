from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gpu2_launcher_exposes_vae_and_sr_blend():
    source = (ROOT / "scripts/start_gpu2_liveact.sh").read_text()
    assert 'LIVEACT_VAE_MODE' in source
    assert '--vae_mode' in source
    assert 'flash_vae' in source
    assert 'export LIVEACT_SR_BLEND="${LIVEACT_SR_BLEND:-1.0}"' in source
    example = (ROOT / 'deploy/gpu2.env.example').read_text()
    assert 'LIVEACT_SR_BLEND=0.7' in example
    assert 'LIVEACT_VAE_MODE=flash_vae' in example
    assert 'LIVEACT_VAE_STARTUP_TIMEOUT_SEC=600' in example
    assert 'GPU_MPS=1' in example
    assert 'LIVEACT_STREAM_ARCHIVE=0' in example
    assert 'LIVEACT_TURN_CHUNK_BURST=0' in example
    env_example = (ROOT / '.env.example').read_text()
    assert 'LIVEACT_VAE_MODE=flash_vae' in env_example
    assert 'LIVEACT_VAE_STARTUP_TIMEOUT_SEC=600' in env_example
    assert 'VOXCPM_STEPS=6' in env_example
    assert 'GPU_MPS=1' in env_example
    assert 'LIVEACT_STREAM_ARCHIVE=0' in env_example
    assert 'LIVEACT_TURN_CHUNK_BURST=0' in env_example
    app = (ROOT / 'scripts/start_gpu2_app.sh').read_text()
    assert 'LIVEACT_TURN_CHUNK_BURST:-0' in app
    liveact = (ROOT / 'scripts/start_gpu2_liveact.sh').read_text()
    assert 'LIVEACT_STREAM_ARCHIVE:-0' in liveact
    assert 'source scripts/gpu_mps.sh' in liveact
