from pathlib import Path
import runpy


def test_patch_adds_current_stream_and_is_idempotent(tmp_path):
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                              'scripts/patch_sage_cuda_streams.py'))
    source = tmp_path / 'csrc/fused/fused.cu'
    source.parent.mkdir(parents=True)
    source.write_text('first<<<grid, block>>>(x);\n'
                      'second<<<grid, block, shared>>>(x);\n'
                      'third<<<grid, block, 0, stream>>>(x);\n')
    assert module['patch_tree'](tmp_path) == 2
    expected = source.read_text()
    assert 'first<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>' in expected
    assert 'second<<<grid, block, shared, at::cuda::getCurrentCUDAStream()>>>' in expected
    assert 'third<<<grid, block, 0, stream>>>' in expected
    assert module['patch_tree'](tmp_path) == 0
    assert source.read_text() == expected
