"""An old ConvKV helper must not reintroduce the historical V-weight bug."""
import ast
from pathlib import Path


def test_legacy_migration_fixes_v_fallback_without_enabling_nhd(monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'liveact_experiments/convkv_nhd.py'
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'patch_source']
    namespace = {}
    exec(compile(tree, str(path), 'exec'), namespace)
    original = '''class Attention:
    def k_compress(self, k, n_frame=5):
        return self.memory_proj_k(k)
    def v_compress(self, v, n_frame=5):
        return self.memory_proj_k(v)
'''
    monkeypatch.setenv('LIVEACT_CONVKV_NHD', '0')
    migrated = {}
    exec(namespace['patch_source'](original), migrated)
    attention = migrated['Attention']()
    attention.memory_proj_k = lambda value: ('K', value)
    attention.memory_proj_v = lambda value: ('V', value)
    assert attention.k_compress(1) == ('K', 1)
    assert attention.v_compress(2) == ('V', 2)
