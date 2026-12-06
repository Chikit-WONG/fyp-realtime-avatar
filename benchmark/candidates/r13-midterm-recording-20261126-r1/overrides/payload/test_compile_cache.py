"""Real Linux cache directories and fail-closed ownership/storage contracts."""
from pathlib import Path
import json,os,sys,tempfile,types,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compile_cache as m

class Cache(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='fyp-cache-contract-',dir='/tmp')
        self.root=Path(self.tmp.name);self.state=self.root/'state/cpu-contract/full'
        self.state.mkdir(parents=True);(self.root/'payload').mkdir()
        self.patch=patch.object(m.c,'ROOT',self.root);self.patch.start()
    def tearDown(self):
        self.patch.stop();self.tmp.cleanup()
    def prepare(self):return m.prepare(self.state)
    def edit(self,fn):
        p=self.state/'compile-cache-host.json';d=json.loads(p.read_bytes());fn(d)
        p.write_text(json.dumps(d))
    def reject(self):
        with self.assertRaises((ValueError,FileNotFoundError)):m.verify_host(self.state)
    def test_real_private_local_two_binds(self):
        p=self.prepare();self.assertEqual(m.verify_host(self.state),p)
        binds=m.binds(self.state);self.assertEqual(len(binds),2)
        for kind,bind in zip(m.ROLE_KINDS['liveact'],binds):self.assertEqual(bind,str(Path(p['owner']['local_root'])/kind)+':'+str(m.TARGET/kind))
    def test_real_tts_three_exact_mounts(self):
        p=self.prepare();binds=m.binds(self.state,'voxcpm-omni');self.assertEqual(len(binds),3)
        self.assertEqual(set(p['directories']),set(m.KINDS))
        for kind,bind in zip(m.ROLE_KINDS['voxcpm-omni'],binds):self.assertEqual(bind,str(Path(p['owner']['local_root'])/kind)+':'+str(m.TARGETS[kind]))
    def test_tts_marker_corruption_refused(self):
        p=self.prepare();(Path(p['owner']['local_root'])/'voxcpm_triton/.fyp-compile-owner.json').write_text('bad');self.reject()
    def test_unknown_role_refused(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError,'unknown cache role'):m.binds(self.state,'engine')
    def test_missing_tts_manifest_directory_refused(self):
        self.prepare();self.edit(lambda d:d['directories'].pop('voxcpm_vllm'));self.reject()
    def test_nfs_rejected_before_prepare(self):
        with patch.object(m,'mount',return_value=dict(fstype='nfs',device='0:1',mount='/tmp')):
            with self.assertRaisesRegex(ValueError,'nonlocal'):self.prepare()
    def test_unknown_filesystem_rejected(self):
        with patch.object(m,'mount',return_value=dict(fstype='fuse',device='0:1',mount='/tmp')):
            with self.assertRaisesRegex(ValueError,'nonlocal'):self.prepare()
    def test_low_space_rejected(self):
        with patch.object(m.os,'statvfs',return_value=types.SimpleNamespace(f_bavail=1,f_frsize=4096,f_favail=10000)):
            with self.assertRaisesRegex(ValueError,'8GiB'):self.prepare()
    def test_low_inodes_rejected(self):
        with patch.object(m.os,'statvfs',return_value=types.SimpleNamespace(f_bavail=10**8,f_frsize=4096,f_favail=2)):
            with self.assertRaisesRegex(ValueError,'inodes'):self.prepare()
    def test_wrong_effective_uid_rejected(self):
        with patch.object(m.os,'geteuid',return_value=13356):
            with self.assertRaisesRegex(ValueError,'UID/GID'):self.prepare()
    def test_other_hostname_rejected(self):
        self.prepare();self.edit(lambda d:d['owner'].update(hostname='other-node'));self.reject()
    def test_other_job_rejected(self):
        self.prepare();self.edit(lambda d:d['owner'].update(job='cpu-other'));self.reject()
    def test_changed_helper_source_binding(self):
        self.prepare();self.edit(lambda d:d['owner'].update(helper_sha256='0'*64));self.reject()
    def test_outside_owned_tmp_prefix(self):
        self.prepare();self.edit(lambda d:d['owner'].update(local_root='/tmp/foreign'));self.reject()
    def test_world_readable_directory(self):
        p=self.prepare();Path(p['owner']['local_root']).chmod(0o755);self.reject()
    def test_changed_marker(self):
        p=self.prepare();(Path(p['owner']['local_root'])/'triton/.fyp-compile-owner.json').write_text('changed');self.reject()
    def test_symlink_directory(self):
        p=self.prepare();root=Path(p['owner']['local_root']);(root/'triton').rename(root/'original-triton')
        (root/'triton').symlink_to(root/'original-triton',target_is_directory=True);self.reject()
    def test_missing_directory(self):
        p=self.prepare();root=Path(p['owner']['local_root']);(root/'triton').rename(root/'original-triton');self.reject()
    def test_new_inode_with_same_marker(self):
        p=self.prepare();root=Path(p['owner']['local_root']);(root/'triton').rename(root/'original-triton')
        (root/'triton').mkdir(mode=0o700);(root/'triton/.fyp-compile-owner.json').write_bytes((root/'original-triton/.fyp-compile-owner.json').read_bytes());self.reject()
    def test_numeric_job_without_binding_rejected(self):
        state=self.root/'state/999999/full';state.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):m.prepare(state)
    def test_cpu_cannot_borrow_allocation(self):
        with patch.dict(os.environ,{'SLURM_JOB_ID':'846990'}):
            with self.assertRaisesRegex(ValueError,'borrow'):self.prepare()

if __name__=='__main__':unittest.main(verbosity=2)
