"""Download corruption/resume tests use synthetic bytes, never model measurements."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import time
import unittest

spec=importlib.util.spec_from_file_location('locked_download',Path(__file__).resolve().parents[1]/'tools/download_locked.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class Response(io.BytesIO):
    def __init__(self,data,status=200,headers=None):
        super().__init__(data);self.status=status;self.headers=headers or {}


class Opener:
    def __init__(self,response):self.response=response;self.request=None
    def open(self,request,timeout):self.request=request;return self.response


class LockedDownloadTests(unittest.TestCase):
    def setUp(self):
        base=Path(__file__).resolve().parents[1]/'runtime/test-tmp'
        base.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=base)
        assert Path(self.tmp.name).resolve().is_relative_to(base.resolve())
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'model.bin';self.data=b'abcdefgh'
        self.item={'size':8,'sha256':hashlib.sha256(self.data).hexdigest()}
    def fetch(self,opener):return module.fetch_file('https://example.invalid/model',self.path,self.item,opener,time.monotonic()+5)
    def test_verified_small_file(self):
        self.assertEqual(self.fetch(Opener(Response(self.data))),'verified')
        self.assertEqual(self.path.read_bytes(),self.data)
    def test_valid_range_resume(self):
        self.path.with_name('model.bin.part').write_bytes(b'abcd')
        opener=Opener(Response(b'efgh',206,{'Content-Range':'bytes 4-7/8'}))
        self.fetch(opener);self.assertEqual(self.path.read_bytes(),self.data)
        self.assertEqual(opener.request.get_header('Range'),'bytes=4-')
    def test_server_ignores_range_and_restarts(self):
        self.path.with_name('model.bin.part').write_bytes(b'abcd')
        self.fetch(Opener(Response(self.data)));self.assertEqual(self.path.read_bytes(),self.data)
    def test_wrong_range_preserves_partial(self):
        part=self.path.with_name('model.bin.part');part.write_bytes(b'abcd')
        with self.assertRaises(ValueError):self.fetch(Opener(Response(b'efgh',206,{'Content-Range':'bytes 0-3/8'})))
        self.assertEqual(part.read_bytes(),b'abcd');self.assertFalse(self.path.exists())
    def test_corrupt_data_never_promoted(self):
        with self.assertRaises(ValueError):self.fetch(Opener(Response(b'bad_data')))
        self.assertFalse(self.path.exists())
    def test_existing_bad_final_is_not_overwritten(self):
        self.path.write_bytes(b'bad_data')
        with self.assertRaises(ValueError):self.fetch(Opener(Response(self.data)))
        self.assertEqual(self.path.read_bytes(),b'bad_data')
    def test_git_blob_hash(self):
        self.path.write_bytes(self.data)
        item={'size':8,'git_blob_sha1':hashlib.sha1(b'blob 8\0'+self.data).hexdigest()}
        self.assertTrue(module.digest_file(self.path,item))
    def test_path_escape_rejected(self):
        for p in ('../x','/x','C:/x','a\\x'):
            with self.assertRaises(ValueError):module.relative(p)


if __name__=='__main__':unittest.main()
