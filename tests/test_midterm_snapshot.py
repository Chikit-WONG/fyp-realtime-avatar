"""The meeting snapshot must round-trip original bytes on Windows and POSIX."""
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


CANDIDATE = Path(__file__).resolve().parents[1] / "benchmark" / "candidates" / "r13-midterm-recording-20261126-r1"
SPEC = importlib.util.spec_from_file_location("midterm_snapshot", CANDIDATE / "materialize.py")
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


class MidtermSnapshotTests(unittest.TestCase):
    def test_portable_relative_paths(self):
        self.assertEqual(snapshot.relative_path("app/.env.example").as_posix(), "app/.env.example")
        for name in ("", ".", "../file", "/absolute", "C:/work", "C:work", "app//file", "app\\file",
                     "app/extra:stream", "payload/AUX.txt", "payload/file."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                snapshot.relative_path(name)

    def test_copy_preserves_both_sources_and_line_endings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = root / "benchmark" / "candidates" / "meeting"
            sources = (("base", root / "previous", "app/script.py", b"a\r\nb\r\n"),
                       ("override", cand / "overrides", "payload/script.sh", b"a\nb\n"))
            index = {"base_directory": "previous", "files": {}}
            for label, folder, name, data in sources:
                path = folder / name
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
                index["files"][name] = {"from": label, "sha256": hashlib.sha256(data).hexdigest()}
            snapshot.verify_or_copy(index, cand, root / "assembled")
            for _, _, name, data in sources:
                self.assertEqual((root / "assembled" / name).read_bytes(), data)

    def test_mismatched_source_is_rejected_before_writing_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = root / "benchmark" / "candidates" / "meeting"
            source = root / "previous" / "file.txt"
            source.parent.mkdir()
            source.write_bytes(b"changed")
            index = {"base_directory": "previous", "files": {"file.txt": {"from": "base", "sha256": "0" * 64}}}
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                snapshot.verify_or_copy(index, cand, root / "assembled")
            self.assertFalse((root / "assembled" / "file.txt").exists())


if __name__ == "__main__":
    unittest.main()
