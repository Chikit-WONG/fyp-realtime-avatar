"""CPU-only regressions for resumable downloads; no network, torch, or GPU."""
import hashlib
import io
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ltx_download_wheels as downloader


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status, self.headers = status, headers or {}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.directory = Path(self.temp.name)
        self.payload = b"wheel-payload-for-atomic-verified-download"
        self.item = {"filename": "demo-1.0-py3-none-any.whl",
                     "url": "https://files.pythonhosted.org/demo.whl",
                     "hash": "sha256:" + hashlib.sha256(self.payload).hexdigest(),
                     "size": len(self.payload)}
        self.target = self.directory / self.item["filename"]
        self.partial = self.directory / (self.item["filename"] + ".part")

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_file_is_verified_and_skipped_without_network(self):
        self.target.write_bytes(self.payload)
        with patch.object(downloader.urllib.request, "urlopen", side_effect=AssertionError("network")):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "verified_existing")

    def test_range_resume_appends_only_matching_content_range(self):
        self.partial.write_bytes(self.payload[:7])
        def request(req, timeout):
            self.assertEqual(req.get_header("Range"), f"bytes=7-{len(self.payload)-1}")
            return Response(self.payload[7:], 206, {"Content-Range": f"bytes 7-{len(self.payload)-1}/{len(self.payload)}"})
        with patch.object(downloader.urllib.request, "urlopen", side_effect=request):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "downloaded_verified")
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertFalse(self.partial.exists())

    def test_ignored_range_restarts_instead_of_appending(self):
        self.partial.write_bytes(self.payload[:7])
        with patch.object(downloader.urllib.request, "urlopen", return_value=Response(self.payload)):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "downloaded_verified")
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_bad_hash_is_never_published_as_complete(self):
        with patch.object(downloader.urllib.request, "urlopen", side_effect=lambda *a, **k: Response(b"corrupt")), \
             patch.object(downloader.time, "sleep"):
            result = downloader.fetch(self.item, self.directory)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(self.target.exists())
        self.assertTrue(self.partial.exists())

    def test_corrupt_complete_file_is_preserved_and_reported(self):
        self.target.write_bytes(b"old-corrupt-file")
        with patch.object(downloader.urllib.request, "urlopen", side_effect=AssertionError("network")):
            result = downloader.fetch(self.item, self.directory)
        self.assertEqual(result["error"], "existing_file_hash_mismatch")
        self.assertEqual(self.target.read_bytes(), b"old-corrupt-file")

    def test_error_suppresses_signed_url(self):
        error = downloader.urllib.error.URLError("https://secret.invalid/path?token=SHOULD_NOT_PRINT")
        with patch.object(downloader.urllib.request, "urlopen", side_effect=error), \
             patch.object(downloader.time, "sleep"):
            result = downloader.fetch(self.item, self.directory)
        self.assertEqual(result["error"], "URLError")
        self.assertNotIn("SHOULD_NOT_PRINT", str(result))

    def test_bounded_ranges_finish_without_consuming_retry_budget(self):
        requests = []
        def request(req, timeout):
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.get_header("Range")).groups())
            requests.append((first, last))
            self.assertLessEqual(last-first+1, 8)
            return Response(self.payload[first:last+1], 206,
                            {"Content-Range": f"bytes {first}-{last}/{len(self.payload)}"})
        with patch.object(downloader, "SEGMENT_BYTES", 8), \
             patch.object(downloader.urllib.request, "urlopen", side_effect=request):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "downloaded_verified")
        self.assertGreater(len(requests), 3)
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_disconnection_resumes_after_last_written_byte(self):
        requests = []
        class InterruptedResponse(Response):
            def read1(inner, size):
                if inner.tell():
                    raise TimeoutError("simulated disconnect")
                return super().read1(min(size, 3))
        def request(req, timeout):
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.get_header("Range")).groups())
            requests.append((first,last))
            response_type = InterruptedResponse if len(requests)==1 else Response
            return response_type(self.payload[first:last+1], 206,
                                 {"Content-Range": f"bytes {first}-{last}/{len(self.payload)}"})
        with patch.object(downloader, "SEGMENT_BYTES", 8), \
             patch.object(downloader.time, "sleep"), \
             patch.object(downloader.urllib.request, "urlopen", side_effect=request):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "downloaded_verified")
        self.assertEqual(requests[1][0], 3)
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_large_ignored_range_preserves_previous_partial(self):
        self.partial.write_bytes(self.payload[:7])
        def request(*args, **kwargs):
            return Response(self.payload, 200, {"Content-Length": str(len(self.payload))})
        with patch.object(downloader, "SEGMENT_BYTES", 8), \
             patch.object(downloader.time, "sleep"), \
             patch.object(downloader.urllib.request, "urlopen", side_effect=request):
            self.assertEqual(downloader.fetch(self.item, self.directory)["status"], "failed")
        self.assertEqual(self.partial.read_bytes(), self.payload[:7])
        self.assertFalse(self.target.exists())

    def test_request_wall_deadline_applies_even_while_bytes_arrive(self):
        now = [0.0]
        class SlowResponse(Response):
            def read1(inner, size):
                now[0] += 61
                return super().read1(min(size,2))
        def request(req, timeout):
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.get_header("Range")).groups())
            return SlowResponse(self.payload[first:last+1],206,
                                {"Content-Range":f"bytes {first}-{last}/{len(self.payload)}"})
        with patch.object(downloader.time,"monotonic",side_effect=lambda:now[0]), \
             patch.object(downloader.time,"sleep"), \
             patch.object(downloader.urllib.request,"urlopen",side_effect=request):
            result=downloader.fetch(self.item,self.directory)
        self.assertEqual(result["error"],"TimeoutError")
        self.assertEqual(self.partial.read_bytes(),self.payload[:6])
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
