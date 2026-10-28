import importlib.util
import json
from pathlib import Path
import struct
import unittest

spec=importlib.util.spec_from_file_location('wire',Path(__file__).resolve().parents[1]/'adapters/audio_wire.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


class AudioContractTests(unittest.TestCase):
    def wire(self):return w.metadata('a',22050)+w.record(b'A',b'\0\0\xff\x7f')+w.completed(2)
    def test_every_tcp_split_preserves_pcm(self):
        blob=self.wire()
        for cut in range(len(blob)+1):
            decoder=w.PCMDecoder('a',22050)
            out=decoder.feed(blob[:cut])+decoder.feed(blob[cut:]);decoder.finish()
            self.assertEqual(b''.join(out),b'\0\0\xff\x7f')
    def test_single_byte_transport_fragments(self):
        decoder=w.PCMDecoder('a',22050);out=[]
        for byte in self.wire():out+=decoder.feed(bytes([byte]))
        decoder.finish();self.assertEqual(len(b''.join(out)),4)
    def test_missing_end_is_failure(self):
        decoder=w.PCMDecoder('a',22050);decoder.feed(w.metadata('a',22050))
        with self.assertRaises(w.ProtocolError):decoder.finish()
    def test_wrong_request_cannot_deliver(self):
        with self.assertRaises(w.ProtocolError):w.PCMDecoder('b',22050).feed(self.wire())
    def test_rate_mismatch_rejected(self):
        with self.assertRaises(w.ProtocolError):w.PCMDecoder('a',24000).feed(self.wire())
    def test_partial_sample_rejected(self):
        decoder=w.PCMDecoder('a',22050);decoder.feed(w.metadata('a',22050))
        with self.assertRaises(w.ProtocolError):decoder.feed(w.record(b'A',b'x'))
    def test_wrong_end_count_rejected(self):
        decoder=w.PCMDecoder('a',22050);decoder.feed(w.metadata('a',22050))
        with self.assertRaises(w.ProtocolError):decoder.feed(w.completed(10))
    def test_late_audio_rejected(self):
        decoder=w.PCMDecoder('a',22050);decoder.feed(self.wire())
        with self.assertRaises(w.ProtocolError):decoder.feed(w.record(b'A',b'\0\0'))
    def test_oversized_record_rejected_before_body(self):
        with self.assertRaises(w.ProtocolError):w.PCMDecoder('a',22050).feed(w.HEADER.pack(b'A',w.MAX_RECORD_BYTES+1))
    def test_truncated_record_rejected(self):
        decoder=w.PCMDecoder('a',22050);decoder.feed(self.wire()[:-1])
        with self.assertRaises(w.ProtocolError):decoder.finish()


if __name__=='__main__':unittest.main()
