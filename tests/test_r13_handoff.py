import unittest
import zlib
from benchmark.r13_handoff import align, audible

class PresentedFrameTests(unittest.TestCase):
    def records(self):
        offset=2**32-1200
        code=zlib.crc32(b"run-one")&0xffff
        emitted=[dict(stage="emitted",run="run-one",index=i,rtp_pts=i*4500,turn="s:1") for i in range(25)]
        browser=[dict(source_run_code=code,source_index=e["index"],rtpTimestamp=(offset+e["rtp_pts"])%2**32) for e in emitted]
        return browser,emitted

    def test_wrapped_rtp_and_missing_pixel_stamp(self):
        frames,trace=self.records()
        frames.append({"rtpTimestamp":100})
        joined,counts=align(frames,trace)
        self.assertEqual(counts["matched"],25)
        self.assertEqual([e["index"] for _,e in joined[:-1]],list(range(25)))
        self.assertIsNone(joined[-1][1])

    def test_conflicting_source_clock_is_not_attributed(self):
        frames,trace=self.records()
        other=[dict(e,rtp_pts=e["rtp_pts"]+123) for e in trace]
        _,counts=align(frames,trace+other)
        self.assertFalse(counts["offset_accepted"])
        self.assertEqual(counts["matched"],0)

    def test_audio_onset_requires_consecutive_meter_samples(self):
        values=[0,.02,0,.03,.04,0]
        levels=[{"t_ms":20*i,"rms":v} for i,v in enumerate(values)]
        self.assertEqual(audible(levels,0,120),[60])

if __name__=="__main__":unittest.main()
