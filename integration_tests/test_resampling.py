"""Actual streaming sample conversion checks, run in qualified renderer Conda."""
import importlib.util,unittest
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('soxr'), 'Run in a renderer environment containing soxr')
class ResamplingTests(unittest.TestCase):
    def test_irregular_chunks_preserve_duration_and_frequency(self):
        import soxr
        values=(.25*np.sin(2*np.pi*440*np.arange(22050,dtype=np.float32)/22050)).astype(np.float32)
        converter=soxr.ResampleStream(22050,24000,1,dtype='float32',quality='HQ')
        chunks=[converter.resample_chunk(values[i:i+733],last=False) for i in range(0,len(values),733)]
        chunks.append(converter.resample_chunk(np.empty(0,dtype=np.float32),last=True))
        joined=np.concatenate(chunks);self.assertEqual(len(joined),24000)
        whole=soxr.resample(values,22050,24000,quality='HQ')
        self.assertLess(float(np.max(np.abs(joined-whole))),1e-5)
        peak=np.argmax(np.abs(np.fft.rfft(joined)));self.assertEqual(peak,440)

if __name__=='__main__':unittest.main()
