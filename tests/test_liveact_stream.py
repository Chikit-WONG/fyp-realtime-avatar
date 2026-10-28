import unittest
import numpy as np
from services.liveact_stream import StreamState,RATE,SAMPLES

class StreamTests(unittest.TestCase):
    @staticmethod
    def video(count):return np.zeros((count,2,2,3),np.uint8)
    def test_cancellation_discards_inflight_completion(self):
        state=StreamState();old=state.begin();state.append(old,0,np.ones(RATE*3,np.float32),True)
        work=state.take_work();state.cancel(old);new=state.begin();state.append(new,0,np.ones(500,np.float32)*.2,True)
        self.assertFalse(state.complete(work,self.video(work.frames)))
        with self.assertRaises(KeyError):state.pop(old,.001)
        replacement=state.take_work();self.assertEqual(replacement.block,0);self.assertEqual(replacement.frames,1)
        state.complete(replacement,self.video(1));result=state.pop(new);np.testing.assert_allclose(result[0].pcm[:500],.2)
        self.assertEqual(state.pop(new),'done')
    def test_context_wait_is_counted_not_truncated(self):
        state=StreamState();key=state.begin();state.append(key,0,np.zeros(55*SAMPLES-1,np.float32))
        self.assertIsNone(state.take_work());state.append(key,55*SAMPLES-1,np.zeros(1,np.float32))
        work=state.take_work();self.assertEqual(work.frames,21);self.assertEqual(len(work.audio),55*SAMPLES)
    def test_exact_audio_and_partial_last_frame(self):
        state=StreamState();key=state.begin();audio=np.arange(80000,dtype=np.float32)/np.float32(80000)
        state.append(key,0,audio,True);samples=[];sizes=[];offsets=[]
        while True:
            work=state.take_work()
            if work is None:break
            offsets.append(work.frame_offset);sizes.append(work.frames);state.complete(work,self.video(work.frames));samples.append(state.pop(key)[0].pcm)
        self.assertEqual(sizes,[21,32,31]);self.assertEqual(offsets,[0,21,53]);joined=np.concatenate(samples)
        np.testing.assert_array_equal(joined[:len(audio)],audio);self.assertTrue(np.all(joined[len(audio):]==0));self.assertEqual(state.pop(key),'done')
    def test_bounded_output_blocks(self):
        state=StreamState();key=state.begin();state.append(key,0,np.zeros(RATE*5,np.float32),True)
        for _ in range(2):
            work=state.take_work();state.complete(work,self.video(work.frames))
        self.assertIsNone(state.take_work());state.pop(key);self.assertIsNotNone(state.take_work())
    def test_60_second_cap_and_sequential_input(self):
        state=StreamState();key=state.begin()
        for i in range(6):state.append(key,i*RATE*10,np.zeros(RATE*10,np.float32))
        self.assertTrue(state.active.final);self.assertEqual(len(state.active.audio),60*RATE)
        with self.assertRaises(ValueError):state.append(key,0,np.zeros(1,np.float32))
    def test_out_of_order_pcm_and_nonfinite_rejected(self):
        state=StreamState();key=state.begin()
        with self.assertRaises(ValueError):state.append(key,1,np.zeros(1,np.float32))
        with self.assertRaises(ValueError):state.append(key,0,np.array([np.nan],np.float32))
    def test_empty_final_does_not_invoke_model(self):
        state=StreamState();key=state.begin();state.append(key,0,np.empty(0,np.float32),True)
        self.assertIsNone(state.take_work());self.assertEqual(state.pop(key),'done')
    def test_duplicate_completed_block_rejected(self):
        state=StreamState();key=state.begin();state.append(key,0,np.zeros(100,np.float32),True)
        work=state.take_work();state.complete(work,self.video(1))
        with self.assertRaises(ValueError):state.complete(work,self.video(1))
if __name__=='__main__':unittest.main()
