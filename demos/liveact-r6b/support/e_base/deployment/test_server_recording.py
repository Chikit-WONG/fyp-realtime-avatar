"""Offline JPEG/PCM recording tests; no environment, networking, models, or GPU."""
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave

from PIL import Image
from validate_transitions import ServerMediaRecorder


def jpeg():
    buffer=io.BytesIO()
    Image.new('RGB',(16,16),'red').save(buffer,format='JPEG')
    return buffer.getvalue()


def packet(frames=2,fps=25,pcm=b'\x01\x00'*1280):
    return {'frames':[base64.b64encode(jpeg()).decode()]*frames,'fps':fps,
            'audio':base64.b64encode(pcm).decode(),'sample_rate':16000}


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.folder=Path(self.temp.name)
        self.recorder=ServerMediaRecorder(self.folder)

    def tearDown(self):self.temp.cleanup()

    def test_complete_jpeg_and_pcm_timeline_are_exact(self):
        self.recorder.add(packet(),1.2)
        self.recorder.add(packet(),1.8)
        result=self.recorder.save(True)
        frames=sorted(self.folder.glob('frame-*.jpg'))
        self.assertEqual(len(frames),4)
        self.assertTrue(all(path.read_bytes()==jpeg() for path in frames))
        self.assertEqual(result['fps'],25)
        self.assertEqual(result['packets'][1]['frame_start'],2)
        self.assertEqual(result['packets'][1]['pcm_sample_start'],1280)
        self.assertEqual(result['packets'][1]['arrival_s'],1.8)
        self.assertAlmostEqual(result['video_duration_s'],.16)
        with wave.open(str(self.folder/'reply.wav'),'rb') as audio:
            self.assertEqual((audio.getframerate(),audio.getnchannels(),audio.getsampwidth()),(16000,1,2))
            self.assertEqual(audio.readframes(audio.getnframes()),b'\x01\x00'*2560)
        self.assertEqual(json.loads((self.folder/'media-timeline.json').read_text())['source'],
                         'server_generated_sequence_not_screen_recording')

    def test_idle_video_has_frames_and_no_fabricated_audio(self):
        recording=ServerMediaRecorder(self.folder,audio=False)
        item=packet();item.pop('audio');item.pop('sample_rate')
        recording.add(item,.2)
        result=recording.save(False)
        self.assertEqual(result['frames'],2)
        self.assertIsNone(result['audio_file'])
        self.assertFalse(result['complete'])
        self.assertFalse((self.folder/'reply.wav').exists())

    def test_frame_limit_rejects_packet_before_disk_write(self):
        self.recorder.frames=1200
        with self.assertRaisesRegex(RuntimeError,'frame/time bound'):
            self.recorder.add(packet(),1)
        self.assertEqual(list(self.folder.iterdir()),[])

    def test_duration_limit_rejects_packet_before_disk_write(self):
        with self.assertRaisesRegex(RuntimeError,'frame/time bound'):
            self.recorder.add(packet(frames=2,fps=.01),1)
        self.assertEqual(list(self.folder.iterdir()),[])

    def test_audio_rate_change_does_not_create_mixed_rate_wav(self):
        self.recorder.add(packet(),1)
        other=packet();other['sample_rate']=48000
        with self.assertRaisesRegex(RuntimeError,'sample rate changed'):
            self.recorder.add(other,2)
        self.assertEqual(self.recorder.frames,2)
        self.assertEqual(self.recorder.sample_rate,16000)

    def test_invalid_frame_or_partial_pcm_rejected_before_frame_writes(self):
        wrong=packet();wrong['frames']=['bm90LWEtanBlZw==']
        with self.assertRaises(Exception):self.recorder.add(wrong,1)
        odd=packet(pcm=b'\x00')
        with self.assertRaisesRegex(RuntimeError,'alignment'):
            self.recorder.add(odd,1)
        self.assertEqual(list(self.folder.iterdir()),[])

    def test_variable_fps_keeps_per_packet_duration(self):
        self.recorder.add(packet(fps=25),1)
        self.recorder.add(packet(fps=20),2)
        result=self.recorder.save(True)
        self.assertIsNone(result['fps'])
        self.assertAlmostEqual(result['video_duration_s'],.18)
        self.assertAlmostEqual(result['packets'][1]['video_pts_start_s'],.08)


if __name__=='__main__':unittest.main()
