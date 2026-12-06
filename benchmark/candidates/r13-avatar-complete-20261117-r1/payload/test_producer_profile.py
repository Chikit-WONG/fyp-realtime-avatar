from pathlib import Path
import hashlib
from liveact_experiments import step0_stream as m

def test_actual_worker_binding_has_reviewed_timing_only_source():
 source=Path(m.__file__).read_bytes()
 assert hashlib.sha256(source).hexdigest() in ('8cfdaf640e727f1f5b01ba343b239476cf9fc27402365eadec727cc43a98aab6', 'bdc50794fbfb10a0b4e0161aa05f0f8fcfb85dc1f8920f23830bc66699c7acb0')
 assert b'FypProducerPhase' in source

def test_cpu_wall_partitions_include_decoder_wait_without_extra_sync():
 text=Path(m.__file__).read_text()
 assert 'while self.decode_busy.is_set() and not self.stop.is_set():' in text
 assert text.count('_fyp_capture_done = time.perf_counter()')==1
 assert text.count('_fyp_model_done = time.perf_counter()')==1
 assert 'self.rewind_journal.capture(self.cache, stage, self.frame_len)' in text
 assert text.count('torch.cuda.synchronize(')==5
