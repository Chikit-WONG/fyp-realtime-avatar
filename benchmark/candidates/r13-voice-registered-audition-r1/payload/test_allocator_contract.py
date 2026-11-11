"""Only the two reviewed allocator settings may enter this experiment."""
import copy,json,unittest
from pathlib import Path
import window_protocol as p
from allocator_probe import BASE,REGISTER
class AllocatorContract(unittest.TestCase):
    def config(self):return json.loads((Path(__file__).resolve().parent/'feature-W.json').read_text())
    def test_two_reviewed_modes(self):
        for mode in (BASE,REGISTER):
            cfg=self.config()
            for k in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'):cfg['worker'][k]=mode
            p.features(cfg,self.config())
    def test_no_other_backend_or_extra_knob(self):
        for mode in ('backend:cudaMallocAsync',REGISTER+',expandable_segments:True',REGISTER.replace(':8',':4'),BASE+',pinned_use_cuda_host_register:True',''):
            cfg=self.config()
            for k in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'):cfg['worker'][k]=mode
            with self.assertRaises(ValueError):p.features(cfg,self.config())
    def test_alias_mismatch_rejected(self):
        cfg=self.config();cfg['worker']['PYTORCH_ALLOC_CONF']=REGISTER
        with self.assertRaises(ValueError):p.features(cfg,self.config())
    def test_existing_routes_still_fixed(self):
        cfg=self.config();cfg['worker']['LIVEACT_ATTENTION_BACKEND']='other'
        with self.assertRaises(ValueError):p.features(cfg,self.config())
if __name__=='__main__':unittest.main()
