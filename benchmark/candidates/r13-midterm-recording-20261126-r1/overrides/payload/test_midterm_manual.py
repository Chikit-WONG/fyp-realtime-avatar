"""CPU regressions for the changed manual entry, budget window and public UI."""
import ast
import importlib.util
from pathlib import Path
import re
import unittest
from unittest.mock import patch
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import human_session as manual
import reference_contract as contract


class LiveSessionTests(unittest.TestCase):
    def test_blackout_and_boundary(self):
        for epoch in (manual.NOT_BEFORE-7200, manual.NOT_BEFORE-1):
            with self.assertRaises(RuntimeError):
                manual.check_start(epoch)
        manual.check_start(manual.NOT_BEFORE)
        manual.check_start(manual.NOT_BEFORE+1)

    def test_human_time(self):
        appointment = manual.APPOINTMENT
        early_link = appointment - 18 * 60
        deadline = manual.NOT_BEFORE + contract.SOFT_SECONDS
        self.assertEqual(manual.window_end(early_link, appointment, deadline), appointment + 3600)
        self.assertEqual(manual.window_end(early_link, None, deadline), deadline - 15)
        self.assertEqual(manual.window_end(early_link, appointment-60, deadline), appointment + 3540)
        self.assertEqual(manual.window_end(early_link, appointment+420, appointment+8000), appointment+3900)
        late = appointment + 3*3600
        self.assertEqual(manual.window_end(late, None, late+8000), late+3900)
        self.assertEqual(manual.window_end(late, late+10, late+8000), late+3610)
        with self.assertRaises(ValueError):
            manual.window_end(early_link, early_link-1, deadline)

    def test_confirm_scheduler_begin_before_releasing(self):
        manual.check_release({'EligibleTime':manual.SCHEDULER_BEGIN}, manual.NOT_BEFORE-60)
        for value in ('Unknown','2026-11-25T19:00:00','2026-11-26T08:19:00'):
            with self.assertRaises(ValueError):
                manual.check_release({'EligibleTime':value}, manual.NOT_BEFORE-1)

    def test_ports_and_ui(self):
        self.assertEqual(manual.browser_turn(), 'turn:127.0.0.1:19378?transport=tcp')
        self.assertNotEqual(manual.TURN_PORT, manual.WEB_PORT)
        ui = (P.parent/'app/engine/web/app.js').read_text(encoding='utf-8')
        self.assertIn('video: false', ui)
        self.assertIn('peer.addTrack(track, stream)', ui)
        self.assertIn('addTransceiver("video", {direction: "recvonly"})', ui)
        self.assertIn('imagePicker.prepareCall()', ui)
        self.assertIn('voicePicker.prepareCall()', ui)

    def test_manual_entry(self):
        body = (P/'full_controller.py').read_text(encoding='utf-8')
        tree = ast.parse(body)
        full = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FullRun')
        record = next(n for n in full.body if isinstance(n,ast.FunctionDef) and n.name=='record')
        self.assertIn('human_session.serve(self)', ast.unparse(record))
        self.assertNotIn('browser_command', ast.unparse(record))
        self.assertNotIn('self.browser_admission()',body)
        main = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        self.assertLess(ast.unparse(main).index('human_session.check_start'),ast.unparse(main).index('FullRun('))
        self.assertIn('process_owner.cleanup(self.children, self.root)',body)
        self.assertIn('self.renderer_device_access()',body)
        self.assertIn('self.tts_admission()',body)

    def test_scheduler_budget(self):
        sbatch=(P/'full.sbatch').read_bytes()
        self.assertNotIn(b'\r',sbatch)
        contract.launch_contract(sbatch.decode())
        self.assertEqual(contract.MAX_SECONDS, 135*60)
        self.assertEqual(contract.SOFT_SECONDS, 134*60)
        self.assertIn('--begin=2026-11-26T08:20:00', (P/'reference_ops.py').read_text(encoding='utf-8'))
        self.assertIn('human_session.check_release(f,time.time())', (P/'reference_ops.py').read_text(encoding='utf-8'))
        self.assertIn(b'#SBATCH --begin=2026-11-26T08:20:00', sbatch)
        self.assertIn(b'#SBATCH --partition=acd_ue', sbatch)
        with self.assertRaises(ValueError):
            contract.launch_contract(sbatch.decode().replace('--partition=acd_ue', '--partition=acd_u'))
        self.assertEqual(contract.JOB_NAME, 'fyp-r13-midterm-live')
        from decimal import Decimal
        self.assertEqual(3*135*Decimal('3.75')/60, Decimal('25.3125'))

    def test_image_identity(self):
        import hashlib
        raw=(P.parent/'inputs/page-upload/gloria.jpg').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),manual.WHITE_SHA)

if __name__=='__main__':
    unittest.main(verbosity=2)
