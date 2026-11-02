import copy
import importlib.util
import itertools
import random
import sys
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
helper_path=HERE/('frame_budget.py' if (HERE/'frame_budget.py').exists() else 'r13_frame_budget.py')
spec=importlib.util.spec_from_file_location('frame_budget_under_test',helper_path)
helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper)
preview_frame_budget=helper.preview_frame_budget;assert_reserved_frames=helper.assert_reserved_frames
relative=Path('demos/dh-engine-r13/app/third_party/liveact/liveact_experiments/stream_prompt_hold.py')
native=next(p for root in HERE.parents for p in (root/relative,root/'fyp-realtime-avatar'/relative) if p.is_file())
spec=importlib.util.spec_from_file_location('native_hold',native)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
Hold=mod.StreamPromptHold


def plan(stages=(2,1),skip=0,**kw):
    return dict(prompt='raise',phases=[dict(prompt=f'phase-{i}',stages=n) for i,n in enumerate(stages)],
        after='listen',command_id='1234',skip=skip,**kw)


def timeline(chunks, command, anchor=True, limit=1000):
    h=Hold();h.current='listen'; at=0;rows=[]
    for n,c in zip(range(limit),itertools.cycle(chunks)):
        h,event=preview_frame_budget(h,c,command if n==0 else None,anchor_ready=anchor)
        assert_reserved_frames(h,c)
        rows.append((at,at+c,h.current,event,copy.deepcopy(h)))
        at+=c
        if h.terminal:return rows
    return rows


class FrameBudgetTests(unittest.TestCase):
    def test_native_counterexample_still_exists(self):
        ends=[]
        for size in (16,8):
            h=Hold();at=0
            for n in range(10):
                h,event=h.preview(plan() if n==0 else None)
                if h.current=='listen':ends.append(at);break
                at+=size
        self.assertEqual(ends,[48,24])
    def test_aligned_cadences_same_action_duration(self):
        for sizes in ((16,),(8,),(4,)):
            with self.subTest(sizes=sizes):
                rows=timeline(sizes,plan())
                self.assertEqual(next(r[0] for r in rows if r[2]=='phase-1'),32)
                self.assertEqual(rows[-1][0],48)
    def test_alternating_chunks_never_shorten_any_phase(self):
        rows=timeline((4,8),plan())
        self.assertEqual(next(r[0] for r in rows if r[2]=='phase-1'),36)
        self.assertEqual(rows[-1][0],52)
        self.assertEqual(rows[-2][4]._fyp_frame_budget.overshoot_frames,0)
    def test_random_chunk_phase_overrun_bounded(self):
        rng=random.Random(1147)
        for case in range(200):
            stages=[rng.randrange(1,17) for _ in range(rng.randrange(1,4))]
            chunks=[rng.choice((4,8,16)) for _ in range(9)]
            rows=timeline(chunks,plan(stages))
            for i,n in enumerate(stages):
                selected=[r for r in rows if r[2]==f'phase-{i}']
                duration=selected[-1][1]-selected[0][0]
                self.assertGreaterEqual(duration,n*16)
                self.assertLess(duration,n*16+max(chunks))
    def test_skip_is_eight_frames_not_one_small_chunk(self):
        for size in (4,8):
            rows=timeline((size,),plan(skip=1))
            self.assertEqual(next(r[0] for r in rows if r[2]=='phase-0'),8)
    def test_skip_never_ends_early_on_large_chunk(self):
        rows=timeline((16,),plan(skip=1))
        self.assertEqual(next(r[0] for r in rows if r[2]=='phase-0'),16)
    def test_preview_does_not_mutate_source(self):
        h=Hold();h.current='listen';before=copy.deepcopy(vars(h))
        a,_=preview_frame_budget(h,8,plan());b,_=preview_frame_budget(h,8,plan())
        self.assertEqual(vars(h),before);self.assertEqual(vars(a),vars(b))
    def test_prefetch_repreview_does_not_double_consume(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        a,_=preview_frame_budget(h,4);b,_=preview_frame_budget(h,4)
        self.assertEqual(a._fyp_frame_budget,b._fyp_frame_budget)
        self.assertEqual(h._fyp_frame_budget.emitted_frames,8)
    def test_rollback_snapshot_restores_clock(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        saved=copy.deepcopy(h)
        live,_=preview_frame_budget(h,16)
        restored,_=preview_frame_budget(saved,4)
        self.assertEqual(live._fyp_frame_budget.emitted_frames,24)
        self.assertEqual(restored._fyp_frame_budget.emitted_frames,12)
        self.assertEqual(saved._fyp_frame_budget.emitted_frames,8)
    def test_new_command_resets_clock_even_same_id(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        h,_=preview_frame_budget(h,8,plan((1,)))
        self.assertEqual(h._fyp_frame_budget.requested_frames,16)
        self.assertEqual(h._fyp_frame_budget.remaining_frames,8)
    def test_simple_finite_prompt(self):
        rows=timeline((8,),dict(prompt='wave',stages=2,after='listen',command_id='44'))
        self.assertEqual(rows[-1][0],32)
    def test_plain_pose_clears_clock(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        h,_=preview_frame_budget(h,8,'stand')
        self.assertIsNone(h._fyp_frame_budget);self.assertEqual(h.current,'stand')
    def test_scene_lock_still_requires_anchor(self):
        rows=timeline((8,),plan((1,),lock='generated'),anchor=False,limit=40)
        self.assertFalse(rows[-1][4].terminal);self.assertEqual(rows[-1][3],'settle_wait')
        h,event=preview_frame_budget(rows[-1][4],8,anchor_ready=True)
        self.assertTrue(h.terminal);self.assertEqual(event,'lock')
    def test_scene_settling_has_full_48_frames(self):
        rows=timeline((8,),plan((1,),lock='generated'))
        settle=[r for r in rows if 'Hold the reached destination' in r[2]]
        self.assertEqual(settle[-1][1]-settle[0][0],48)
    def test_invalid_scene_identity_keeps_source(self):
        h=Hold();before=copy.deepcopy(vars(h))
        with self.assertRaises(ValueError):preview_frame_budget(h,8,plan(lock='generated',identity='wrong'))
        self.assertEqual(vars(h),before)
    def test_invalid_original_reference_keeps_source(self):
        h=Hold();before=copy.deepcopy(vars(h))
        with self.assertRaises(ValueError):preview_frame_budget(h,8,plan(reference='original'))
        self.assertEqual(vars(h),before)
    def test_bad_frame_size_before_state_use(self):
        for n in (0,-1,2,12,32,True,8.0,None):
            with self.subTest(n=n),self.assertRaises(ValueError):preview_frame_budget(Hold(),n,plan())
    def test_prefetch_mismatch_rejected(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        for n in (4,16,True,8.0):
            with self.subTest(n=n),self.assertRaises(ValueError):assert_reserved_frames(h,n)
    def test_tampered_counter_rejected(self):
        h,_=preview_frame_budget(Hold(),8,plan());h.stages_left=9
        with self.assertRaises(ValueError):preview_frame_budget(h,8)
    def test_budget_not_mutable_through_shallow_copy(self):
        h,_=preview_frame_budget(Hold(),8,plan())
        cloned=copy.copy(h)
        with self.assertRaises(AttributeError):cloned._fyp_frame_budget.remaining_frames=0

if __name__=='__main__':unittest.main(verbosity=2)
