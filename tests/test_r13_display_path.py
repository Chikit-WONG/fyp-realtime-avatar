import unittest

from benchmark.r13_display_path import window


def point(t, index, source_ms, generation=0):
    return ({"t_ms": t}, {"index": index, "source_pts_ms": source_ms,
                         "generation": generation, "run": "same"})


class DisplayPathTest(unittest.TestCase):
    def test_actual_source_cut_and_browser_pause_are_separate(self):
        sample = [point(10, 1, 50), point(60, 50, 2500), point(900, 100, 5000)]
        result = window(sample, 0, 1000)
        self.assertEqual(result["forward_cuts_at_least_500_ms"], 1)
        self.assertEqual(result["largest_source_advance_within_100_ms"]["source_advance_ms"], 2450)
        self.assertEqual(result["max_callback_gap_ms"], 840)

    def test_missing_identity_does_not_connect_two_distant_sources(self):
        sample = [point(10, 1, 50), ({"t_ms": 30}, None), point(60, 50, 2500)]
        result = window(sample, 0, 100)
        self.assertEqual(result["unmatched_callbacks"], 1)
        self.assertIsNone(result["largest_source_advance_within_100_ms"])

    def test_reset_and_repeated_picture_stay_explicit(self):
        sample = [point(10, 100, 5000), point(60, 1, 50, 1), point(80, 1, 50, 1)]
        result = window(sample, 0, 100)
        self.assertEqual(result["source_generation_changes"], 1)
        self.assertEqual(result["repeated_source_callbacks"], 1)
        self.assertEqual(result["reverse_source_steps"], 0)

    def test_empty_window_has_no_proven_continuity(self):
        result = window([], 100, 1600)
        self.assertEqual(result["callbacks"], 0)
        self.assertEqual(result["max_callback_gap_ms"], 1500)
        self.assertIsNone(result["largest_source_advance_within_100_ms"])

    def test_freeze_then_skip_is_not_mistaken_for_continuity(self):
        result = window([point(10, 1, 50), point(760, 41, 2050)], 0, 900)
        self.assertEqual(result["forward_cuts_at_least_500_ms"], 0)
        self.assertEqual(result["largest_source_advance"]["source_advance_ms"], 2000)
        self.assertEqual(len(result["same_run_freezes_at_least_250_ms"]), 1)
        self.assertEqual(len(result["source_advances_at_least_500_ms"]), 1)

    def test_generation_change_does_not_hide_forward_skip(self):
        result = window([point(10, 1, 50), point(60, 41, 2050, 1)], 0, 100)
        self.assertEqual(result["source_generation_changes"], 1)
        self.assertTrue(result["largest_source_advance"]["generation_changed"])
        self.assertEqual(len(result["source_advances_at_least_500_ms"]), 1)

    def test_different_runs_have_no_shared_source_clock(self):
        later = point(60, 1000, 50000)
        later[1]["run"] = "different"
        result = window([point(10, 1, 50), later], 0, 100)
        self.assertEqual(result["source_run_changes"], 1)
        self.assertIsNone(result["largest_source_advance"])

    def test_server_and_display_gaps_are_separate(self):
        first, second = point(10, 1, 50), point(760, 2, 100)
        first[1]["mono_ns"], second[1]["mono_ns"] = 1000000, 51000000
        result = window([first, second], 0, 900)
        gap = result["same_run_freezes_at_least_250_ms"][0]
        self.assertEqual(gap["server_emit_gap_ms"], 50)
        self.assertEqual(gap["display_gap_ms"], 750)
        self.assertEqual(result["source_advances_at_least_500_ms"], [])
