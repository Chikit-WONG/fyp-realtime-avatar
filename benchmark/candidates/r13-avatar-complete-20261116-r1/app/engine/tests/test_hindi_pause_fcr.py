"""Boundary and provenance checks for reviewed pause scoring."""

import unittest

from hindi_pause_fcr import pause_outcome, score, validate_review


class PauseFcrTest(unittest.TestCase):
    def setUp(self):
        self.candidates = {"schema": "hindi-native-pause-candidates/v1", "legacy_manifest_sha256": "abc",
                           "cases": [{"id": "case", "duration_seconds": 2,
                                      "pauses": [{"id": "pause", "start_sample": 8000,
                                                  "end_sample": 16000, "duration_ms": 500}]}]}
        self.review = {"schema": "hindi-native-pause-review/v1", "review_kind": "human_approved_by_user",
                       "gold_eligible": True, "legacy_manifest_sha256": "abc", "reviewer": "user",
                       "human_audio_listening": "user_attested_unverified",
                       "approval": {"source_user_instruction": "approved", "approved_decision_count": 2},
                       "decisions": {"pause": "yes", "case:terminal": "yes"}}

    def session(self, commit_at=None, metric=300, status="recorded", duration=2000, last_event=None):
        events = [{"type": "action", "name": "USER_SPEECH_START", "at": 10}]
        if commit_at is not None:
            events.append({"type": "action", "name": "COMMIT", "at": commit_at})
        if last_event is not None:
            events.append({"type": "bot_done", "at": last_event})
        return {"case_id": "case", "status": status, "browser_connected": True,
                "turns": [{"input": {"start": 0, "speechEnd": 1200, "durationMs": duration}, "events": events,
                           "measurements": {"server_speech_end_to_commit_ms": metric}}]}

    def test_strict_interior_and_eighty_ms_edge(self):
        pause = self.candidates["cases"][0]["pauses"][0]
        self.assertEqual(pause_outcome(pause, [750]), "false_cut")
        self.assertEqual(pause_outcome(pause, [580]), "ambiguous")
        self.assertEqual(pause_outcome(pause, [581]), "false_cut")
        self.assertEqual(pause_outcome(pause, [919]), "false_cut")
        self.assertEqual(pause_outcome(pause, [920]), "ambiguous")
        self.assertEqual(pause_outcome(pause, [1080]), "ambiguous")
        self.assertEqual(pause_outcome(pause, [1081]), "clear")

    def test_confirmed_cut_has_priority_over_ambiguous(self):
        result = score(self.candidates, self.review, {"case": self.session(700)})
        self.assertEqual(result["overall"]["false_cut"], 1)
        self.assertEqual(result["overall"]["fcr_lower_bound"], 1)
        self.assertEqual(result["terminal"]["early_cut"], 1)
        self.assertEqual(result["terminal"]["measured"], 0)

    def test_missing_session_contributes_to_upper_bound(self):
        result = score(self.candidates, self.review, {})
        self.assertEqual(result["overall"]["missing"], 1)
        self.assertEqual(result["overall"]["fcr_lower_bound"], 0)
        self.assertEqual(result["overall"]["fcr_upper_bound"], 1)
        self.assertEqual(result["terminal"]["missing"], 1)

    def test_old_evidence_without_actions_is_missing(self):
        session = self.session()
        session["turns"][0]["events"] = [{"type": "asr_final", "at": 1000}]
        result = score(self.candidates, self.review, {"case": session})
        self.assertEqual(result["overall"]["missing"], 1)

    def test_clean_terminal_requires_server_metric(self):
        result = score(self.candidates, self.review, {"case": self.session(1400, 320)})
        self.assertEqual(result["overall"]["clear"], 1)
        self.assertEqual(result["terminal"]["speech_end_to_commit_ms_p50"], 320)
        result = score(self.candidates, self.review, {"case": self.session(1400, None)})
        self.assertEqual(result["terminal"]["missing"], 1)

    def test_failed_session_can_prove_cut(self):
        result = score(self.candidates, self.review,
                       {"case": self.session(700, status="failed", duration=800)})
        self.assertEqual(result["overall"]["false_cut"], 1)

    def test_partial_input_and_event_window_cannot_prove_clear(self):
        partial = score(self.candidates, self.review,
                        {"case": self.session(1400, duration=900)})
        self.assertEqual(partial["overall"]["missing"], 1)
        late_input_early_events = score(self.candidates, self.review,
                                        {"case": self.session(duration=2000, last_event=900)})
        self.assertEqual(late_input_early_events["overall"]["missing"], 1)

    def test_pre_speech_end_commit_excluded_from_terminal_latency(self):
        result = score(self.candidates, self.review,
                       {"case": self.session(1100, metric=50, last_event=1500)})
        self.assertEqual(result["overall"]["clear"], 1)
        self.assertEqual(result["terminal"]["early_cut"], 1)
        self.assertIsNone(result["terminal"]["speech_end_to_commit_ms_p50"])

    def test_rejects_unapproved_or_mismatched_review(self):
        self.review["review_kind"] = "ai_draft"
        with self.assertRaisesRegex(ValueError, "user-approved"):
            validate_review(self.candidates, self.review)
        self.review["review_kind"] = "human_approved_by_user"
        self.review["decisions"]["extra"] = "yes"
        with self.assertRaisesRegex(ValueError, "IDs"):
            validate_review(self.candidates, self.review)

    def test_user_approval_provenance_is_required(self):
        self.review.pop("approval")
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_review(self.candidates, self.review)


if __name__ == "__main__":
    unittest.main()
