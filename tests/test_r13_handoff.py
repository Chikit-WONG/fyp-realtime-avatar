import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import zlib
from benchmark.r13_handoff import align, audible, session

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

    def test_speculative_open_needs_unique_emitted_and_displayed_turn(self):
        browser,emitted=self.records()
        for i,(f,e) in enumerate(zip(browser,emitted)):
            f["t_ms"]=50*i
            e["source_pts_ms"]=50*i
        opens=[dict(stage="playback_open",turn=k,run="run-one",offset_ms=0) for k in ("s:1","unused")]
        path=Mock()
        path.read_text.return_value=json.dumps(dict(run_id="example",physical_microphone=False,physical_speaker=False,frames=browser,
            logs=[dict(type="avatar_audio_start",t_ms=40,turn_seq=1,run_id="run-one",pts_offset_ms=0),
                  dict(type="test_end",t_ms=1300)],levels=[],generated_frame_maps=[],
            injections=[dict(id="p02",scheduled_start_t_ms=0,last_spoken_t_ms=15,sha256="x")]))
        selected=session(path,emitted+opens)["turns"][0]
        self.assertEqual(selected["trace_turn"],"s:1")
        self.assertEqual(selected["first_attributed_presented_reply_s"],.035)
        emitted[2]["turn"]="unused"
        self.assertIsNone(session(path,emitted+opens)["turns"][0]["first_attributed_presented_reply_s"])

    def test_last_old_image_counts_repeats_labelled_idle(self):
        browser,emitted=self.records()
        for i,(f,e) in enumerate(zip(browser,emitted)):
            f["t_ms"]=i*50
            e.update(turn="s:1" if i<10 else ("s:2" if i>=20 else None),source_pts_ms=i*50,generation=1)
            if i in (10,11):
                e["index"]=f["source_index"]=9
        trace=emitted+[{"stage":"playback_open","turn":"s:1","run":"run-one","offset_ms":0},
                       {"stage":"playback_open","turn":"s:2","run":"run-one","offset_ms":1000}]
        logs=[{"type":"avatar_audio_start","t_ms":75,"run_id":"run-one","pts_offset_ms":0,"turn_seq":1},
              {"type":"interrupt","t_ms":500,"turn_seq":1,"idle_from_ms":500},
              {"type":"avatar_audio_start","t_ms":1000,"run_id":"run-one","pts_offset_ms":1000,"turn_seq":2},
              {"type":"test_end","t_ms":1250}]
        inputs=[{"id":"p10","last_spoken_t_ms":20,"scheduled_start_t_ms":0,"sha256":"x"},
                {"id":"p03","last_spoken_t_ms":850,"scheduled_start_t_ms":475,"sha256":"y"}]
        path=Mock()
        path.read_text.return_value=json.dumps(dict(run_id="trial",physical_microphone=False,physical_speaker=False,
            frames=browser,logs=logs,levels=[],injections=inputs,generated_frame_maps=[]))
        self.assertEqual(session(path,trace)["barge"]["scheduled_to_last_matched_old_picture_s"],.075)
        inputs[0].update(id="p11",kind="long_before_barge")
        inputs[1].update(id="p12",kind="barge")
        path.read_text.return_value=json.dumps(dict(run_id="holdout",physical_microphone=False,physical_speaker=False,
            frames=browser,logs=logs,levels=[],injections=inputs,generated_frame_maps=[]))
        with patch("benchmark.r13_handoff.leading_speech_ms",return_value=5) as start:
            measured=session(path,trace,Path("fixtures"))["barge"]
        start.assert_called_once_with(Path("fixtures/p12.wav"),"y")
        self.assertEqual(measured["estimated_spoken_start_ms"],480)
        self.assertEqual(measured["scheduled_to_last_matched_old_picture_s"],.075)

    def test_all_barge_fixtures_exclude_residual_old_sound(self):
        # Residual old voice exists at speech end. The new answer starts at
        # 1500 ms, after the new turn event and a measured quiet interval.
        levels=[dict(t_ms=t,rms=.03 if t<=1060 or 1500<=t<=1560 else 0)
                for t in range(1000,2000,20)]
        for fixture,kind in (("p03",None),("p12","barge"),("p99","barge")):
            with self.subTest(fixture=fixture):
                injection=dict(id=fixture,scheduled_start_t_ms=500,last_spoken_t_ms=1000,sha256="x")
                if kind is not None:injection["kind"]=kind
                path=Mock()
                path.read_text.return_value=json.dumps(dict(run_id="synthetic",physical_microphone=False,
                    physical_speaker=False,frames=[],generated_frame_maps=[],levels=levels,
                    logs=[dict(type="avatar_audio_start",t_ms=1400,run_id="r",pts_offset_ms=0),
                          dict(type="end",t_ms=2000)],injections=[injection]))
                turn=session(path,[])["turns"][0]
                self.assertEqual(turn["first_decoded_voice_s"],.5)

    def test_barge_without_a_quiet_interval_stays_unattributed(self):
        path=Mock()
        path.read_text.return_value=json.dumps(dict(run_id="synthetic",physical_microphone=False,
            physical_speaker=False,frames=[],generated_frame_maps=[],
            levels=[dict(t_ms=t,rms=.03) for t in range(1000,2000,20)],
            logs=[dict(type="avatar_audio_start",t_ms=1200,run_id="r",pts_offset_ms=0),dict(type="end",t_ms=2000)],
            injections=[dict(id="p12",kind="barge",scheduled_start_t_ms=500,last_spoken_t_ms=1000,sha256="x")]))
        self.assertIsNone(session(path,[])["turns"][0]["first_decoded_voice_s"])

if __name__=="__main__":unittest.main()
