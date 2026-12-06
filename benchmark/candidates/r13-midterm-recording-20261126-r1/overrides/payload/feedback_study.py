"""Counterbalanced normal turns and live, spoken gesture controls on the two reviewed references."""
import urllib.parse

import demo_assets
import reference_contract as contract

MIN_QUIET_MS = 14000
STOP_CASES = frozenset(("stop_action", "wait_only", "delayed_release"))

# Uses only instruments on the incoming RTC track. The gesture controller never receives
# the recorder's microphone schedule, transcript labels or the activity intervals.
TAIL_EXPRESSION = """({ids, inputs, levels, frames, recording}) => {
  if (!recording || !ids.length || ids.length !== inputs.length ||
      !inputs.every((v,i) => v.id === ids[i] && Number.isFinite(v.last_spoken_t_ms))) return false;
  const first = inputs[0].last_spoken_t_ms - 300;
  let last = -Infinity, heard = false;
  for (const v of levels) {
    if (v.t_ms < first || !Number.isFinite(v.peak)) continue;
    if (v.rms > .008) heard = true;
    if (v.rms > .001 || v.peak > .006) last = v.t_ms;
  }
  const end = Math.min(levels.at(-1)?.t_ms ?? 0, frames.at(-1)?.t_ms ?? 0);
  return heard && end - Math.max(last, inputs.at(-1).last_spoken_t_ms) >= 15000;
}"""
CAPTURE_TAIL = "ids => (" + TAIL_EXPRESSION + ")({ids,inputs:injections,levels,frames,recording:recorder?.state==='recording'})"
PAGE_TAIL = "ids => (" + TAIL_EXPRESSION + ")({ids,inputs:__pageDemo.inputs,levels:__pageDemo.levels,frames:__pageDemo.frames,recording:__pageDemo.recorder?.state==='recording'})"

# A long pause can split the second microphone recording into two separate ASR finals.
# Wait for the final pertaining to the last voiced part, and do not require another idle
# transition when the turn was already idle by the time that clause arrived.
STOP_DONE = """id => {
  const x = injections.at(-1);
  if (!x || x.id !== id) return false;
  const after = x.last_spoken_t_ms - 300;
  const cut = logs.find(e => ['interrupt','avatar_stopped','cut_audio'].includes(e.type) && e.t_ms >= x.scheduled_start_t_ms);
  if (!cut || !logs.some(e => e.type === 'asr_final' && e.t_ms >= after)) return false;
  const status = logs.filter(e => e.type === 'avatar_status').at(-1);
  const last = levels.filter(e => e.rms > .008 && e.t_ms >= after).at(-1);
  return status?.state === 'idle' && performance.now()-Math.max(last?.t_ms ?? after, after) >= 1500;
}"""


def sequence(recorder):
    direct, _, follow, stop, _ = recorder.CASES
    for block, voices in (("AB", ("S1", "R5")), ("BA", ("R5", "S1"))):
        for position, voice in enumerate(voices, 1):
            prefix = "" if block == "AB" else "order-BA-"
            yield voice, direct, prefix + voice + "-direct_qa", block, position
    for case in (follow, stop, ("wait_only", "动作中只说等一下", "p11", "p16", True),
                 ("delayed_release", "停顿后再要求放手", "p11", "p17", True)):
        yield "R5", case, "R5-" + case[0], None, None


def quiet_tail(metrics, expected):
    inputs = metrics.get("injections", metrics.get("inputs", []))
    if (metrics.get("audio_meter_source") != "incoming_avatar_only"
            or [v.get("id") for v in inputs] != list(expected) or not inputs):
        return dict(passed=False, reason="unbound input or incoming audio track")
    if any("last_spoken_t_ms" not in x for x in inputs):
        return dict(passed=False, reason="unobserved microphone endpoint")
    start = inputs[0]["last_spoken_t_ms"] - 300
    levels = [v for v in metrics.get("levels", []) if v["t_ms"] >= start]
    frames = metrics.get("frames", [])
    if not frames or not levels or not all("peak" in x and "rms" in x for x in levels):
        return dict(passed=False, reason="missing video or incomplete incoming audio observations")
    if not any(v["rms"] > .008 for v in levels):
        return dict(passed=False, reason="no observed original incoming reply")
    last_audio = max(v["t_ms"] for v in levels if v["rms"] > .001 or v["peak"] > .006)
    final_input = inputs[-1]["last_spoken_t_ms"]
    anchor = max(final_input, last_audio)
    end = min(levels[-1]["t_ms"], frames[-1]["t_ms"])
    samples = [anchor, *(x["t_ms"] for x in levels if anchor < x["t_ms"] <= end), end]
    gap = max(b-a for a,b in zip(samples,samples[1:]))
    return dict(passed=end-anchor >= MIN_QUIET_MS and gap <= 1000, last_received_active_ms=last_audio,
                last_mic_speech_ms=final_input, observed_quiet_ms=end-anchor, last_audio_and_video_ms=end,
                max_audio_observation_gap_ms=gap, min_required_ms=MIN_QUIET_MS,
                source="incoming RTC audio only", rms_threshold=.001, peak_threshold=.006)


def record(args, origin, voices, selected, observer, recorder):
    from playwright.sync_api import sync_playwright
    from page_interaction import run as run_page

    target = args.directory / "captures"
    assert selected["id"] == demo_assets.IMAGE and target.is_dir()
    fixtures = {row["id"]: row for row in recorder.FIXTURES}
    sessions, order = [], []
    with sync_playwright() as browser:
        for label, case, directory, block, position in sequence(recorder):
            voice = next(v for v in voices if v["id"] == demo_assets.VOICES[label])
            query = dict(voice_id=voice["id"], voice_revision=voice["revision"], lang="zh",
                         image_id=selected["id"], image_revision=selected["revision"])
            expected = [case[2]] + ([case[3]] if case[3] else [])
            config = dict(query, job_id=args.job_id, calibration=False, voice_label=label,
                          gateway_ws=origin.replace("http://","ws://",1)+"/ws?"+urllib.parse.urlencode(query),
                          order_block=block, position=position, feedback_study=True,
                          first_input_sha256=fixtures[case[2]]["sha256"], input_sha256=[fixtures[k]["sha256"] for k in expected])
            dest = target / directory
            row = recorder.capture(browser, dest, config, case, observer)
            files = list(dest.glob("[0-9]*.json"))
            proof = quiet_tail(contract.read(files[0]), expected) if len(files)==1 else dict(passed=False,reason="no unique metrics")
            contract.save(dest/"feedback-tail.json", proof)
            row["feedback_tail"] = proof
            order.append(dict(voice=label, case=case[0], directory=directory, block=block, position=position,
                              inputs=expected, input_sha256=config["input_sha256"]))
            sessions.append(row)
        page = run_page(browser, args.directory, origin, voices, selected, feedback_tail=True)
    clips = len(sessions)==8 and all(r.get("usable") and r.get("transport_finished") and r["feedback_tail"]["passed"] for r in sessions)
    complete = clips and page["capture_complete"] and len(page["cases"])==2 and all(r.get("feedback_tail",{}).get("passed") for r in page["cases"])
    mechanical = complete and all(r.get("mechanical_checks_passed") for r in sessions) and page["functional_checks_passed"]
    contract.save(args.directory/"browser-result.json",
                  dict(binding=contract.read(contract.ROOT/"payload/job-binding.json"), capture_complete=complete,
                       mechanical_checks_passed=mechanical, all_cases_passed=False, perceptual_and_native_tail_acceptance_pending=True,
                       sessions=sessions, recording_order=order, page=page, registration_requests=0, audition_preview_synthesis_requests=0))
    if not complete or not mechanical:
        raise SystemExit("One or more originals, observed quiet tails or required capture triggers was incomplete.")
