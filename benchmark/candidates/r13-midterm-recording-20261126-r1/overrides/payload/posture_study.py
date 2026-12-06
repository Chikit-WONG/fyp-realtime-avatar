"""Order-balanced ordinary answers and explicitly requested positive motion controls."""
import json
from pathlib import Path
import urllib.parse

import demo_assets
import reference_contract as contract

TAIL_MS = 14000
NOD_CASE = ("requested_nod", "按要求点头", "p15", None, True)
# The clock starts at the last active received avatar PCM observation, not a text event.
# Capture an extra second before stopping, then verify the saved audio and frame timestamps.
WAIT_FOR_TAIL = """id => {
  const injection = injections.find(value => value.id === id);
  if (!injection || recorder?.state !== 'recording') return false;
  const readings = levels.filter(value => value.t_ms >= injection.last_spoken_t_ms - 300);
  if (!readings.some(value => value.rms > .008)) return false;
  const active = readings.filter(value => value.rms > .001 || value.peak > .006);
  const end = Math.min(readings.at(-1)?.t_ms ?? 0, frames.at(-1)?.t_ms ?? 0);
  return active.length > 0 && end - active.at(-1).t_ms >= 15000;
}"""


def sequence(direct, hair):
    for block, voices in (("AB", ("S1", "R5")), ("BA", ("R5", "S1"))):
        for position, voice in enumerate(voices, 1):
            name = voice + "-direct_qa" if block == "AB" else "order-BA-" + voice + "-direct_qa"
            yield voice, direct, name, block, position
    for case, voices in ((NOD_CASE, ("S1", "R5")), (hair, ("R5", "S1"))):
        for voice in voices:
            yield voice, case, voice + "-" + case[0], None, None


def measure_tail(metrics, input_id):
    injections = metrics.get("injections", [])
    if metrics.get("audio_meter_source") != "incoming_avatar_only" or [j["id"] for j in injections] != [input_id]:
        return {"passed": False, "reason": "unbound audio meter or unexpected inputs"}
    after = injections[0]["last_spoken_t_ms"] - 300
    levels = [x for x in metrics["levels"] if x["t_ms"] >= after]
    active = [x["t_ms"] for x in levels if x["rms"] > .001 or x["peak"] > .006]
    frames = metrics["frames"]
    if not active or not frames or not any(x["rms"] > .008 for x in levels):
        return {"passed": False, "reason": "no observed remote reply or video"}
    end = min(levels[-1]["t_ms"], frames[-1]["t_ms"])
    last = active[-1]
    measured = end - last
    instants = [last] + [x["t_ms"] for x in levels if last < x["t_ms"] <= end] + [end]
    max_gap = max(b-a for a,b in zip(instants, instants[1:]))
    return {"passed": measured >= TAIL_MS and max_gap <= 1000, "min_required_ms": TAIL_MS,
            "last_active_remote_ms": last, "last_audio_and_video_ms": end, "observed_quiet_ms": measured,
            "max_audio_observation_gap_ms": max_gap, "source": "decoded incoming avatar track",
            "rms_activity_threshold": .001, "peak_activity_threshold": .006}


def record(args, origin, voices, selected, observer, recorder):
    from playwright.sync_api import sync_playwright
    results = []
    ordered = []
    target = args.directory/"captures"
    assert selected["id"] == demo_assets.IMAGE and target.is_dir()
    fixtures = {row["id"]: row for row in recorder.FIXTURES}
    with sync_playwright() as browser:
        for label, case, name, block, position in sequence(recorder.CASES[0], recorder.HAIR_CASE):
            voice_id = demo_assets.VOICES[label]
            voice = next(x for x in voices if x["id"] == voice_id)
            query = dict(voice_id=voice_id, voice_revision=voice["revision"], lang="zh",
                         image_id=selected["id"], image_revision=selected["revision"])
            config = dict(query, job_id=args.job_id, calibration=False, voice_label=label,
                          gateway_ws=origin.replace("http://", "ws://", 1)+"/ws?"+urllib.parse.urlencode(query),
                          order_block=block, position=position, posture_study=True,
                          first_input_sha256=fixtures[case[2]]["sha256"])
            row = recorder.capture(browser, target/name, config, case, observer)
            evidence = {"passed": False, "reason": "missing saved browser metrics"}
            paths = list((target/name).glob("[0-9]*.json"))
            if len(paths) == 1:
                data = contract.read(paths[0])
                evidence = measure_tail(data, case[2])
                row["asr"] = [x for x in data.get("logs", []) if x["type"] == "asr_final"]
                row["reply_plans"] = [x for x in data.get("logs", []) if x["type"] == "avatar_action_plan" and x.get("action_source") == "reply"]
            contract.save(target/name/"posture-tail.json", evidence)
            row["posture_tail"] = evidence
            ordered.append(dict(voice=label, case=case[0], directory=name, block=block, position=position,
                                input=case[2], input_sha256=config["first_input_sha256"]))
            results.append(row)
    complete = len(results) == 8 and all(x.get("usable") and x.get("transport_finished") and x["posture_tail"]["passed"] for x in results)
    contract.save(args.directory/"browser-result.json", dict(binding=contract.read(contract.ROOT/"payload/job-binding.json"),
                  capture_complete=complete, mechanical_checks_passed=complete and all(x.get("mechanical_checks_passed") for x in results),
                  all_cases_passed=False, perceptual_and_native_tail_acceptance_pending=True,
                  sessions=results, recording_order=ordered, registration_requests=0, audition_preview_synthesis_requests=0))
    if not complete:
        raise SystemExit("One or more original recordings or their fourteen-second tails is incomplete.")
