"""Join presented r13 browser frames to emitted model frames and measure spoken interruptions.

Usage: python -m benchmark.r13_handoff JOB_DIRECTORY --out REPORT.json
The input contains private server recordings. The report does not include audio, portraits or access data.
"""
import argparse
from array import array
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import wave
import zlib

def align(frames, trace):
    """Infer aiortc's per-call 32-bit RTP origin from stamped identities; reject ambiguous origins."""
    emitted=defaultdict(list)
    for event in trace:
        if event.get("stage")=="emitted" and event.get("run") and isinstance(event.get("index"),int):
            key=(zlib.crc32(event["run"].encode())&0xffff,event["index"])
            emitted[key].append(event)
    votes=Counter()
    for f in frames:
        if "source_index" in f and f.get("rtpTimestamp") is not None:
            pts={e["rtp_pts"] for e in emitted.get((f["source_run_code"],f["source_index"]),[])}
            votes.update((f["rtpTimestamp"]-p)&0xffffffff for p in pts)
    top=votes.most_common(2)
    reliable=bool(top and top[0][1]>=15 and (len(top)==1 or top[0][1]>1.5*top[1][1]))
    joined=[]
    for f in frames:
        exact=[]
        if reliable and "source_index" in f and f.get("rtpTimestamp") is not None:
            pts=(f["rtpTimestamp"]-top[0][0])&0xffffffff
            exact=[e for e in emitted.get((f["source_run_code"],f["source_index"]),[]) if e["rtp_pts"]&0xffffffff==pts]
        joined.append((f,exact[0] if len(exact)==1 else None))
    return joined,dict(stamped=sum("source_index" in f for f in frames),callbacks=len(frames),matched=sum(e is not None for _,e in joined),
                       offset_votes=top,offset_accepted=reliable)

def seconds(t,origin):
    return round((t-origin)/1000,3) if t is not None else None

def audible(levels,start,end):
    rows=[s for s in levels if start<=s["t_ms"]<end]
    # Reject isolated 20 ms meter spikes. Mark the first sample of the first consecutive voiced pair.
    return [x["t_ms"] for x,y in zip(rows,rows[1:]) if y["t_ms"]-x["t_ms"]<=55 and min(x["rms"],y["rms"])>.008]

def frame_time(f):
    return f.get("expected_display_t_ms") or f["t_ms"]

def leading_speech_ms(path,sha):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError("Unexpected interruption fixture")
    with wave.open(str(path)) as wav:
        assert wav.getsampwidth()==2 and wav.getnchannels()==1
        rate=wav.getframerate()
        samples=array("h",wav.readframes(wav.getnframes()))
        if sys.byteorder!="little":samples.byteswap()
    return 1000*next(i for i,s in enumerate(samples) if abs(s)>0.003*32768)/rate

def is_interruption_input(injection):
    return (injection.get("kind") == "barge"
            or ("kind" not in injection and injection["id"] == "p03"))


def session(path, trace, fixtures=None):
    data=json.loads(path.read_text(encoding="utf8"))
    assert not data["physical_microphone"] and not data["physical_speaker"]
    frames,coverage=align(data["frames"],trace)
    logs=data["logs"]; levels=data["levels"]; inputs=data["injections"]
    events=lambda kind:[e for e in logs if e["type"]==kind]
    errors=[e.get("message",e["type"]) for e in logs if e["type"] in ("client_error","error","busy")]
    recording=next((e["t_ms"] for e in logs if e["type"]=="recording_start_requested"),None)
    turns=[]
    for i,inj in enumerate(inputs):
        end=inj["last_spoken_t_ms"]
        until=inputs[i+1]["scheduled_start_t_ms"] if i+1<len(inputs) else (logs[-1]["t_ms"] if logs else end)
        starts=[e for e in events("avatar_audio_start") if end-300<=e["t_ms"]<until]
        start=starts[0] if len(starts)==1 else None
        trace_turn=None
        turn_resolution=None
        if start:
            opened={e["turn"] for e in trace if e.get("stage")=="playback_open" and e.get("run")==start.get("run_id")
                    and abs(e["offset_ms"]-start.get("pts_offset_ms",-100000))<5}
            if len(opened)==1:
                trace_turn=next(iter(opened))
                turn_resolution="unique_open"
            elif len(opened)>1:
                # Speculative opens can share a source offset, then close without emitting a single picture.
                emitted={e.get("turn") for e in trace if e.get("stage")=="emitted" and e.get("run")==start.get("run_id")} & opened
                presented={e.get("turn") for f,e in frames if e and e.get("run")==start.get("run_id")
                           and end<=frame_time(f)<until and e.get("source_pts_ms") is not None
                           and e["source_pts_ms"]>=start["pts_offset_ms"]-1} & opened
                if len(emitted)==1 and emitted==presented:
                    trace_turn=next(iter(emitted))
                    turn_resolution="sole_emitter_and_presenter_among_duplicate_opens"
        # Replacement can contain residual old sound after speech end; require a distinct quiet interval before attribution.
        first_sound=None
        candidates=audible(levels,end,until)
        if candidates and start:
            if not is_interruption_input(inj):first_sound=candidates[0]
            else:
                for t in candidates:
                    if t<start["t_ms"]-300:continue
                    before=[s["rms"] for s in levels if t-220<=s["t_ms"]<t-35]
                    if len(before)>=5 and max(before)<.008:
                        first_sound=t
                        break
        matching=[(f,e) for f,e in frames if e and trace_turn and e.get("turn")==trace_turn
                  and e.get("source_pts_ms") is not None and e["source_pts_ms"]>=start["pts_offset_ms"]-1
                  and end<=frame_time(f)<until]
        first_frame=frame_time(matching[0][0]) if matching else None
        trans=[e.get("text") for e in events("asr_final") if end-300<=e["t_ms"]<until]
        turns.append(dict(fixture=inj["id"],input_sha256=inj["sha256"],input_start_ms=inj["scheduled_start_t_ms"],speech_end_ms=end,
            asr=trans,turn_seq=start.get("turn_seq") if start else None,trace_turn=trace_turn,turn_resolution=turn_resolution,
            first_decoded_voice_s=seconds(first_sound,end),first_attributed_presented_reply_s=seconds(first_frame,end),
            first_decoded_ms=first_sound,first_attributed_ms=first_frame))
    interrupt=next((i for i,v in enumerate(inputs) if is_interruption_input(v)),None)
    barge=None
    if interrupt is not None and interrupt>0:
        old,new=turns[interrupt-1:interrupt+1]
        onset=inputs[interrupt]["scheduled_start_t_ms"]
        fixture_id=inputs[interrupt]["id"]
        if not re.fullmatch(r"p[0-9]{2,3}",fixture_id):
            raise ValueError(f"Unknown interruption fixture ID {fixture_id!r}")
        acoustic_onset=(onset+leading_speech_ms(fixtures/(fixture_id+".wav"),inputs[interrupt]["sha256"])) if fixtures else None
        cut=next((e for e in events("interrupt") if e["t_ms"]>=onset and e.get("turn_seq")==old["turn_seq"]),None)
        idle=next((e for e in events("avatar_status") if cut and e["t_ms"]>=cut["t_ms"] and e.get("state")=="idle" and e.get("splice") and e.get("turn_seq")==old["turn_seq"]),None)
        audio_end=new["first_decoded_ms"] or new["speech_end_ms"]
        old_levels=[l for l in levels if old["first_decoded_ms"] is not None and old["first_decoded_ms"]<=l["t_ms"]<audio_end-200 and l["rms"]>.008]
        limit=new["first_attributed_ms"] or new["speech_end_ms"]
        # A held picture may be labelled idle after the server changes state. Keep counting the same
        # source picture until a different one is presented, including repeats after the state change.
        def identity(e):
            return (e.get("run"),e.get("generation"),e.get("index"))
        old_images={identity(e) for e in trace if e.get("stage")=="emitted" and old["trace_turn"] and e.get("turn")==old["trace_turn"]}
        seen=[frame_time(f) for f,e in frames if e and identity(e) in old_images and old["speech_end_ms"]<=frame_time(f)<limit]
        first_different=next((frame_time(f) for f,e in frames if seen and e and frame_time(f)>seen[-1]
                              and identity(e) not in old_images),None)
        missing_after=sum(e is None for f,e in frames if (seen[-1] if seen else onset)<=frame_time(f)<limit)
        if new["first_decoded_ms"] is None:old_levels=[]
        barge=dict(scheduled_start_ms=onset,old_trace_turn=old["trace_turn"],interrupt_message_ms=cut["t_ms"] if cut else None,
            trigger_after_old_sound_s=seconds(onset,old["first_decoded_ms"]) if old["first_decoded_ms"] is not None else None,
            scheduled_to_interrupt_notice_s=seconds(cut["t_ms"],onset) if cut else None,
            scheduled_to_last_old_decoded_estimate_s=seconds(old_levels[-1]["t_ms"],onset) if old_levels and cut else None,
            scheduled_to_last_matched_old_picture_s=seconds(seen[-1],onset) if seen and cut else None,
            unmatched_after_last_old_picture=missing_after,
            confirmed_splice_source_delta_ms=(idle["idle_from_ms"]-cut["idle_from_ms"]) if cut and idle and "idle_from_ms" in cut and "idle_from_ms" in idle else None)
        if acoustic_onset is not None:
            barge.update(estimated_spoken_start_ms=acoustic_onset,spoken_to_interrupt_notice_s=seconds(cut["t_ms"],acoustic_onset) if cut else None,
                         spoken_to_last_old_decoded_estimate_s=seconds(old_levels[-1]["t_ms"],acoustic_onset) if cut and old_levels else None,
                         spoken_to_last_matched_old_picture_s=seconds(seen[-1],acoustic_onset) if cut and seen else None,
                         spoken_to_next_distinct_picture_s=seconds(first_different,acoustic_onset) if cut else None)
    states=[dict(t_ms=e["t_ms"],state=e.get("state"),turn_seq=e.get("turn_seq"),splice=e.get("splice",False)) for e in events("avatar_status")]
    return dict(run=data["run_id"],recording_origin_ms=recording,coverage=coverage,generated_maps=len(data["generated_frame_maps"]),
        turns=turns,barge=barge,avatar_states=states,errors=errors,
        max_callback_gap_s=max((seconds(frame_time(y),frame_time(x)) for x,y in zip(data["frames"],data["frames"][1:])),default=None))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job",type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--fixtures",type=Path,help="Directory with the original pinned p03.wav for acoustic onset correction")
    args=cli.parse_args();result={}
    for name in ("A","B"):
        arm=args.job/name
        if not arm.exists():continue
        path=arm/"trace.jsonl.gz"
        trace=[json.loads(line) for line in gzip.open(path,"rt",encoding="utf8")] if path.exists() else []
        rows={}
        for folder in sorted((arm/"captures").glob("*")):
            metrics=list(folder.glob("[0-9]*.json"))
            rows[folder.name]=dict(attempt=json.loads((folder/"summary.json").read_text()) if (folder/"summary.json").exists() else None,
                                   metrics=session(metrics[0],trace,args.fixtures) if len(metrics)==1 else None)
        result[name]={"phases":rows,"server_ack_events":sum(e.get("stage")=="video_presented" for e in trace),
                      "cue_order":[e["detail"] for e in trace if e.get("stage")=="listening_prompt"]}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":main()
