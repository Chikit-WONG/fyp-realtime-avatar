"""Align idle gesture events and three turn changes to the recorded browser clock."""
from statistics import median
from .r13_handoff import align,frame_time

def end_of_answer(data,turn,next_input_ms):
    """Last voiced sample of a sustained segment before the next question, with a quiet tail."""
    first=turn["first_decoded_ms"]
    if first is None:return None
    rows=[r for r in data["levels"] if first-100<=r["t_ms"]<next_input_ms]
    ends=[b["t_ms"] for a,b in zip(rows,rows[1:]) if b["t_ms"]-a["t_ms"]<=55 and min(a["rms"],b["rms"])>.008]
    return ends[-1] if ends and rows[-1]["t_ms"]-ends[-1]>=1000 else None

def observations(data,metrics,trace):
    start=metrics["recording_origin_ms"]
    turns=metrics["turns"];barge=metrics["barge"]
    anchors={"normal_answer_end":None,"spoken_interruption":None,"replacement_reply":None}
    quiet={}
    roles=[i.get("kind") for i in data.get("injections",[])]
    standard=[t["fixture"] for t in turns]==["p02","p10","p03","p02"]
    if len(turns)==4 and (standard or roles==["normal","long_before_barge","barge","normal"]):
        anchors.update(normal_answer_end=end_of_answer(data,turns[0],turns[1]["input_start_ms"]),
                       spoken_interruption=barge.get("estimated_spoken_start_ms") if barge else None,
                       replacement_reply=turns[2]["first_attributed_ms"])
        for name,idx in (("after_normal",0),("after_replacement",2)):
            next_input=turns[idx+1]["input_start_ms"]
            end=end_of_answer(data,turns[idx],next_input)
            if end is not None and start is not None and next_input-end>=15000:
                quiet[name]=[round((end-start)/1000,4),round((end-start)/1000+15,4)]
    matched,_=align(data["frames"],trace)
    clocks=[(frame_time(f),e["mono_ns"]/1e6) for f,e in matched if e is not None]
    # Use same-call, locally adjacent emitted/presented matches. Cue timestamps are diagnostic estimates.
    cues=[]
    if clocks and start is not None:
        lo,hi=min(t for _,t in clocks),max(t for _,t in clocks)
        visible_runs={e["run"] for _,e in matched if e is not None and e.get("run")}
        for e in trace:
            if e.get("stage") not in ("pilot_idle_cue_sent","pilot_idle_cue_returned"):continue
            when=e["mono_ns"]/1e6
            if not lo<=when<=hi:continue
            local=sorted(clocks,key=lambda pair:abs(pair[1]-when))[:11]
            shown_at=when+median(x-y for x,y in local)
            cues.append({"stage":e["stage"],"host":e["host"],"cue":e["cue"],"sid":e["sid"],"run":e["run"],
                         "same_rendered_run":e["run"] in visible_runs,"parked_owner":e["sid"]=="parked",
                         "approx_recording_s":round((shown_at-start)/1000,3)})
    anchors={k:round((v-start)/1000,4) if v is not None and start is not None else None for k,v in anchors.items()}
    return {"anchors":anchors,"quiet_observations_s":quiet,"presented_matches_used_for_clock":len(clocks),"cues_during_formal_capture":cues}
