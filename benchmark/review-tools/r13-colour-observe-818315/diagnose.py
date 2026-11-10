import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Attach real rollback acknowledgements to completed browser calls using local log clocks."""

from pathlib import Path

from datetime import datetime,timezone,timedelta

from statistics import median

import argparse,gzip,json,sys

H=Path(__file__).resolve().parent;W=H.parents[1];sys.path.insert(0,str(W/"fyp-realtime-avatar"))

from benchmark.r13_handoff import align,frame_time



def main(job):

    out=job/"review";assert (out/"blind-observations.json").is_file()

    calls=json.loads((out/"calls.json").read_text());result={}

    for step in capture_steps(job,'diagnose'):

        label=step.name.rsplit("-",1)[-1]

        trace=[json.loads(x) for x in gzip.open(step/"trace.jsonl.gz","rt",encoding="utf8")]

        log=(step/"private-diagnostics/engine.log").read_bytes().decode("utf8",errors="replace").split("\n")

        pairs=[];events=[];session=0;trace_sessions={}

        def identity(e):return json.dumps(e,sort_keys=True,separators=(",",":"))

        for line in log:

            try:wall=datetime.strptime(line[:23],"%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=timezone(timedelta(hours=8))).timestamp()*1000

            except ValueError:continue

            if "avtrace " in line:

                try:e=json.loads(line.split("avtrace ",1)[1])

                except ValueError:continue

                if e.get("stage")=="run_switch":session+=1

                trace_sessions[identity(e)]=session

                if isinstance(e.get("mono_ns"),int):pairs.append((wall,e["mono_ns"]/1e6))

            for prefix,kind in (("gesture history offer:","offer"),("playback rewind applied:","ack")):

                if prefix not in line:continue

                try:e=json.loads(line.split(prefix,1)[1])

                except ValueError:continue

                events.append(dict(wall_ms=wall,kind=kind,data=e,session=session))

        for e in events:

            close=sorted(pairs,key=lambda p:abs(p[0]-e["wall_ms"]))[:11]

            assert close

            e["estimated_mono_ms"]=e["wall_ms"]-median(a-b for a,b in close)

            e["clock_residual_range_ms"]=round(max(a-b for a,b in close)-min(a-b for a,b in close),3)

        phases=result[label]={}

        for tag,c in calls[label].items():

            d=json.loads(Path(c["metrics_file"]).read_text());joined,_=align(d["frames"],trace)

            selected=[e for _,e in joined if e];assert selected

            sids={trace_sessions[identity(e)] for e in selected};assert len(sids)==1

            sid=next(iter(sids));scoped_trace=[e for e in trace if trace_sessions.get(identity(e))==sid]

            lo=min(e["mono_ns"]/1e6 for e in selected);hi=max(e["mono_ns"]/1e6 for e in selected)

            assigned=[e for e in events if e["session"]==sid and lo<=e["estimated_mono_ms"]<=hi]

            acks=[e for e in assigned if e["kind"]=="ack" and e["data"].get("mode")=="interrupt"]

            for ack in acks:

                v=ack["data"]

                emitted=[e for e in selected if e.get("generation")==v.get("generation") and e.get("index",-1)>=v.get("first_frame",10**10)]

                ack["ack_generation_observed_in_browser"]=bool(emitted)

            floors=[e for e in scoped_trace if e.get("stage")=="fyp_retiring_source_floor"]

            phases[tag]=dict(negotiations=assigned,accepted_interrupts=acks,finite_audio_floor=floors,

                natural_handoff=[e for e in scoped_trace if e.get("stage")=="fyp_natural_handoff"],

                empty_window_recovery=[e for e in scoped_trace if e.get("stage")=="fyp_empty_window_recovery"],

                owned_action_events=[e for e in scoped_trace if e.get("stage") in ("fyp_owned_action_offer","fyp_owned_release_adopted","fyp_owned_release_complete")],

                short_tail=[e for e in scoped_trace if e.get("stage")=="fyp_short_tail_cut"],

                history_restore_ms=[e["data"].get("restore_ms") for e in acks],

                requested_action_cues=c.get("cues_during_formal_capture",[]),

                blocked_interrupt_guards=[e for e in scoped_trace if e.get("stage")=="fyp_interrupt_guard"])

    resident={}

    decoder=json.JSONDecoder()

    for step in sorted(job.glob("step-*")):

        label=step.name.rsplit("-",1)[-1];records=[];errors=[]

        path=step/"private-diagnostics/liveact.log"

        if path.exists():

            for n,line in enumerate(path.read_bytes().decode("utf8",errors="replace").split("\n"),1):

                marker="[FypResidentUndo] "

                cursor=0

                while (pos:=line.find(marker,cursor))>=0:

                    begin=pos+len(marker)

                    try:

                        record,end=decoder.raw_decode(line[begin:]);record["log_line"]=n;records.append(record)

                    except ValueError:errors.append(n)

                    cursor=begin

        resident[label]=dict(restore_records=records,parse_error_lines=errors,

            device_restore_bytes=sum(r.get("device_read_bytes",0) for r in records),

            host_restore_bytes=sum(r.get("host_read_bytes",0) for r in records),

            attribution="Worker records cover all restoration modes; not automatically assigned to particular calls or devices.")

    (out/"resident-activation.json").write_text(json.dumps(resident,indent=2)+"\n")

    (out/"branch-activation.json").write_text(json.dumps(result,indent=2)+"\n")

    print(json.dumps({a:{t:len(c["accepted_interrupts"]) for t,c in phases.items()} for a,phases in result.items()}))

if __name__=="__main__":

    ap=argparse.ArgumentParser();ap.add_argument("job",type=Path);main(ap.parse_args().job.resolve())

