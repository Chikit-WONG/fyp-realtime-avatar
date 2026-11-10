"""Keep strict paired input eligibility while preparing partial-call failure evidence."""
import hashlib,json
from pathlib import Path
import cv2
from benchmark.r13_gestures import end_of_answer

def audit(calls,phases,fixtures,out):
    rows={};all_equal=True
    for phase in phases:
        names=['p01'] if phase=='warmup' else ['p02','p11','p12','p02'] if phase.startswith('stress-') else ['p02','p10','p03','p02']
        expected=[(n,hashlib.sha256((fixtures/(n+'.wav')).read_bytes()).hexdigest()) for n in names]
        actual={a:list(map(tuple,calls[a][phase]['inputs'])) for a in calls}
        equal=set(actual)=={'AY','AZ'} and all(v==expected for v in actual.values());all_equal &= equal
        rows[phase]={'paired_input_eligible':equal,'expected':expected,'actual':actual,'missing_arms':sorted({'AY','AZ'}-set(actual))}
        for arm,seq in actual.items():
            complete=seq==expected;prefix=seq==expected[:len(seq)]
            # Corrupted, reordered or extra inputs remain a hard failure, never silently aligned.
            assert seq and prefix,(arm,phase,'unexpected input content or order')
            row=calls[arm][phase];row['input_sequence_complete']=complete;row['paired_input_eligible']=equal
            if not complete: row['accepted']=False
    result={'all_pairs_eligible':all_equal,'phases':rows,'scope':'Partial valid-prefix captures retained as failure evidence only. Missing suffix is not completed or paired-equivalent; paired comparison clips exclude ineligible calls.'}
    (out/'input-sequence-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def partial_anchors(row,metrics,data):
    # Derive only actually observed anchors. Never invent an unobserved recovery or tail.
    if len(metrics['turns'])!=3:return
    origin=metrics['recording_origin_ms'];turns=metrics['turns'];barge=metrics.get('barge') or {}
    if origin is None:return
    end=end_of_answer(data,turns[0],turns[1]['input_start_ms'])
    spoken=barge.get('estimated_spoken_start_ms');replacement=turns[2].get('first_attributed_ms')
    for key,value in [('normal_answer_end',end),('spoken_interruption',spoken),('replacement_reply',replacement)]:
        row['anchors'][key]=None if value is None else round((value-origin)/1000,4)
    if end is not None and turns[1]['input_start_ms']-end>=15000:
        row['quiet_observations_s']['after_normal']=[round((end-origin)/1000,4),round((end-origin)/1000+15,4)]
    row['partial_capture']=True

def bounds(row):
    start=row['anchors'].get('spoken_interruption');end=row['anchors'].get('replacement_reply')
    # Missing interruption stays missing; review the entire failed capture.
    if start is not None and end is not None:return max(0,start-.5),end+1
    cap=cv2.VideoCapture(row['video']);assert cap.isOpened();last=0.
    while True:
        ok,_=cap.read()
        if not ok:break
        last=max(last,cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
    cap.release();assert last>0 and (start is None or last>start)
    return (0. if start is None else max(0,start-.5)),last-.1
