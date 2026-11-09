"""Exclude incomplete input sequences from paired latency summaries."""
import json,sys
from pathlib import Path
from statistics import median
KEYS=('ordinary_voice','ordinary_picture','long_voice','long_picture','stop_old_voice','old_picture_replaced','recovery_voice','recovery_picture')
def summarize(group):
    vals={k:[] for k in KEYS}
    for c in group:
        for t in c['turns']:
            prefix='ordinary' if t['fixture']=='p02' else 'long' if t['fixture'] in ('p10','p11') else 'recovery' if t['fixture'] in ('p03','p12') else None
            if prefix:
                vals[prefix+'_voice'].append(t.get('first_decoded_voice_s'))
                vals[prefix+'_picture'].append(t.get('first_attributed_presented_reply_s'))
        b=c.get('barge') or {}
        vals['stop_old_voice'].append(None if c.get('old_stop_confounded_by_pre_notice_pause') else b.get('spoken_to_last_old_decoded_estimate_s'))
        vals['old_picture_replaced'].append(b.get('spoken_to_next_distinct_picture_s'))
    return dict(calls=len(group),complete=sum(c['accepted'] for c in group),**{k:dict(median_s=median([x for x in v if x is not None]) if any(x is not None for x in v) else None,n=sum(x is not None for x in v)) for k,v in vals.items()})
def main(job):
    out=Path(job)/'review';calls=json.loads((out/'calls.json').read_text())
    old=out/'summary-unfiltered-preserved.json'
    if not old.exists():old.write_bytes((out/'summary.json').read_bytes())
    summary={}
    for arm,phases in calls.items():
        matched=[n for n in phases if n.startswith('pair-') and all(calls[a][n].get('paired_input_eligible') and calls[a][n]['accepted'] for a in calls)]
        completed=[n for n,c in phases.items() if n.startswith('pair-') and c.get('input_sequence_complete') and c['accepted']]
        holdout=[n for n in phases if n.startswith('stress-') and all(calls[a][n].get('paired_input_eligible') and calls[a][n]['accepted'] for a in calls)]
        summary[arm]={'formal':dict(summarize([phases[n] for n in matched]),call_names=matched,scope='Complete matched pairs only; fixed group order and different generated responses prevent population-level causal inference.'),'formal_complete_descriptive':dict(summarize([phases[n] for n in completed]),call_names=completed,scope='Individual complete formal calls; not paired-equivalent across arms.'),'holdout':dict(summarize([phases[n] for n in holdout]),call_names=holdout),'warmup':summarize([phases['warmup']]),'failed_or_incomplete':[n for n,c in phases.items() if not c['accepted'] or not c.get('input_sequence_complete')],'formal_captured':sum(n.startswith('pair-') for n in phases)}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main(sys.argv[1])
