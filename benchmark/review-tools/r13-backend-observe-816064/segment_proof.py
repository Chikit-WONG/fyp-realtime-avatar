"""Report actual segmented capture activation, bounded bytes, and timing after blind review."""
import json,sys
from pathlib import Path

def inspect(row):
    errors=[]
    for name in ('host_segment_latents','snapshot_ranges','original_ranges','snapshot_parts','history_bytes','combined_bytes','combined_cap','owner_device'):
        if name not in row:errors.append('missing '+name)
    if errors:return errors
    if row['host_segment_latents']!=2:errors.append('segment size is not 2')
    if not 0<row['original_ranges']<=row['snapshot_ranges']<=row['snapshot_parts']:errors.append('invalid range counts')
    if row['combined_bytes']!=row['history_bytes']+row['host_pool_bytes']:errors.append('combined bytes mismatch')
    if row['combined_cap']!=32*1024**3 or row['combined_bytes']>row['combined_cap']:errors.append('combined ceiling violation')
    if row['host_pool_bytes']>row['host_pool_cap'] or row['host_pool_cap']!=8*1024**3:errors.append('pool ceiling violation')
    if row['device_cap']!=16*1024**3 or row['device_headroom']!=10*1024**3:errors.append('device limits changed')
    if row['size']!=row['new_host_bytes']+row['pool_reused_bytes']:errors.append('host snapshot byte accounting mismatch')
    return errors

def main(job):
    review=job/'review';assert (review/'blind-observations.json').exists()
    data=json.loads((review/'host-pool-proof.json').read_text());out={}
    for step,d in data.items():
        captures=d['captures'];segmented=[e for e in captures if e.get('host_segment_latents')==2]
        violations=[dict(line=e['line'],errors=inspect(e)) for e in captures if step.rsplit('-',1)[-1] in ('AW','AX') and inspect(e)]
        out[step]=dict(capture_rows=len(captures),segmented_rows=len(segmented),owners=sorted({e.get('owner_device','unknown') for e in segmented}),
            violations=violations,observed_candidate_active=step.rsplit('-',1)[-1] in ('AW','AX') and bool(segmented) and not violations,
            max_allocate_ms=max((e.get('storage_allocate_ms',0) for e in captures),default=None),
            max_copy_enqueue_ms=max((e.get('copy_enqueue_ms',0) for e in captures),default=None),
            max_capture_ms=max((e.get('capture_ms',0) for e in captures),default=None),
            scope='Capture logs report range/part counts, not exact range endpoints. Exact KV/scale reconstruction must also pass both owner GPU tests and actual restore ACKs. Event presence and allocation time alone do not prove continuity or DMA completion. Compare full call callbacks, source advances, terminal gaps, action duration, capture/decoder/model phases with run, generation, source frame and log occurrence.')
    (review/'segmented-host-proof.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
