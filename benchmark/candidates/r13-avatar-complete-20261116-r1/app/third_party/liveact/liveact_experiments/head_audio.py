"""Replace unfunded head PCM while keeping its exact audio-independent step0."""
import json
import time

from .events import pack_frame
from .listen_state import pcm_wait_state


def apply(job, controller, api, run_id, stage_index, stage, prompt, producer,
          decode_futures, pcm_path, sample_rate, fps, *, finite=False):
    started = time.perf_counter()
    mutated = False
    try:
        if (not getattr(job, 'head_only', False) or job.mode != 'opening' or finite
                or job.stage != stage_index or job.first_frame != stage.output_frames.start
                or job.prompt != prompt):
            raise ValueError('head conditions changed')
        state = pcm_wait_state(stage_index, producer, decode_futures,
                               getattr(api, '_last_frame_future', None))
        if not state['producer_ready'] or not state['decoder_idle']:
            raise ValueError('head is still computing')
        offered = getattr(controller, 'head_wait', None)
        if (offered is None or offered['generation'] != controller.generation
                or job.generation != controller.generation+1
                or time.monotonic()-offered['observed'] > .3):
            raise ValueError('head proof expired')
        cut = job.first_frame / fps
        keep = round(cut * sample_rate)*2
        with api._stream_audio_lock:
            with open(pcm_path, 'r+b') as pcm:
                have = pcm.seek(0, 2)
                if have < keep or have >= round(offered['required_audio_sec']*sample_rate)*2:
                    raise ValueError('head audio already funded or prefix unavailable')
                pcm.truncate(keep)
                mutated = True
            api._stream_rewind_bytes[run_id] = keep
            api._stream_consumed_until[run_id] = cut
            api._stream_kv_anchor.pop(run_id, None)
        controller.generation = job.generation
        controller.head_wait = None
        marker = json.dumps(dict(token=job.token,generation=job.generation,
                                 first_frame=job.first_frame,mode='opening')).encode()
        api.runs.require(run_id).frames.push([pack_frame(0xFFFFFFFE,round(cut*1000),0,0,marker)])
        result = dict(accepted=True,mode='opening',head_only=True,generation=job.generation,
                      first_frame=job.first_frame,keep_seconds=cut,total_audio_seconds=cut,
                      restore_ms=(time.perf_counter()-started)*1000)
        controller.complete(job,result=result)
        return True
    except Exception as exc:
        controller.complete(job,result={'fatal':mutated},error=str(exc))
        if mutated:
            raise RuntimeError('partial head audio replacement') from exc
        return False
