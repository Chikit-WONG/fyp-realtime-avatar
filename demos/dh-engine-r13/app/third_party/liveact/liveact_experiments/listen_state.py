"""Read-only phase proof, sampled only by the main owner in its PCM wait."""
from concurrent.futures import CancelledError


def pcm_wait_state(index, producer, decode_futures, jpeg_future=None):
    producer_ready = False
    if producer is not None:
        # A result is published after CUDA synchronization and the CPU copy.
        # The PCM-waiting owner has submitted only this stage, never its next.
        with producer.result_lock:
            producer_ready = producer.error is None and index in producer.results
    # Decodes use one ordered executor. Its newest future covers all previous
    # GPU writes. JPEG publication has its own ordered executor.
    futures = list(decode_futures)
    if jpeg_future is not None:
        futures.append(jpeg_future)
    healthy, pending = True, False
    for future in futures:
        if not future.done():
            pending = True
            continue
        try:
            if future.cancelled() or future.exception() is not None:
                healthy = False
        except CancelledError:
            healthy = False
    decoder_idle = healthy and not pending
    return dict(idle_proof=1, main_waiting_pcm=True,
                producer_ready=producer_ready, decoder_idle=decoder_idle,
                decoder_pending=healthy and pending)
