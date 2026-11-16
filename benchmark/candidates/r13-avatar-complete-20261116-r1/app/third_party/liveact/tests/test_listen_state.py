from concurrent.futures import Future
import threading
from types import SimpleNamespace

from liveact_experiments.listen_state import pcm_wait_state


def producer(**extra):
    return SimpleNamespace(result_lock=threading.Condition(), results={7: object()}, error=None, **extra)


def test_proof_requires_synchronized_result_and_completed_decoder():
    p = producer()
    f = Future()
    assert not pcm_wait_state(7, p, [f])['decoder_idle']
    f.set_result(None)
    assert pcm_wait_state(7, p, [f]) == dict(
        idle_proof=1, main_waiting_pcm=True, producer_ready=True, decoder_idle=True,
        decoder_pending=False)
    assert not pcm_wait_state(8, p, [f])['producer_ready']
    p.error = RuntimeError('producer failed')
    assert not pcm_wait_state(7, p, [f])['producer_ready']


def test_missing_producer_and_bad_decode_cannot_prove_idle():
    assert not pcm_wait_state(7, None, [])['producer_ready']
    cancelled = Future()
    cancelled.cancel()
    assert not pcm_wait_state(7, producer(), [cancelled])['decoder_idle']
    failed = Future()
    failed.set_exception(RuntimeError('decoder failed'))
    assert not pcm_wait_state(7, producer(), [failed])['decoder_idle']


def test_completed_decode_with_queued_jpegs_is_still_busy():
    jpeg = Future()
    assert not pcm_wait_state(7, producer(), [], jpeg)['decoder_idle']
    jpeg.set_result(None)
    assert pcm_wait_state(7, producer(), [], jpeg)['decoder_idle']


def test_pending_decode_is_distinct_from_failed_or_cancelled_work():
    pending, failed, cancelled = Future(), Future(), Future()
    failed.set_exception(RuntimeError('failed'))
    cancelled.cancel()
    assert pcm_wait_state(7, producer(), [pending])['decoder_pending']
    assert pcm_wait_state(7, producer(), [], pending)['decoder_pending']
    for broken in [failed,cancelled]:
        assert not pcm_wait_state(7, producer(), [broken,pending])['decoder_pending']
        assert not pcm_wait_state(7, producer(), [pending],broken)['decoder_pending']
    completed = Future()
    completed.set_result(None)
    assert not pcm_wait_state(7, producer(), [failed,completed])['decoder_idle']
