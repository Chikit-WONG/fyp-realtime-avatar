"""Prepare storage for the next compression without copying live model state."""
from collections import Counter
from contextlib import nullcontext
from math import prod
from threading import Thread
import time


def storage_key(tensor):
    return (tuple(tensor.shape), tensor.dtype, tensor.is_pinned())


class HostReserve:
    def __init__(self, journal, cache, frame_len, tensor_names):
        self.journal = journal
        self.frame_len = frame_len
        self.thread = None
        self.cancelled = False
        self.error = None
        self.allocated = 0
        self.device = None
        self.wanted = Counter()
        self.sizes = {}
        segment = journal.host_segment_latents
        if not journal.host_pool_cap or not segment:
            return
        for layer in cache.values():
            for name in tensor_names:
                tensor = layer.get(name)
                if tensor is None or tensor.shape[1] < frame_len:
                    continue
                if self.device is None:
                    self.device = tensor.device
                if tensor.device != self.device:
                    raise ValueError("host reserve spans cache owners")
                # Stage 41 compressed seven latents. Longer snapshots still use
                # normal exact allocation. Keep one short part for an odd range.
                span = min(7, tensor.shape[1] // frame_len)
                full, short = divmod(span, segment)
                for n, count in ((segment, full), (short, int(short > 0))):
                    if not count:
                        continue
                    shape = (tensor.shape[0], n * frame_len, *tensor.shape[2:])
                    key = (shape, tensor.dtype, tensor.is_cuda)
                    self.wanted[key] += count
                    self.sizes[key] = prod(shape) * tensor.element_size()

    def schedule(self):
        """Caller owns the journal lock. There is one allocator per owner."""
        if self.cancelled or self.error or self.thread or not self.wanted:
            return
        j = self.journal
        available = min(j.host_pool_cap, j.max_bytes - j.bytes) - j.host_pool_bytes
        if available < min(self.sizes.values()):
            return
        present = Counter(map(storage_key, j.host_pool))
        missing = self.wanted - present
        if not missing:
            return
        self.thread = Thread(target=self._refill, args=(missing,),
                             name="rewind-host-reserve", daemon=True)
        self.thread.start()

    def _refill(self, missing):
        import torch
        j = self.journal
        try:
            context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
            with context:
                for key, count in missing.items():
                    shape, dtype, pinned = key
                    size = self.sizes[key]
                    for _ in range(count):
                        # Recheck after any intervening capture or eviction. Lock
                        # only one allocation at a time. Never claim a live entry.
                        with j.lock:
                            if self.cancelled:
                                return
                            if (j.host_pool_bytes + size > j.host_pool_cap
                                    or j.bytes + j.host_pool_bytes + size > j.max_bytes
                                    or sum(storage_key(t) == key for t in j.host_pool) >= self.wanted[key]):
                                break
                            j.host_pool.append(torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pinned))
                            j.host_pool_bytes += size
                            self.allocated += size
                        time.sleep(0)
        except (RuntimeError, MemoryError) as exc:
            self.error = str(exc)
            print(f"[FypHostReserve] ordinary allocation remains available: {exc}", flush=True)
        finally:
            with j.lock:
                self.thread = None
