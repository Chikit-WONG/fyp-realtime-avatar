"""Exact in-place KV suffix rewind with a bounded pre-write undo journal.

Unchanged prefix/reference KV is never copied. Only ranges overwritten by a
stage (including compression destinations) are retained. FP8 scales travel
with their K/V. The owning GPU thread must serialize capture/forward/restore.
"""
from collections import OrderedDict
from dataclasses import dataclass
import copy
import threading

TENSORS = ('k', 'v', 'k_scale', 'v_scale')
CONTROLS = ('valid_tokens', 'write_start', 'write_end', 'active_range_fp8',
            'compress_source_tokens')
_MISSING = object()


def dirty_ranges(stage, frame_len):
    write = stage.cache_write_tokens(frame_len)
    ranges = [(write.start, write.end)]
    if stage.compress_before:
        # Same destinations as compact_kv_memory / active FP8 quantization.
        ranges.append((2 * frame_len,
                       (int(stage.cache_valid_before_latents) - 8) * frame_len))
    merged = []
    for start, end in sorted(ranges):
        if start < 0 or end < start:
            raise ValueError('invalid KV mutation range')
        if start == end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


@dataclass
class Entry:
    stage: int
    first_frame: int
    ranges: tuple
    values: dict
    controls: dict
    metadata: object
    bytes: int
    event: object = None

    def wait(self):
        if self.event is not None:
            self.event.synchronize()


class UndoJournal:
    """Keep a contiguous suffix; missing history must fail before any writes."""
    def __init__(self, *, max_entries=8, max_bytes=24 * 1024**3, host=True):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError('journal limits must be positive')
        self.max_entries, self.max_bytes, self.host = max_entries, max_bytes, host
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()

    def boundaries(self):
        with self.lock:
            return tuple((e.stage, e.first_frame) for e in self.entries.values())

    def clear(self):
        with self.lock:
            for entry in self.entries.values():
                entry.wait()
            self.entries.clear()
            self.bytes = 0

    def capture(self, cache, stage, frame_len, metadata=None):
        import torch
        import time
        started = time.perf_counter()
        ranges = dirty_ranges(stage, frame_len)
        size = sum((end-start) * t[:, :1].numel() * t.element_size()
                   for layer in cache.values() for name in TENSORS
                   if (t := layer.get(name)) is not None for start, end in ranges)
        with self.lock:
            if size > self.max_bytes:
                self.clear()
                return False
            if stage.index in self.entries:
                raise RuntimeError('stage already journaled; restore or discard it first')
            while self.entries and (len(self.entries) >= self.max_entries
                                    or self.bytes + size > self.max_bytes):
                _, old = self.entries.popitem(last=False)
                old.wait()
                self.bytes -= old.bytes
                del old
            values, controls, device = {}, {}, None
            for key, layer in cache.items():
                controls[key] = {name: copy.deepcopy(layer.get(name, _MISSING))
                                 if name in layer else _MISSING for name in CONTROLS}
                for name in TENSORS:
                    tensor = layer.get(name)
                    if tensor is None:
                        continue
                    device = tensor.device
                    if any(end > tensor.shape[1] for _, end in ranges):
                        raise ValueError('mutation exceeds cache capacity')
                    parts = []
                    for start, end in ranges:
                        source = tensor[:, start:end]
                        if self.host and tensor.is_cuda:
                            saved = torch.empty_like(source, device='cpu', pin_memory=True)
                            saved.copy_(source, non_blocking=True)
                        else:
                            saved = source.clone()
                        parts.append(saved)
                    values[key, name] = parts
            event = None
            if device is not None and device.type == 'cuda':
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device))
            entry = Entry(stage.index, stage.output_frames.start, ranges, values,
                          controls, metadata, size, event)
            self.entries[stage.index] = entry
            self.bytes += size
            self.last_capture_ms = (time.perf_counter()-started)*1000
            return True

    def restore(self, cache, stage_index):
        """Undo all later writes in reverse order, preserving tensor addresses."""
        import torch
        with self.lock:
            keys = list(self.entries)
            if stage_index not in self.entries:
                raise ValueError('rewind history is no longer resident')
            suffix = keys[keys.index(stage_index):]
            if suffix != list(range(stage_index, suffix[-1] + 1)):
                raise ValueError('rewind journal has a gap')
            target = self.entries[stage_index]
            # Validate the whole transaction before mutating either data/scales.
            for index in suffix:
                e = self.entries[index]
                if set(e.controls) != set(cache):
                    raise ValueError('cache layout changed since capture')
                for (key, name), parts in e.values.items():
                    tensor = cache[key].get(name)
                    if tensor is None or len(parts) != len(e.ranges):
                        raise ValueError('cache layout changed since capture')
                    for (start, end), saved in zip(e.ranges, parts):
                        if tensor[:, start:end].shape != saved.shape or tensor.dtype != saved.dtype:
                            raise ValueError('cache shape or dtype changed since capture')
            with torch.no_grad():
                for index in reversed(suffix):
                    e = self.entries[index]
                    e.wait()
                    for (key, name), parts in e.values.items():
                        for (start, end), saved in zip(e.ranges, parts):
                            cache[key][name][:, start:end].copy_(saved, non_blocking=False)
                for key, values in target.controls.items():
                    for name, value in values.items():
                        if value is _MISSING:
                            cache[key].pop(name, None)
                        else:
                            cache[key][name] = copy.deepcopy(value)
            for index in suffix:
                self.bytes -= self.entries.pop(index).bytes
            return target.metadata


@dataclass
class Request:
    token: str
    stage: int
    first_frame: int
    generation: int
    done: object
    result: object = None
    error: str = ''


class Controller:
    """Reserve a common two-device boundary; apply only on the model thread."""
    def __init__(self, main, producer=None):
        self.main, self.producer = main, producer
        self.lock = threading.RLock()
        self.generation = 0
        self.reservation = None
        self.pending = None
        self.busy = False
        self.last_result = None

    def offer(self, minimum, preferred, *, allow_inflight=False):
        import secrets
        import time
        minimum, preferred = int(minimum), int(preferred)
        if minimum < 0 or preferred < minimum:
            raise ValueError('invalid playback floor')
        with self.lock, self.main.lock:
            if self.pending is not None or self.busy:
                raise ValueError('rewind already pending')
            common = dict(self.main.boundaries())
            if self.producer is not None:
                other = dict(self.producer.rewind_boundaries())
                common = {s: f for s, f in common.items() if other.get(s) == f}
            candidates = [(f, s) for s, f in common.items() if f >= preferred]
            # A request must reduce generation lead, not point at a future stage.
            if not candidates:
                raise ValueError('no resident future playback boundary')
            first, stage = min(candidates)
            if stage == max(common) and not allow_inflight:
                raise ValueError('rewind would not remove a completed stage')
            entry = self.main.entries[stage]
            if not entry.metadata.get('eligible', False):
                raise ValueError('finite action or scene transition owns boundary')
            token = secrets.token_hex(16)
            self.reservation = (token, stage, first, self.generation, time.monotonic() + 1.)
            return dict(token=token, first_frame=first, stage=stage, generation=self.generation + 1, opening_supported=True)

    def validate(self, token, floor):
        import time
        with self.lock:
            r = self.reservation
            if (r is None or r[0] != token or r[3] != self.generation
                    or time.monotonic() > r[4] or int(floor) >= r[2]
                    or self.pending is not None or self.busy):
                raise ValueError('stale rewind reservation or playback crossed boundary')
            if r[1] not in dict(self.main.boundaries()):
                raise ValueError('rewind history expired')
            if self.producer is not None and r[1] not in dict(self.producer.rewind_boundaries()):
                raise ValueError('producer rewind history expired')
            return r

    def commit(self, token, floor, prompt=None, mode="interrupt", head_only=False,
               idle_boundary=False, idle_wait_index=None, interrupt_restart=False):
        if mode not in ("interrupt", "opening"):
            raise ValueError("invalid playback rewind mode")
        if idle_boundary and (mode != 'interrupt' or head_only or idle_wait_index is None):
            raise ValueError('invalid idle interrupt mode')
        if interrupt_restart and (mode != 'interrupt' or head_only or idle_boundary):
            raise ValueError('invalid interrupt restart mode')
        with self.lock:
            r = self.validate(token, floor)
            job = Request(token, r[1], r[2], r[3]+1, threading.Event())
            job.prompt = prompt
            job.mode = mode
            job.head_only = bool(head_only)
            job.idle_boundary = bool(idle_boundary)
            job.idle_wait_index = idle_wait_index
            job.interrupt_restart = bool(interrupt_restart)
            self.pending = job
            self.reservation = None
            return job

    def take(self):
        with self.lock:
            job, self.pending = self.pending, None
            if job is not None:
                self.busy = True
            return job

    def complete(self, job, result=None, error=''):
        with self.lock:
            job.result, job.error = result, error
            if not error:
                self.generation = job.generation
            self.busy = False
            self.last_result = job
            job.done.set()


class StageCursor:
    def __init__(self, limit):
        self.next_index, self.limit = 0, limit
    def __iter__(self):
        return self
    def __next__(self):
        if self.next_index >= self.limit:
            raise StopIteration
        index = self.next_index
        self.next_index += 1
        return index
    def seek(self, index):
        if not 0 <= index < self.limit:
            raise ValueError('invalid stage rewind')
        self.next_index = index


def enabled():
    import os
    return os.getenv('LIVEACT_PLAYBACK_REWIND', '0').strip().lower() in ('1','true','yes','on')


def journal():
    import os
    return UndoJournal(max_entries=8,
        max_bytes=int(os.getenv('LIVEACT_PLAYBACK_REWIND_JOURNAL_MB','12288'))*1024**2,
        host=os.getenv('LIVEACT_PLAYBACK_REWIND_JOURNAL_HOST','1').strip().lower() not in ('0','false','no','off'))


def cache_view(caches, exclude=()):
    return {(step, layer): value for step, layers in caches.items() if step not in exclude
            for layer, value in layers.items()}


def restore_opening_plan(plan, stage):
    """Keep the committed prefix; choose a warmed two-latent first mouth."""
    import copy
    result = copy.deepcopy(plan)
    result._counts[:] = result._counts[:stage]
    result._burst.clear()
    result.request_burst((2, 4))
    return result
