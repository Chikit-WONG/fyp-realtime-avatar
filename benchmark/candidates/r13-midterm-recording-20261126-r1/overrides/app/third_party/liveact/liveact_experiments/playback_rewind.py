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


def host_snapshot_ranges(ranges, frame_len, segment_latents):
    """Partition host snapshots only; cover the identical mutation union."""
    if (isinstance(segment_latents, bool) or not isinstance(segment_latents, int)
            or segment_latents < 0):
        raise ValueError('invalid host segment latent count')
    if not segment_latents:
        return tuple(ranges)
    if isinstance(frame_len, bool) or not isinstance(frame_len, int) or frame_len <= 0:
        raise ValueError('invalid host segment frame length')
    width = frame_len * segment_latents
    pieces = []
    for start, end in ranges:
        if start < 0 or end < start:
            raise ValueError('invalid host snapshot range')
        for first in range(start, end, width):
            pieces.append((first, min(first + width, end)))
    return tuple(pieces)


def merge_ranges(ranges):
    out = []
    for left, right in sorted(ranges):
        if out and left <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], right))
        else:
            out.append((left, right))
    return out


def uncovered_ranges(start, end, covered):
    out = []
    cursor = start
    for left, right in covered:
        if right <= cursor:
            continue
        if left >= end:
            break
        if left > cursor:
            out.append((cursor, min(left, end)))
        cursor = max(cursor, right)
        if cursor >= end:
            break
    if cursor < end:
        out.append((cursor, end))
    return out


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


def device_storage_allowed(size, resident, free, *, cap=16 * 1024**3, headroom=10 * 1024**3):
    """Keep exact history on its owner GPU only within both explicit bounds."""
    if min(size, resident, free, cap, headroom) < 0:
        raise ValueError('negative journal memory estimate')
    return resident + size <= cap and free - size >= headroom


class UndoJournal:
    """Keep a contiguous suffix; missing history must fail before any writes."""
    def __init__(self, *, max_entries=8, max_bytes=24 * 1024**3, host=True, device_cap=16 * 1024**3, device_headroom=10 * 1024**3, history_frames=None, host_pool_bytes=0, host_segment_latents=0):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError('journal limits must be positive')
        if history_frames is not None and (isinstance(history_frames, bool) or not isinstance(history_frames, int) or history_frames <= 0):
            raise ValueError('history frame horizon must be a positive integer')
        if isinstance(host_pool_bytes,bool) or not isinstance(host_pool_bytes,int) or host_pool_bytes<0:
            raise ValueError('invalid host pool byte limit')
        if (isinstance(host_segment_latents, bool) or not isinstance(host_segment_latents, int)
                or host_segment_latents < 0):
            raise ValueError('invalid host segment latent count')
        self.host_segment_latents = host_segment_latents
        self.host_pool_cap=min(host_pool_bytes,max_bytes)
        self.host_pool=[]
        self.host_pool_bytes=0
        self._prepare_host = False
        self._host_reserve = None
        self.history_frames = history_frames
        self.evictions = {'entries': 0, 'bytes': 0, 'horizon': 0}
        self.max_entries, self.max_bytes, self.host = max_entries, max_bytes, host
        if min(device_cap, device_headroom) < 0:
            raise ValueError('negative device journal limit')
        self.device_cap, self.device_headroom = device_cap, device_headroom
        self.device_capture_count = 0
        self.host_fallback_count = 0
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()

    def prepare_host_buffers(self, cache, frame_len):
        from .journal_reserve import HostReserve
        with self.lock:
            self._prepare_host = True
            if self._host_reserve is None or self._host_reserve.frame_len != frame_len:
                if self._host_reserve is not None:
                    self._host_reserve.cancelled = True
                self._host_reserve = HostReserve(self, cache, frame_len, TENSORS)
            self._host_reserve.schedule()

    def boundaries(self):
        with self.lock:
            return tuple((e.stage, e.first_frame) for e in self.entries.values())

    def _trim_host_pool(self, keep_bytes):
        while self.host_pool and self.host_pool_bytes>max(0,keep_bytes):
            saved=self.host_pool.pop(0)
            self.host_pool_bytes-=saved.numel()*saved.element_size()

    def _recycle_entry(self, entry):
        # No allocation is reusable until its owning stream completed capture.
        entry.wait()
        if not self.host_pool_cap:
            return
        for parts in entry.values.values():
            for saved in parts:
                size=saved.numel()*saved.element_size()
                if saved.is_cuda or size>self.host_pool_cap:
                    continue
                self._trim_host_pool(min(self.host_pool_cap-size,self.max_bytes-self.bytes-size))
                if self.host_pool_bytes+size<=min(self.host_pool_cap,self.max_bytes-self.bytes):
                    self.host_pool.append(saved)
                    self.host_pool_bytes+=size

    def _host_snapshot_storage(self, source):
        import torch
        for i,saved in enumerate(self.host_pool):
            if saved.shape==source.shape and saved.dtype==source.dtype and (not source.is_cuda or saved.is_pinned()):
                self.host_pool.pop(i)
                self.host_pool_bytes-=saved.numel()*saved.element_size()
                return saved,True
        return torch.empty_like(source,device='cpu',pin_memory=source.is_cuda),False

    def clear(self):
        with self.lock:
            if self._host_reserve is not None:
                self._host_reserve.cancelled = True
                self._host_reserve = None
            for entry in self.entries.values():
                entry.wait()
            self.entries.clear()
            self.bytes = 0
            self._trim_host_pool(0)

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
            # Preserve the same source-time history when stage sizes vary.
            # Byte and entry ceilings remain hard bounds; they may shorten it.
            source_end = int(stage.output_frames.end) if self.history_frames is not None else None
            if source_end is not None and source_end <= int(stage.output_frames.start):
                raise ValueError('invalid source frame interval')
            while self.entries:
                keys = tuple(self.entries)
                reason = ('entries' if len(keys) >= self.max_entries else
                          'bytes' if self.bytes + size > self.max_bytes else
                          'horizon' if self.history_frames is not None and len(keys) > 1
                          and self.entries[keys[1]].first_frame <= source_end - self.history_frames else None)
                if reason is None:
                    break
                self.evictions[reason] += 1
                _, old = self.entries.popitem(last=False)
                old.wait()
                self.bytes -= old.bytes
                self._recycle_entry(old)
                del old
            tensors = [t for layer in cache.values() for name in TENSORS
                       if (t := layer.get(name)) is not None]
            devices = {t.device for t in tensors if t.is_cuda}
            if devices and (len(devices) != 1 or any(not t.is_cuda for t in tensors)):
                raise ValueError('journal requires one owning CUDA device')
            resident = sum(t.numel() * t.element_size() for e in self.entries.values()
                           for parts in e.values.values() for t in parts if t.is_cuda)
            free = torch.cuda.mem_get_info(next(iter(devices)))[0] if devices else 0
            use_device = bool(devices and not self.host and device_storage_allowed(
                size, resident, free, cap=self.device_cap, headroom=self.device_headroom))
            original_ranges = ranges
            if not use_device:
                ranges = host_snapshot_ranges(ranges, frame_len, self.host_segment_latents)
            # Retained history plus unused pool obeys the original byte ceiling.
            self._trim_host_pool(self.max_bytes-self.bytes-size)
            values, controls, device = {}, {}, None
            reused_bytes=new_host_bytes=0
            allocate_ms=copy_enqueue_ms=0.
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
                        if not use_device and (tensor.is_cuda or self.host_pool_cap):
                            stamp=time.perf_counter()
                            saved,reused=self._host_snapshot_storage(source)
                            allocate_ms+=(time.perf_counter()-stamp)*1000
                            count=saved.numel()*saved.element_size()
                            reused_bytes+=count if reused else 0
                            new_host_bytes+=0 if reused else count
                            stamp=time.perf_counter()
                            saved.copy_(source,non_blocking=tensor.is_cuda)
                            copy_enqueue_ms+=(time.perf_counter()-stamp)*1000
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
            if devices:
                self.device_capture_count += int(use_device)
                self.host_fallback_count += int(not self.host and not use_device)
            self.last_capture_stats = dict(size=size, device_stored=use_device,
                device_resident_before=resident, driver_free_before=free,
                device_cap=self.device_cap, device_headroom=self.device_headroom,
                device_capture_count=self.device_capture_count,
                host_fallback_count=self.host_fallback_count,
                history_frames=self.history_frames, history_entries=len(self.entries),
                history_source_span=(source_end-next(iter(self.entries.values())).first_frame
                                     if source_end is not None else None),
                history_evictions=dict(self.evictions),
                host_pool_bytes=self.host_pool_bytes,host_pool_cap=self.host_pool_cap,
                pool_reused_bytes=reused_bytes,new_host_bytes=new_host_bytes,
                host_segment_latents=self.host_segment_latents,
                snapshot_ranges=len(ranges),original_ranges=len(original_ranges),
                snapshot_parts=sum(len(parts) for parts in values.values()),
                owner_device=str(device),history_bytes=self.bytes,
                combined_bytes=self.bytes+self.host_pool_bytes,combined_cap=self.max_bytes,
                storage_allocate_ms=allocate_ms,copy_enqueue_ms=copy_enqueue_ms)
            if new_host_bytes or reused_bytes:
                import json
                print('[FypJournalCapture] '+json.dumps(dict(stage=stage.index,
                    first_frame=int(stage.output_frames.start),capture_ms=self.last_capture_ms,
                    **self.last_capture_stats)),flush=True)
            if self._prepare_host:
                self.prepare_host_buffers(cache, frame_len)
                self.last_capture_stats["prepared_host_bytes_total"] = self._host_reserve.allocated
            return True

    def restore(self, cache, stage_index):
        """Undo all later writes in reverse order, preserving tensor addresses."""
        import torch
        with self.lock:
            keys = list(self.entries)
            if stage_index not in self.entries:
                if self.history_frames is not None:
                    import json
                    print('[FypFrameHistory] '+json.dumps(dict(event='missing_restore',
                        stage=stage_index,boundaries=self.boundaries(),history_frames=self.history_frames,
                        bytes=self.bytes,evictions=self.evictions)),flush=True)
                raise ValueError('rewind history is no longer resident')
            suffix = keys[keys.index(stage_index):]
            if suffix != list(range(stage_index, suffix[-1] + 1)):
                raise ValueError('rewind journal has a gap')
            target = self.entries[stage_index]
            # Validate the whole transaction before mutating either data/scales.
            for index in suffix:
                e = self.entries[index]
                expected_tensors = {(key, name) for key, layer in cache.items()
                                    for name in TENSORS if layer.get(name) is not None}
                if set(e.values) != expected_tensors or set(e.controls) != set(cache):
                    raise ValueError('cache layout changed since capture')
                for (key, name), parts in e.values.items():
                    tensor = cache[key].get(name)
                    if tensor is None or len(parts) != len(e.ranges):
                        raise ValueError('cache layout changed since capture')
                    for (start, end), saved in zip(e.ranges, parts):
                        if tensor[:, start:end].shape != saved.shape or tensor.dtype != saved.dtype:
                            raise ValueError('cache shape or dtype changed since capture')
            # Earlier snapshots win where later writes overlap. Copy each
            # destination interval once, rather than repeatedly overwriting it.
            plan = []
            covered = []
            legacy_bytes = 0
            for index in suffix:
                e = self.entries[index]
                e.wait()  # Complete pinned-host capture before any H2D read.
                for part_index, (start, end) in enumerate(e.ranges):
                    chunks = uncovered_ranges(start, end, covered)
                    for (key, name), parts in e.values.items():
                        saved = parts[part_index]
                        legacy_bytes += saved.numel() * saved.element_size()
                        for left, right in chunks:
                            plan.append((key, name, left, right,
                                         saved[:, left-start:right-start]))
                    covered = merge_ranges(covered + [(start, end)])
            copied_bytes = 0
            device_read_bytes = 0
            host_read_bytes = 0
            devices = set()
            with torch.no_grad():
                for key, name, start, end, saved in plan:
                    tensor = cache[key][name]
                    tensor[:, start:end].copy_(saved, non_blocking=tensor.is_cuda)
                    count = saved.numel() * saved.element_size()
                    copied_bytes += count
                    if saved.is_cuda: device_read_bytes += count
                    else: host_read_bytes += count
                    if tensor.is_cuda:
                        devices.add(tensor.device)
                # The owner thread must not publish an ack, free the pinned
                # snapshots, or run another forward until all copies complete.
                for device in devices:
                    torch.cuda.current_stream(device).synchronize()
                self.last_restore_stats = dict(legacy_bytes=legacy_bytes,
                                               copied_bytes=copied_bytes,
                                               copy_segments=len(plan), device_read_bytes=device_read_bytes,
                                               host_read_bytes=host_read_bytes,
                                               last_capture=getattr(self,'last_capture_stats',None))
                if not self.host:
                    import json
                    print("[FypResidentUndo] "+json.dumps(self.last_restore_stats),flush=True)
                for key, values in target.controls.items():
                    for name, value in values.items():
                        if value is _MISSING:
                            cache[key].pop(name, None)
                        else:
                            cache[key][name] = copy.deepcopy(value)
            for index in suffix:
                removed=self.entries.pop(index)
                self.bytes-=removed.bytes
                self._recycle_entry(removed)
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

    def offer(self, minimum, preferred, *, allow_inflight=False, allow_gesture_history=False, owned_action=None):
        import secrets
        import time
        owned_action = owned_action_descriptor(owned_action)
        if owned_action is not None and not allow_gesture_history: raise ValueError('owned action requires history')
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
            if getattr(self.main, 'history_frames', None) is not None:
                import json
                print('[FypFrameHistory] '+json.dumps(dict(event='offer',minimum=minimum,
                    preferred=preferred,common=sorted(common.items()),
                    main=list(self.main.boundaries()),
                    producer=sorted(other.items()) if self.producer is not None else None,
                    history_frames=self.main.history_frames,bytes=self.main.bytes,
                    evictions=self.main.evictions)),flush=True)
            candidates = [(f, s) for s, f in common.items() if f >= preferred]
            # A request must reduce generation lead, not point at a future stage.
            if not candidates:
                raise ValueError('no resident future playback boundary')
            first, stage = min(candidates)
            if stage == max(common) and not allow_inflight:
                raise ValueError('rewind would not remove a completed stage')
            entry = self.main.entries[stage]
            if not entry.metadata.get('eligible', False) and not (allow_gesture_history and gesture_checkpoint(entry.metadata)):
                raise ValueError('finite action or scene transition owns boundary')
            token = secrets.token_hex(16)
            self.reservation = (token, stage, first, self.generation, time.monotonic() + 1.)
            self.reservation_gesture_history = bool(allow_gesture_history)
            self.reservation_owned_action = owned_action
            return dict(token=token, first_frame=first, stage=stage, generation=self.generation + 1, opening_supported=True,
                        gesture_history_supported=bool(allow_gesture_history),
                        gesture_history_used=not entry.metadata.get("eligible", False),
                        oldest_common_frame=min(common.values()), common_count=len(common),
                        journal_bytes=getattr(self.main, "bytes", None), owned_action=owned_action)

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
               idle_boundary=False, idle_wait_index=None, interrupt_restart=False, gesture_history=False, owned_action=None):
        if mode not in ("interrupt", "opening"):
            raise ValueError("invalid playback rewind mode")
        if idle_boundary and (mode != 'interrupt' or head_only or idle_wait_index is None):
            raise ValueError('invalid idle interrupt mode')
        if interrupt_restart and (mode != 'interrupt' or head_only or idle_boundary):
            raise ValueError('invalid interrupt restart mode')
        owned_action = owned_action_descriptor(owned_action)
        if owned_action is not None and not gesture_history: raise ValueError('owned action requires history')
        if gesture_history and not interrupt_restart:
            raise ValueError('gesture history requires an interrupt restart')
        with self.lock:
            r = self.validate(token, floor)
            if bool(gesture_history) != bool(getattr(self, 'reservation_gesture_history', False)):
                raise ValueError('gesture history differs from reserved capability')
            if owned_action != getattr(self,'reservation_owned_action',None): raise ValueError('owned action differs from reservation')
            job = Request(token, r[1], r[2], r[3]+1, threading.Event())
            job.owned_action = owned_action
            job.prompt = prompt
            job.mode = mode
            job.head_only = bool(head_only)
            job.idle_boundary = bool(idle_boundary)
            job.idle_wait_index = idle_wait_index
            job.interrupt_restart = bool(interrupt_restart)
            job.gesture_history = bool(gesture_history)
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
    return UndoJournal(max_entries=32, history_frames=128, host_pool_bytes=8*1024**3, host_segment_latents=2,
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


def gesture_checkpoint(metadata):
    hold = metadata.get('prompt_hold')
    return bool(metadata.get('gesture_history') and hold is not None
                and not hold.lock and not getattr(hold, 'identity', '')
                and not getattr(hold, 'reference', ''))


def journal_admission(hold, anchor, allow_gesture_history=False):
    ordinary = hold.stages_left is None and not hold.pending and not hold.lock
    historical = bool(allow_gesture_history and not hold.lock
                      and not getattr(hold, 'identity', '') and not getattr(hold, 'reference', ''))
    return bool(anchor is None and (ordinary or historical)), ordinary


def owned_action_descriptor(value):
    """Explicitly bind a finite reply command to one new release owner."""
    if value is None: return None
    if not isinstance(value, dict) or type(value.get('version')) is not int:
        raise ValueError('invalid owned action descriptor')
    keys = {'version', 'command_id', 'release_id'}
    if value['version'] == 2:
        keys.add('chin_side')
        if value.get('chin_side') not in ('right', 'left'):
            raise ValueError('invalid owned chin side')
    elif value['version'] != 1:
        raise ValueError('invalid owned action version')
    if set(value) != keys:
        raise ValueError('invalid owned action descriptor')
    old, new = value['command_id'], value['release_id']
    if any(not isinstance(x,str) or not x.isascii() or not x.isdecimal() or len(x)>24 for x in (old,new)) or int(new)<=int(old):
        raise ValueError('invalid owned action command ids')
    return dict(value)


def owned_action_file(directory, descriptor):
    """A queued newer prompt cannot be overwritten by a rewind."""
    import json
    from pathlib import Path
    d=owned_action_descriptor(descriptor)
    if d is None: return None
    spec=json.loads((Path(directory)/'stream_prompt.txt').read_text(encoding='utf8'))
    if not isinstance(spec,dict) or str(spec.get('command_id',''))!=d['command_id']:
        raise ValueError('owned action prompt file changed')
    if d['version'] == 2 and spec.get('chin_side') != d['chin_side']:
        raise ValueError('owned chin side changed in prompt file')
    if spec.get('lock') or spec.get('reference','generated')!='generated' or spec.get('identity','native')!='native':
        raise ValueError('scene command cannot transfer to gesture release')
    if not spec.get('after') or (not spec.get('phases') and spec.get('stages') is None):
        raise ValueError('owned action is not a bounded plan')
    return spec


def owned_release_plan(current, metadata, descriptor, listening):
    """Validate both current owner and historical pose before any GPU write."""
    d=owned_action_descriptor(descriptor)
    if d is None: return None
    if str(current.command_id)!=d['command_id'] or current.lock or current.identity or current.reference:
        raise ValueError('current finite owner changed or belongs to scene')
    saved=metadata.get('prompt_hold')
    if saved is None or saved.lock or saved.identity or saved.reference:
        raise ValueError('historical scene cannot become gesture release')
    if not isinstance(listening,str) or not listening.strip() or len(listening)>4096:
        raise ValueError('invalid release terminal prompt')
    quiet=bool(metadata.get('eligible')) or bool(saved.pending and saved.skip_left>0)
    if d['version'] == 2 and (getattr(current, 'chin_side', None) != d['chin_side']
            or (not quiet and getattr(saved, 'chin_side', None) != d['chin_side'])):
        raise ValueError('historical chin side does not match current owner')
    if not quiet and str(saved.command_id)!=d['command_id']:
        raise ValueError('historical action has a different owner')
    if quiet:
        prompt=listening
    elif saved.phases:
        phase=saved.phases[-1]
        if type(phase.get('stages')) is not int or not 1<=phase['stages']<=2:
            raise ValueError('release phase exceeds bounded handoff')
        prompt=phase['prompt']
    elif saved.phase_index>0 and saved.after and saved.stages_left is not None:
        prompt=saved.current
    else:
        raise ValueError('no explicit historical release phase')
    prompt=prompt+' Continue smoothly from the current visible hand position. Lips stay closed while listening.'
    if not prompt.strip() or len(prompt)>4096: raise ValueError('release prompt too long')
    descent = dict(prompt=prompt, stages=2)
    # A cut before a gesture or during its descent never lifts the hand again.
    # Current may be ahead of the viewer and already generating the descent.
    # The validated source snapshot determines which pose was visible at the cut.
    if (d['version'] == 2 and not quiet and not saved.pending and saved.phases
            and saved.phase_index == 0 and not saved.terminal):
        side = d['chin_side']
        other = 'left' if side == 'right' else 'right'
        hold = (f"The same {side} fingertips stay at their existing contact point beneath the chin. "
                f"The {other} hand remains in its original resting position. "
                "The lips meet gently, jaw quiet. Natural blinking. Same person, clothes, framing and light.")
        # Finite fallback is autonomous even if the session/observer disappears.
        return dict(prompt=hold, stages=12, phases=[dict(prompt=hold, stages=12), descent],
                    after=listening, skip=0, command_id=d['release_id'], chin_side=side, hold_for_instruction=True)
    return dict(prompt=prompt, stages=2, phases=[descent], after=listening, skip=0, command_id=d['release_id'])


FYP_CADENCE_BURST = (2, 2)

def replenish_supported_cadence(plan, stage_index):
    """Replenish only an empty, unmaterialized native burst queue.

    Never rewrite a prefetched stage or a pending turn/restore burst. The
    existing1,2,4 base, full-phase warmup and exact GPU/owner fences remain.
    """
    from liveact_experiments.flex_plan import RuntimeFlexChunkPlan
    if not isinstance(plan, RuntimeFlexChunkPlan):
        return False
    if type(stage_index) is not int or stage_index < 0:
        raise ValueError('invalid cadence stage')
    if tuple(plan.base.schedule) != (1, 2, 4):
        raise ValueError('cadence requires the existing fully warmed1,2,4 base')
    if stage_index < len(plan.base.initialization_latents) or stage_index < len(plan._counts):
        return False
    if plan._burst:
        return False
    plan.request_burst(FYP_CADENCE_BURST)
    return True


from dataclasses import dataclass


@dataclass(frozen=True)
class FrameBudget:
    key: tuple
    kind: str
    unit_frames: int
    requested_frames: int
    emitted_frames: int
    remaining_frames: int
    overshoot_frames: int


def _key(hold, kind):
    return (kind, hold.command_id, hold.phase_index, hold.current,
            hold.pending, hold.lock, hold.identity, hold.reference, hold.settling)


def preview_frame_budget(hold, frame_count, command=None, *, anchor_ready=None):
    """Return an independent snapshot for exactly one reserved chunk.

    Repeated preview does not consume the live clock. The immutable budget is
    copied by the existing rollback snapshot. No allocation or model code runs.
    """
    if type(frame_count) is not int or frame_count not in (1, 4, 8, 16):
        raise ValueError('frame budget requires an actual supported output chunk')
    if isinstance(command, dict) and 'finish_held' in command:
        owner = command['finish_held']
        if owner != hold.command_id or owner != command.get('command_id'):
            raise ValueError('held release has a stale command owner')
        if not hold.terminal and hold.phase_index == 0 and hold.phases and not hold.pending:
            # Reserve the original descent on the next unreserved chunk. Previews
            # never mutate the live prompt counter or change an encoded first step.
            from copy import copy
            hold = copy(hold)
            hold.stages_left = 0
        command = None
    selected, event = hold.preview(command, anchor_ready=anchor_ready)
    if event == 'skip':
        kind, unit, counter = 'skip', 8, 'skip_left'
    elif event in ('hold', 'apply', 'phase', 'settle') and selected.stages_left is not None:
        kind, unit, counter = 'phase', 16, 'stages_left'
    else:
        selected._fyp_frame_budget = None
        selected._fyp_frame_admission = frame_count
        return selected, event
    key = _key(selected, kind)
    old = getattr(hold, '_fyp_frame_budget', None)
    reuse = command is None and isinstance(old, FrameBudget) and old.key == key and old.remaining_frames > 0
    if reuse:
        if getattr(hold, counter) != (old.remaining_frames + unit - 1) // unit:
            raise ValueError('frame clock and prompt counter disagree')
        requested, emitted, before = old.requested_frames, old.emitted_frames, old.remaining_frames
    else:
        n = getattr(selected, counter)
        if type(n) is not int or n < 0:
            raise ValueError('invalid finite prompt counter')
        requested, emitted, before = (n + 1) * unit, 0, (n + 1) * unit
    after = max(0, before - frame_count)
    setattr(selected, counter, (after + unit - 1) // unit)
    selected._fyp_frame_budget = FrameBudget(key, kind, unit, requested,
        emitted + frame_count, after, max(0, frame_count - before))
    selected._fyp_frame_admission = frame_count
    return selected, event


def assert_reserved_frames(selected, actual_frames):
    """Fail before adoption if the prefetched context used another chunk size."""
    if type(actual_frames) is not int or getattr(selected, '_fyp_frame_admission', None) != actual_frames:
        raise ValueError('prompt frame reservation does not match prefetched stage')


def required_stream_audio_frame(plan, stage_index, frame_num_init, stage1_frames):
    """Exact original conditioning window, shared by preview and generation."""
    from liveact_experiments.runtime import audio_window_start
    stage = plan.stage(stage_index)
    required = frame_num_init
    if stage.cache_write_latents.end < plan.cache_capacity_latents:
        required = min(frame_num_init, stage.cache_write_latents.end * plan.temporal_stride - 1 + 6)
    elif stage_index == 1 and plan.stage(0).frame_count == 1:
        required = stage1_frames
    return audio_window_start(plan, stage_index) + required


def interrupt_prime_preview(saved_plan, stage_index, first_frame, fps, frame_num_init, stage1_frames, sr):
    """Prime only the negotiated eight-frame restart's exact silence window.

    Called before either GPU mutates. A detached preview cannot consume a
    burst, change a saved plan, advance an audio prefix, or grow per poll.
    """
    import math
    if (type(stage_index) is not int or stage_index < 3 or type(first_frame) is not int
            or first_frame < 0 or type(sr) is not int or sr <= 0
            or not isinstance(fps,(int,float)) or isinstance(fps,bool)
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError('invalid interrupt prime geometry')
    plan = restore_opening_plan(saved_plan, stage_index)
    stage = plan.stage(stage_index)
    if stage.output_frames.start != first_frame or stage.frame_count != 8:
        raise ValueError('interrupt prime boundary or restart shape mismatch')
    required_frame = required_stream_audio_frame(plan,stage_index,frame_num_init,stage1_frames)
    # This path is only the warmed eight-frame restart with native six-frame
    # conditioning context; never pre-fill arbitrary future utterances.
    if not first_frame < required_frame <= first_frame + 24:
        raise ValueError('interrupt prime exceeds bounded conditioning window')
    keep_samples = round(first_frame / fps * sr)
    total_samples = math.ceil(required_frame / fps * sr - 1e-7)
    if total_samples <= keep_samples:
        raise ValueError('interrupt prime has no future samples')
    return dict(version=1,first_frame=first_frame,end_frame=stage.output_frames.end,
        required_frame=required_frame,required_audio_sec=required_frame/fps,
        keep_samples=keep_samples,total_samples=total_samples,
        appended_samples=total_samples-keep_samples,sample_rate=sr)
