"""Per-stage two-device pipeline for the audio-independent first diffusion step.

`step0_pipeline.StepZeroPrefetch` owns one whole uploaded-audio request: it
receives the complete plan up front and replays it.  A live run instead grows a
stage at a time, so this class submits one stage, lets the producer compute its
step 0 on the auxiliary device while the worker waits for that stage's audio,
and hands the prediction back before step 1.

The producer keeps its own KV ring.  It advances in the same stage order as the
main loop, so compression and write offsets stay aligned; nothing is rewound.
Only the prediction (a small latent tensor) crosses devices.
"""
from __future__ import annotations

import queue
import threading
import json
import time
import traceback
import os

import torch
from torch.utils._pytree import tree_map

from .runtime import y_latent_slice
from .step0_pipeline import configure_cache_stage


class StreamingStepZero:
    def __init__(self, ckpt_dir, device, width, height, compile_mode,
                 graph=True, source_model=None, precision='fp4'):
        from model_liveact.model_memory import WanModel
        if precision == 'fp4':
            from fp4_gemm import FP4Linear as QuantLinear, FP4GemmOptions as QuantOptions, enable_fp4_gemm as enable_quant_gemm
            packed_keys = ('_fp4_weight', '_fp4_weight_scale', '_w_global_scale')
            materialize_name = 'materialize_fp4_weight'
            quant_kwargs = {'module_filter': lambda name, module: 'blocks.' in name}
        elif precision == 'fp8':
            if os.environ.get('LIVEACT_HOPPER_FP8_STEP0', '0') != '1':
                raise ValueError('FP8 streaming requires explicit Hopper candidate opt-in')
            from fp8_gemm import FP8Linear as QuantLinear, FP8GemmOptions as QuantOptions, enable_fp8_gemm as enable_quant_gemm
            packed_keys = ('_fp8_weight', '_fp8_weight_scale')
            materialize_name = 'materialize_fp8_weight'
            quant_kwargs = {}
        else:
            raise ValueError('unsupported step0 precision: ' + str(precision))
        from .cuda_graph import GraphedDiT

        self.graph = graph
        self.device = torch.device(device)
        self.frame_len = width // 16 * (height // 16)
        self.queue = queue.Queue(maxsize=2)
        # Set while the auxiliary device is decoding a stage: the producer
        # yields so the two never fight for the same SMs (contention doubles
        # the decode latency, which is on the frame-emit critical path).
        self.decode_busy = threading.Event()
        self.results = {}
        self.result_lock = threading.Condition()
        self.stop = threading.Event()
        self.error = None
        self.cache = None
        self.rewind_journal = None
        self.capacity = None
        self.y = None
        self.clip_context = None
        self.ref_target_masks = None
        self.timesteps = None
        self.reference_bank = None
        self.stages_done = 0
        self.compute_ms = []
        with torch.cuda.device(self.device):
            model = WanModel.from_pretrained(
                ckpt_dir, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False, local_files_only=True,
            )
            enable_quant_gemm(model, options=QuantOptions(), **quant_kwargs)
            model = model.to(device=self.device, dtype=torch.bfloat16).eval()
            if source_model is not None:
                source_modules = dict(source_model.named_modules())
                model.load_state_dict(source_model.state_dict(), strict=True)
                for name, module in model.named_modules():
                    if not isinstance(module, QuantLinear):
                        continue
                    source = source_modules.get(name)
                    if source is not None and not isinstance(source, QuantLinear):
                        raise ValueError('source projection precision mismatch: ' + name)
                    if source is None or any(getattr(source, key, None) is None for key in packed_keys):
                        getattr(module, materialize_name)(self.device)
                        continue
                    for key in packed_keys:
                        setattr(module, key, getattr(source, key).to(self.device))
                    module._weight_cache_device = self.device
                    module._last_weight_version = None
                    module._fp16_weight_cpu = None
                    module._fp16_bias_cpu = None
                model.freqs = source_model.freqs.to(self.device)
            else:
                for module in model.modules():
                    if isinstance(module, QuantLinear):
                        getattr(module, materialize_name)(self.device)
                model.freqs = model.freqs.to(self.device)
            # Refresh wide projections after source-model packed weights have
            # been copied. Narrow projections retain their existing paths.
            for module in model.modules():
                refresh = getattr(module, "_refresh_wide_cache_if_ready", None)
                if refresh is not None:
                    refresh()
            self.raw_model = model
            model = torch.compile(model, mode=compile_mode, dynamic=False)
            self.model = GraphedDiT(model) if graph else model
        self.thread = threading.Thread(target=self._produce, name='liveact-step0-stream', daemon=True)
        self.thread.start()
        print(f'[Step0 stream] model ready on {self.device}', flush=True)

    def start_run(self, capacity, y, clip_context, ref_target_masks, timestep_values,
                  reference_bank=None):
        """Reset the KV ring for a new run and publish the run-static tensors."""
        if reference_bank is not None and self.graph:
            raise ValueError('stream reference bank requires LIVEACT_STREAM_STEP0_GRAPH=0')
        self.close_run()
        if self.thread.is_alive():
            raise RuntimeError('previous step0 producer did not stop')
        if self.cache is not None and hasattr(self.model, 'clear_graphs'):
            self.model.clear_graphs()
        self.cache = None
        self.capacity = capacity
        self.results.clear()
        if getattr(self, 'rewind_journal', None) is not None:
            self.rewind_journal.clear()
        # Warmup may revisit stage numbers and overwrite arbitrary slots.
        # Arm only at the ordered fence before the actual generation loop.
        self.rewind_journal = None
        self.stop.clear()
        self.error = None
        self.stages_done = 0
        self.compute_ms = []
        # Everything that lands on the auxiliary device is created and freed by
        # the producer thread; the main thread only hands over CPU tensors.
        self.y = y.detach().cpu()
        self.clip_context = clip_context.detach().cpu()
        self.ref_target_masks = ref_target_masks.detach().cpu()
        self.reference_bank = (tree_map(lambda tensor: tensor.detach().cpu(), reference_bank)
                               if reference_bank is not None else None)
        self.timestep_values = list(timestep_values)
        self.thread = threading.Thread(target=self._produce, name='liveact-step0-stream', daemon=True)
        self.thread.start()
        print(f'[Step0 stream] run ready capacity={capacity} device={self.device}', flush=True)

    def _allocate(self, capacity):
        tokens = capacity * self.frame_len
        shape = (1, tokens, 40, 128)
        scale = (1, tokens, 40, 1)
        self.cache = {i: {
            'k': torch.zeros(shape, dtype=torch.float8_e4m3fn, device=self.device),
            'v': torch.zeros(shape, dtype=torch.float8_e4m3fn, device=self.device),
            'k_scale': torch.ones(scale, device=self.device),
            'v_scale': torch.ones(scale, device=self.device),
            'fp8_kv_cache': True, 'offload_cache': False, 'mean_memory': False,
            'static_address': True,
        } for i in range(40)}
        self.capacity = capacity

    def submit(self, index, stage, noise, context, active_range_fp8=True, shot_version=None):
        moved_context = tree_map(
            lambda value: value.detach().cpu()
            if isinstance(value, torch.Tensor) else value,
            context,
        )
        item = (
            index, stage, noise.detach().cpu(),
            moved_context, bool(active_range_fp8), shot_version,
        )
        while True:
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                if not self.thread.is_alive():
                    raise RuntimeError('step0 stream producer stopped before accepting a stage')

    def prepare_shot(self, static, shot_bank, identity_bank, *, preserve_identity=False):
        """Stage immutable host tensors ahead of the common cache fence."""
        tensors = {'y': static['y'], 'shot': shot_bank}
        if not preserve_identity:
            tensors.update(clip=static['clip_context'], identity=identity_bank)
        return tree_map(lambda value: value.detach().cpu(), tensors)

    def rebase_shot(self, static, shot_bank, identity_bank, *, prepared=None):
        """Run an ordered cache update on the producer thread at a stage fence."""
        tensors = prepared if prepared is not None else self.prepare_shot(static, shot_bank, identity_bank)
        self.rebase_shot_async(tensors, version=0).result(timeout=60)

    def rebase_shot_async(self, prepared, *, version):
        """Queue a versioned fence ahead of its first stage without blocking the caller."""
        if self.graph:
            raise ValueError('shot rebase requires stream step0 graphs disabled')
        from concurrent.futures import Future
        done = Future()
        if self.error is not None or not self.thread.is_alive():
            raise RuntimeError('step0 stream producer is unavailable')
        if self.stop.is_set():
            raise RuntimeError('step0 stream producer is stopping')
        self.queue.put(('shot_rebase', prepared, done, version), timeout=5)
        if self.error is not None or self.stop.is_set() or not self.thread.is_alive():
            self._discard_queued()
        return done

    def rebase_kv_async(self, copies):
        """Fence a raw-tail rebase before the next, not-yet-submitted stage.

        Runs on the owning CUDA thread and completes only after its stream has
        finished the copies. The caller must not have prefetched that stage.
        """
        from concurrent.futures import Future
        done = Future()
        if self.error is not None or self.stop.is_set() or not self.thread.is_alive():
            raise RuntimeError('step0 stream producer is unavailable')
        self.queue.put(('kv_rebase', list(copies), done), timeout=5)
        if self.error is not None or self.stop.is_set() or not self.thread.is_alive():
            self._discard_queued()
        return done

    def enable_playback_rewind_async(self):
        from concurrent.futures import Future
        done = Future()
        if self.error is not None or self.stop.is_set() or not self.thread.is_alive():
            raise RuntimeError('step0 producer unavailable for rewind journal')
        self.queue.put(('enable_playback_rewind', None, done), timeout=5)
        return done

    def rewind_boundaries(self):
        return self.rewind_journal.boundaries() if self.rewind_journal is not None else ()

    def rewind_async(self, stage_index):
        from concurrent.futures import Future
        done = Future()
        if self.error is not None or self.stop.is_set() or not self.thread.is_alive():
            raise RuntimeError('step0 producer unavailable for rewind')
        self.queue.put(('playback_rewind', int(stage_index), done), timeout=5)
        return done

    def take(self, index, device, timeout=30.0):
        """Block until ``index`` is produced; returns (prediction, wait_ms, compute_ms)."""
        started = time.perf_counter()
        with self.result_lock:
            while index not in self.results:
                if self.error is not None:
                    raise RuntimeError('step0 stream producer failed') from self.error
                if not self.thread.is_alive() and self.queue.empty():
                    raise RuntimeError(
                        f'step0 stream producer stopped before delivering stage {index}'
                    )
                if not self.result_lock.wait(timeout=min(1.0, timeout)):
                    if time.perf_counter() - started > timeout:
                        raise TimeoutError(f'step0 stream stage {index} timed out')
            prediction, compute_ms = self.results.pop(index)
        transferred = prediction.to(device)
        torch.cuda.synchronize(device)
        return transferred, (time.perf_counter() - started) * 1000, compute_ms

    def _produce(self):
        try:
            with torch.cuda.device(self.device), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                if self.cache is None:
                    if self.capacity is None:
                        return  # Constructor starts no run and owns no KV ring yet.
                    self._allocate(self.capacity)
                y = self.y.to(self.device)
                clip_context = self.clip_context.to(self.device)
                ref_target_masks = self.ref_target_masks.to(self.device)
                bank = (tree_map(lambda tensor: tensor.to(self.device), self.reference_bank)
                        if self.reference_bank is not None else None)
                for layer, block in enumerate(self.raw_model.blocks):
                    attn = block.self_attn
                    attn._speed_anchor_enabled = False
                    if bank is not None:
                        attn._speed_ref_k, attn._speed_ref_v = bank[layer]
                timesteps = [
                    torch.tensor([value], device=self.device, dtype=torch.float32)
                    for value in self.timestep_values
                ]
                active_version = 0
                while not self.stop.is_set():
                    try:
                        item = self.queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item[0] == 'enable_playback_rewind':
                        from .playback_rewind import enabled, journal
                        done = item[2]
                        if not enabled() or self.graph:
                            done.set_exception(ValueError('playback rewind disabled'))
                        else:
                            if self.rewind_journal is not None:
                                self.rewind_journal.clear()
                            self.rewind_journal = journal()
                            self.rewind_journal.prepare_host_buffers(self.cache, self.frame_len)
                            done.set_result(None)
                        continue
                    if item[0] == 'playback_rewind':
                        _, stage_index, done = item
                        try:
                            if getattr(self, 'rewind_journal', None) is None:
                                raise ValueError('playback rewind disabled')
                            self.rewind_journal.restore(self.cache, stage_index)
                            with self.result_lock:
                                for key in list(self.results):
                                    if key >= stage_index:
                                        del self.results[key]
                            torch.cuda.synchronize(self.device)
                            done.set_result(None)
                        except ValueError as exc:
                            done.set_exception(exc)
                        except BaseException as exc:
                            done.set_exception(exc)
                            raise
                        continue
                    if item[0] == 'kv_rebase':
                        if getattr(self, 'rewind_journal', None) is not None:
                            self.rewind_journal.clear()
                        _, copies, done = item
                        try:
                            from .kv_anchor import apply_rebase
                            apply_rebase({0: self.cache}, copies, self.frame_len)
                            torch.cuda.synchronize(self.device)
                            if not done.done():
                                done.set_result(None)
                        except BaseException as exc:
                            if not done.done():
                                done.set_exception(exc)
                            raise
                        continue
                    if item[0] == 'shot_rebase':
                        if getattr(self, 'rewind_journal', None) is not None:
                            self.rewind_journal.clear()
                        _, tensors, done, version = item
                        try:
                            from shot_rebase import apply_reference_slots
                            moved = tree_map(lambda tensor: tensor.to(self.device), tensors)
                            apply_reference_slots({0: self.cache}, {0: moved['shot']},
                                self.frame_len, attn=self.raw_model.blocks[0].self_attn,
                                clear_long_term=False)
                            y = moved['y']
                            clip_context = moved.get('clip', clip_context)
                            bank = moved.get('identity', bank)
                            for layer, block in enumerate(self.raw_model.blocks):
                                block.self_attn._speed_ref_k, block.self_attn._speed_ref_v = bank[layer]
                            torch.cuda.synchronize(self.device)
                            active_version = version
                            if not done.done():
                                done.set_result(None)
                        except BaseException as exc:
                            if not done.done():
                                done.set_exception(exc)
                            raise
                        continue
                    index, stage, noise_cpu, context_cpu, active_range_fp8, version = item
                    if version is not None and version != active_version:
                        raise RuntimeError('step0 stage has a stale shot version')
                    noise = noise_cpu.to(self.device)
                    context = tree_map(
                        lambda value: value.to(self.device)
                        if isinstance(value, torch.Tensor) else value,
                        context_cpu,
                    )
                    started = time.perf_counter()
                    if getattr(self, 'rewind_journal', None) is not None and stage.role == 'steady':
                        self.rewind_journal.capture(self.cache, stage, self.frame_len)
                    _fyp_capture_done = time.perf_counter()
                    configure_cache_stage(
                        self.cache, stage, self.frame_len, active_range_fp8=active_range_fp8,
                    )
                    write = stage.cache_write_tokens(self.frame_len)
                    capacity_tokens = (self.capacity or 0) * self.frame_len
                    if not (0 <= write.start <= write.end <= capacity_tokens):
                        raise RuntimeError(
                            f'step0 stream stage {index} write range '
                            f'[{write.start}, {write.end}) is outside the '
                            f'{capacity_tokens}-token KV ring'
                        )
                    if stage.cache_write_latents.start * self.frame_len != write.start:
                        raise RuntimeError(
                            f'step0 stream stage {index} temporal_start '
                            f'{stage.cache_write_latents.start} disagrees with '
                            f'write.start {write.start}'
                        )
                    if os.environ.get('LIVEACT_STREAM_STEP0_DEBUG') == '1':
                        print(
                            f'[Step0 stream] stage {index} latents={stage.latent_count} '
                            f'range=[{write.start},{write.end}) '
                            f'temporal={stage.cache_write_latents.start} '
                            f'valid={stage.cache_valid_tokens(self.frame_len).end} '
                            f'compress={stage.compress_before}',
                            flush=True,
                        )
                    _fyp_config_done = time.perf_counter()
                    while self.decode_busy.is_set() and not self.stop.is_set():
                        time.sleep(0.005)
                    _fyp_gate_done = time.perf_counter()
                    for block in self.raw_model.blocks:
                        block.self_attn._speed_anchor_enabled = (
                            bank is not None and stage.role == 'steady'
                        )
                    prediction = self.model(
                        [noise], t=timesteps[0], kv_cache=self.cache, skip_audio=True,
                        context=context, clip_fea=clip_context,
                        ref_target_masks=ref_target_masks, audio=None,
                        y=y[:, :, y_latent_slice(stage)],
                        start_idx=write.start, end_idx=write.end,
                        update_cache=stage.compress_before, roi_mode='full',
                        temporal_start=stage.cache_write_latents.start,
                    )[0]
                    torch.cuda.synchronize(self.device)
                    _fyp_model_done = time.perf_counter()
                    elapsed = (_fyp_model_done - started) * 1000
                    print('[FypProducerPhase] ' + json.dumps(dict(index=index,frames=stage.frame_count,device=str(self.device),journal_capture_ms=(_fyp_capture_done-started)*1000,configure_enqueue_ms=(_fyp_config_done-_fyp_capture_done)*1000,decoder_gate_wait_ms=(_fyp_gate_done-_fyp_config_done)*1000,model_and_existing_sync_ms=(_fyp_model_done-_fyp_gate_done)*1000,total_ms=elapsed,**(dict(pid=os.getpid(),producer_id=id(self),producer_thread=threading.get_ident(),gate_start_perf=_fyp_config_done,gate_end_perf=_fyp_gate_done) if os.environ.get('LIVEACT_DECODE_PHASE_TRACE','0')=='1' else {}))),flush=True)
                    prediction_cpu = prediction.detach().cpu()
                    self.stages_done += 1
                    self.compute_ms.append(elapsed)
                    with self.result_lock:
                        self.results[index] = (prediction_cpu, elapsed)
                        self.result_lock.notify_all()
        except Exception as exc:  # noqa: BLE001 - surfaced by take()
            self.error = exc
            with self.result_lock:
                self.result_lock.notify_all()
            print(f'[Step0 stream] producer failed: {exc!r}', flush=True)
            traceback.print_exc()
        finally:
            self._discard_queued()

    def _discard_queued(self):
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item[0] in ('shot_rebase', 'kv_rebase', 'playback_rewind', 'enable_playback_rewind') and not item[2].done():
                item[2].set_exception(RuntimeError('step0 stream producer stopped'))

    def close_run(self):
        self.stop.set()
        self._discard_queued()
        self.thread.join(timeout=5)
        if not self.thread.is_alive() and getattr(self, 'rewind_journal', None) is not None:
            self.rewind_journal.clear()
        with self.result_lock:
            self.result_lock.notify_all()

