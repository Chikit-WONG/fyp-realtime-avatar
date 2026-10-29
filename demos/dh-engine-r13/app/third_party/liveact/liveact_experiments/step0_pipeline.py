"""Two-device pipeline for the audio-independent first diffusion step.

Each request starts with fresh KV state. The producer executes the same first
step in stage order; only the next two results are buffered. The consumer runs
the audio-conditioned second step on its own device. No steps are dropped.
"""
import queue
import threading
import time
import torch
from torch.utils._pytree import tree_map

from .runtime import advance_denoise_step, y_latent_slice


def configure_cache_stage(cache, stage, tokens_per_latent, active_range_fp8=True):
    write = stage.cache_write_tokens(tokens_per_latent)
    valid = stage.cache_valid_tokens(tokens_per_latent)
    before = getattr(stage, 'cache_valid_before_latents', 0) * tokens_per_latent
    for layer in cache.values():
        layer['write_start'] = write.start
        layer['write_end'] = write.end
        layer['valid_tokens'] = valid.end
        layer['active_range_fp8'] = bool(active_range_fp8)
        layer['compress_source_tokens'] = before


class StepZeroPrefetch:
    def __init__(self, ckpt_dir, device, width, height, compile_mode, graph=True, source_model=None):
        from model_liveact.model_memory import WanModel
        from fp4_gemm import FP4Linear, FP4GemmOptions, enable_fp4_gemm
        from .cuda_graph import GraphedDiT
        self.device = torch.device(device)
        self.frame_len = width // 16 * (height // 16)
        self.cache = None
        self.capacity = None
        self.warmed = {}
        self.verifications = {}
        with torch.cuda.device(self.device):
            model = WanModel.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16,
                                            low_cpu_mem_usage=False, local_files_only=True)
            enable_fp4_gemm(model, options=FP4GemmOptions(),
                            module_filter=lambda name, module: 'blocks.' in name)
            model = model.to(device=self.device, dtype=torch.bfloat16).eval()
            source_modules = dict(source_model.named_modules()) if source_model is not None else {}
            if source_model is not None:
                # Share the exact packed calibration and original parameters;
                # do not independently recalibrate a second model copy.
                model.load_state_dict(source_model.state_dict(), strict=True)
            for name, module in model.named_modules():
                if isinstance(module, FP4Linear):
                    source = source_modules.get(name)
                    if source is None:
                        module.materialize_fp4_weight(self.device)
                    else:
                        for key in ('_fp4_weight', '_fp4_weight_scale', '_w_global_scale'):
                            setattr(module, key, getattr(source, key).to(self.device))
                        module._weight_cache_device = self.device
                        module._last_weight_version = None
                        module._fp16_weight_cpu = None
                        module._fp16_bias_cpu = None
            model.freqs = (source_model.freqs if source_model is not None else model.freqs).to(self.device)
            model = torch.compile(model, mode=compile_mode, dynamic=False)
            self.model = GraphedDiT(model) if graph else model
        print(f'[Step0 pipeline] model ready on {self.device}', flush=True)

    def _allocate(self, capacity):
        if self.capacity == capacity:
            return
        if self.cache is not None and hasattr(self.model, 'clear_graphs'):
            self.model.clear_graphs()
        self.cache = None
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
        self.warmed.clear()
        self.verifications.clear()

    def _reset(self):
        for layer in self.cache.values():
            layer['k'].zero_()
            layer['v'].zero_()
            layer['k_scale'].fill_(1)
            layer['v_scale'].fill_(1)
            for name in ('valid_tokens', 'write_start', 'write_end',
                         'active_range_fp8', 'compress_source_tokens'):
                layer.pop(name, None)

    def _predict(self, stage, noise, static, timesteps):
        configure_cache_stage(self.cache, stage, self.frame_len)
        write = stage.cache_write_tokens(self.frame_len)
        predicted = self.model(
            [noise], t=timesteps[0], kv_cache=self.cache, skip_audio=True,
            context=static['context'], clip_fea=static['clip_context'],
            ref_target_masks=static['ref_target_masks'], audio=None,
            y=static['y'][:, :, y_latent_slice(stage)],
            start_idx=write.start, end_idx=write.end,
            update_cache=stage.compress_before, roi_mode='full',
            temporal_start=stage.cache_write_latents.start,
        )[0]
        dt = (timesteps[0] - timesteps[1]) / 1000
        return advance_denoise_step(noise, predicted, dt[0])

    def prepare(self, plan, records, static, timestep_values, verify=None):
        """Warm only required shapes, reset state, and start the bounded producer.

        records contains exact original-device initial noise; cross-device RNG
        equivalence is not assumed. Preparing these small inputs is included in
        request latency. Returned results preserve their floating point dtype.
        """
        started = time.perf_counter()
        with torch.cuda.device(self.device), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            self._allocate(plan.cache_capacity_latents)
            shared = tree_map(lambda x: x.to(self.device) if isinstance(x, torch.Tensor) else x,
                              {k: static[k] for k in ('context', 'clip_context', 'ref_target_masks', 'y')})
            inputs = [(stage, noise.to(self.device)) for stage, noise in records]
            timesteps = [torch.tensor([v], device=self.device, dtype=torch.float32)
                         for v in timestep_values]
            warm_count = min(len(records), plan.compression_start_stage_index +
                             plan.steady_fills_per_cycle + 2)
            signature = (plan.name, tuple(shared['context'][0].shape), tuple(timestep_values))
            verification = []
            if self.warmed.get(signature, 0) < warm_count:
                self._reset()
                for index, (stage, noise) in enumerate(inputs[:warm_count]):
                    result = self._predict(stage, noise, shared, timesteps)
                    torch.cuda.synchronize(self.device)
                    if verify is not None:
                        verification.append(verify(stage, records[index][1], result))
                self.warmed[signature] = warm_count
                self.verifications[signature] = verification
            verification = self.verifications.get(signature, [])
            self._reset()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        session = PrefetchSession(self, inputs, shared, timesteps)
        session.prepare_ms = (time.perf_counter() - started) * 1000
        session.verification = verification
        return session


class PrefetchSession:
    def __init__(self, owner, inputs, static, timesteps, depth=2):
        self.owner = owner
        self.inputs = inputs
        self.static = static
        self.timesteps = timesteps
        self.queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.prepare_ms = None
        self.verification = []
        self.thread = threading.Thread(target=self._produce, name='liveact-step0', daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _produce(self):
        try:
            with torch.cuda.device(self.owner.device), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for index, (stage, noise) in enumerate(self.inputs):
                    if self.stop.is_set():
                        break
                    started = time.perf_counter()
                    result = self.owner._predict(stage, noise, self.static, self.timesteps)
                    torch.cuda.synchronize(self.owner.device)
                    elapsed = (time.perf_counter() - started) * 1000
                    if not self._put((index, result, elapsed)):
                        break
        except Exception as exc:
            self._put(exc)

    def get(self, index, device):
        started = time.perf_counter()
        while True:
            try:
                value = self.queue.get(timeout=1)
                break
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError('step0 producer stopped before delivering the requested stage')
        if isinstance(value, Exception):
            raise RuntimeError('step0 producer failed') from value
        stage_index, result, compute_ms = value
        if stage_index != index:
            raise RuntimeError(f'step0 order mismatch: expected {index}, received {stage_index}')
        result = result.to(device)
        torch.cuda.synchronize(device)
        return result, (time.perf_counter() - started) * 1000, compute_ms

    def close(self):
        self.stop.set()
        self.thread.join()
