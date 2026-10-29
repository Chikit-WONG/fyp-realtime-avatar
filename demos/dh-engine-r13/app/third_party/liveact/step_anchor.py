"""Native full-frame, diffusion-step-matched reference K/V injection."""

import os

import types
import torch

class StepAnchor:
    def __init__(self, engine):
        self.engine = engine
        self.model = getattr(engine.wan_i2v_model, '_orig_mod', engine.wan_i2v_model)
        self.mode = 'off'
        self.banks = {}
        self.reference_count = 2
        self.clean_prefix_max_abs = None
        self.step = None
        self.calls = 0
        self.samples = []
        original = self.model.forward
        self.original_forward = original

        def forward(module, *args, **kwargs):
            self.step = round(float(kwargs['t'].flatten()[0].item()), 4)
            return original(*args, **kwargs)

        self.model.forward = types.MethodType(forward, self.model)
        for i, block in enumerate(self.model.blocks):
            block.self_attn._latent_anchor_controller = self
            block.self_attn._latent_anchor_layer = i

    def attention_inputs(self, layer, key, value, current_start, frame_tokens):
        if self.mode == 'capture':
            assert key.shape[1] == self.reference_count * frame_tokens
            self.banks.setdefault(self.step, {})[layer] = (
                key.detach().clone(), value.detach().clone())
            return key, value
        # Bootstrap always remains unmodified; all steady chunks start at >=6.
        if self.mode != 'on' or current_start < 6:
            return key, value
        ref_key, ref_value = self.banks[self.step][layer]
        assert ref_key.shape[1] == self.reference_count * frame_tokens
        self.calls += 1
        if layer == 0 and len(self.samples) < 10:
            self.samples.append(dict(step=self.step, current_start=current_start,
                                     video_kv_tokens=key.shape[1],
                                     reference_kv_tokens=ref_key.shape[1]))
        return torch.cat((key, ref_key), dim=1), torch.cat((value, ref_value), dim=1)

    @torch.no_grad()
    def prepare(self, static, variant, seed, reference_count=None):
        reference_count = int(os.environ.get("LIVEACT_TRIAL_REFS", "2")) if reference_count is None else reference_count
        assert reference_count in (1, 2)
        self.reference_count = reference_count
        self.banks = {}
        # The clean reference clip has five identical RGB frames, which encode
        # to two temporally distinct VAE latents. They are never emitted.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            clip = static['cond_image'].expand(-1, -1, 1 + 4*(reference_count-1), -1, -1).contiguous()
            clean = self.engine.vae.encode(clip).to(self.engine.device)
        assert clean.shape[1] == reference_count, clean.shape
        generator = torch.Generator(device=clean.device).manual_seed(seed + 710003)
        canonical_shape = (clean.shape[0], 2, *clean.shape[2:])
        noise = torch.randn(canonical_shape, generator=generator, device=clean.device,
                            dtype=clean.dtype)[:, :reference_count].contiguous()
        # Keep the native I2V conditioning (first reference image + masked tail).
        conditioning = static['y'][:, :, :reference_count].contiguous()
        self.mode = 'capture'
        try:
            for step_index, time_value in enumerate(variant.timesteps[:-1]):
                self.engine._reset_kv_cache()
                cache = self.engine.kv_cache[step_index]
                for entry in cache.values():
                    entry.update(write_start=0, write_end=reference_count*self.engine.frame_len,
                                 valid_tokens=reference_count*self.engine.frame_len)
                t = torch.tensor([time_value], device=clean.device, dtype=torch.float32)
                z = ((1-time_value/1000)*clean + (time_value/1000)*noise).to(clean.dtype)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    self.model([z], t=t, context=static['context'],
                               clip_fea=static['clip_context'], y=conditioning,
                               audio=None, skip_audio=True,
                               ref_target_masks=static['ref_target_masks'],
                               kv_cache=cache, start_idx=0,
                               end_idx=reference_count*self.engine.frame_len, update_cache=False,
                               temporal_start=0, roi_mode='full')
            assert len(self.banks) == variant.denoise_steps
            assert all(len(bank) == len(self.model.blocks) for bank in self.banks.values())
            assert all(torch.isfinite(tensor).all() for bank in self.banks.values()
                       for pair in bank.values() for tensor in pair)
        finally:
            self.mode = 'off'
            self.engine._reset_kv_cache()

    def select(self, enabled):
        self.mode = 'on' if enabled else 'off'
        self.calls = 0
        self.samples = []

    def diagnostics(self):
        return dict(mode=self.mode, calls=self.calls, samples=self.samples,
                    reference_latents=self.reference_count if self.mode == 'on' else 0, reference_temporal_positions=list(range(self.reference_count)) if self.mode == 'on' else [],
                    reference_state='Single-image VAE for n=1, five repeated frames for n=2; same-step native K/V; canonical two-slot noise sliced for n=1',
                    interaction='Concatenated native attention K/V with shared softmax',
                    original_history_preserved=True, reference_frames_emitted=0,
                    reference_audio='disabled only during bank construction',
                    reference_kv_cached=True, training=False,
                    limitation='Step matching is not proof of matching learned ODE trajectories or training distribution')

    def enable_compiled(self):
        self.model.forward = self.original_forward
        for block in self.model.blocks:
            block.self_attn._latent_anchor_controller = None
            block.self_attn._speed_anchor_enabled = False
        self.engine._speed_anchor = self
        self.engine.wan_i2v_model = torch.compile(self.model, mode='max-autotune-no-cudagraphs', backend='inductor', dynamic=False)
        self.engine.args.no_compile = False

    def configure(self, step_index, steady):
        bank = self.banks[list(self.banks)[step_index]]
        for i, block in enumerate(self.model.blocks):
            attn = block.self_attn
            attn._speed_anchor_enabled = bool(steady)
            attn._speed_ref_k, attn._speed_ref_v = bank[i]
        if steady:
            self.calls += len(self.model.blocks)

def prepare_service_reference(engine, static, variant, params):
    controller = getattr(engine, '_service_ref2', None)
    if controller is None:
        controller = StepAnchor(engine)
        engine._service_ref2 = controller
    if variant.denoise_steps != 2:
        raise ValueError('Two-reference service requires a two-step variant')
    try:
        reference_count = int(os.environ.get('LIVEACT_EXTRA_REFERENCE_LATENTS', '2') or 2)
    except ValueError:
        reference_count = 2
    reference_count = max(1, min(2, reference_count))
    # A restart of the persistent run repeats the same avatar/prompt/seed; the
    # capture costs seconds on the main card, which showed up as a multi-second
    # hole at run boundaries.  Reuse the captured bank in that case.
    cache = getattr(engine, '_service_ref2_cache', None)
    if cache is None:
        cache = {}
        engine._service_ref2_cache = cache
    # The bank is a structural (identity) prior: the per-turn action prompt
    # changes every run, so keying on it forced a multi-second recapture at
    # every turn boundary.  Avatar, mask and seed fully determine the reference
    # latents; reuse their bank across prompts.
    cache_key = (
        params.get('avatar_id'),
        params.get('mask_revision'),
        int(params.get('seed', 42)),
        int(engine.width), int(engine.height),
    )
    if all(part is not None for part in cache_key[:3]) and cache_key in cache:
        controller.banks = cache[cache_key]
        controller.reference_count = 2
        controller.select(True)
        controller.configure(0, False)
        engine._speed_anchor = controller
        print('REF2_BANK_REUSED ' + str({
            'run_id': params.get('run_id'), 'entries': len(cache),
        }), flush=True)
        return
    # Rebuild for each run so changing avatar/prompt cannot reuse an old bank.
    original = controller.original_forward
    def capture_forward(module, *args, **kwargs):
        controller.step = round(float(kwargs['t'].flatten()[0].item()), 4)
        return original(*args, **kwargs)
    controller.model.forward = types.MethodType(capture_forward, controller.model)
    for i, block in enumerate(controller.model.blocks):
        block.self_attn._latent_anchor_controller = controller
        block.self_attn._latent_anchor_layer = i
        block.self_attn._speed_anchor_enabled = False
    try:
        controller.prepare(static, variant, int(params.get('seed', 42)),
                           reference_count=reference_count)
    finally:
        controller.model.forward = original
        for block in controller.model.blocks:
            block.self_attn._latent_anchor_controller = None
    controller.configure(0, False)
    engine._speed_anchor = controller
    cache[cache_key] = controller.banks
    while len(cache) > 2:
        cache.pop(next(iter(cache)))
    print('REF2_BANK_READY ' + str({
        'run_id': params['run_id'], 'steps': len(controller.banks),
        'layers': len(controller.model.blocks), 'reference_latents': reference_count,
        'tokens_per_layer': reference_count * engine.frame_len, 'scope': 'steady_only',
    }), flush=True)
