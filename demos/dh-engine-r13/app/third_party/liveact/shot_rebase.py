"""Generated-frame shot lock for LiveAct ConvKV slots.

Paper inference keeps KV as: 2 reference + 2 long-term + 2 short-term + current.
After an action, lock the new composition from the latest generated frame and
keep identity in native conditions: original-photo face CLIP plus step-matched original upper-face K/V.
Do not composite reference pixels onto the generated face.
"""

from __future__ import annotations

from typing import Any, Mapping
import os

import numpy as np
import torch
from PIL import Image


REFERENCE_LATENTS = 2
LONG_TERM_START = 2
LONG_TERM_END = 4
IDENTITY_MODES = {"native", "generated"}


def parse_shot_rebase(raw) -> dict[str, Any] | None:
    """Validate the offline ``shot_rebase`` payload. Return None if absent."""
    if not raw:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("shot_rebase must be an object")
    lock = str(raw.get("lock") or "").strip().lower()
    if lock in {"", "none", "off"}:
        lock = ""
    elif lock != "generated":
        raise ValueError("shot_rebase.lock must be empty or 'generated'")
    identity = str(raw.get("identity") or "native").strip().lower()
    if lock != "generated":
        identity = ""
    elif identity not in IDENTITY_MODES:
        raise ValueError("shot_rebase.identity must be 'native' or 'generated'")
    start = int(raw.get("action_start_stage", 0))
    stages = int(raw.get("action_stages", 0))
    prompt = str(raw.get("action_prompt") or "").strip()
    after = str(raw.get("after_prompt") or "").strip()
    if start < 0:
        raise ValueError("action_start_stage must be >= 0")
    if stages < 1:
        raise ValueError("action_stages must be >= 1")
    if not prompt:
        raise ValueError("action_prompt is required")
    if not after:
        raise ValueError("after_prompt is required")
    return {
        "lock": lock,
        "identity": identity,
        "keep_identity": identity == "native",
        "action_start_stage": start,
        "action_stages": stages,
        "lock_stage": start + stages,
        "action_prompt": prompt,
        "after_prompt": after,
    }


def slot_token_range(frame_len: int, start_latent: int, end_latent: int) -> tuple[int, int]:
    if frame_len <= 0:
        raise ValueError("frame_len must be positive")
    if start_latent < 0 or end_latent <= start_latent:
        raise ValueError("latent slot range is empty")
    return start_latent * frame_len, end_latent * frame_len


def cond_image_to_rgb_u8(cond_image) -> np.ndarray:
    """Convert I2V ``cond_image`` (1 C 1 H W, [-1, 1]) to HxWx3 uint8."""
    frame = cond_image.detach().float()[0, :, 0]
    return (
        ((frame + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        .permute(1, 2, 0).contiguous().cpu().numpy()
    )


def _as_rgb_u8(rgb_hwc) -> np.ndarray:
    if hasattr(rgb_hwc, "detach"):
        array = rgb_hwc.detach().cpu().numpy()
    else:
        array = np.asarray(rgb_hwc)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {tuple(array.shape)}")
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


_detector = None


def _face_detector():
    """Prefer the reference MTCNN. Never download detector weights."""
    global _detector
    if _detector is None:
        try:
            from facenet_pytorch import MTCNN
            _detector = ("mtcnn", MTCNN(keep_all=False, device="cpu"))
        except (ImportError, FileNotFoundError):
            import cv2
            from pathlib import Path
            path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if not path.is_file():
                raise RuntimeError("shot identity requires local MTCNN or an installed OpenCV face cascade")
            detector = cv2.CascadeClassifier(str(path))
            if detector.empty():
                raise RuntimeError("OpenCV bundled face cascade is invalid")
            _detector = ("haar", detector)
    return _detector


def _detect_face(rgb_u8):
    """Return the original face box and optional five landmarks."""
    rgb = np.ascontiguousarray(rgb_u8)
    if rgb.ndim != 3 or min(rgb.shape[:2]) < 64:
        return None, None
    kind, detector = _face_detector()
    if kind == "mtcnn":
        boxes, _probs, points = detector.detect(Image.fromarray(rgb), landmarks=True)
        if boxes is None:
            return None, None
        return boxes[0].astype(np.float32), points[0].astype(np.float32) if points is not None else None
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    if len(boxes) == 0:
        return None, None
    x, y, width, height = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
    return np.array([x, y, x + width, y + height], dtype=np.float32), None


def original_face_clip_rgb(original_hwc, height: int, width: int) -> np.ndarray:
    """Zoom the original face onto the CLIP canvas so CLIP carries identity, not the old shot."""
    rgb = _as_rgb_u8(original_hwc)
    if rgb.shape[:2] != (height, width):
        import cv2
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    box, _points = _detect_face(rgb)
    if box is None:
        return rgb
    x1, y1, x2, y2 = (float(value) for value in box)
    center_x, center_y = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(x2 - x1, y2 - y1) * 1.55
    left = int(np.clip(center_x - side * 0.5, 0, width - 1))
    right = int(np.clip(center_x + side * 0.5, left + 1, width))
    top = int(np.clip(center_y - side * 0.55, 0, height - 1))
    bottom = int(np.clip(center_y + side * 0.45, top + 1, height))
    import cv2
    return cv2.resize(rgb[top:bottom, left:right], (width, height), interpolation=cv2.INTER_CUBIC)


def latent_grid(engine) -> tuple[int, int]:
    grid_h = engine.height // (engine.patch_size[1] * engine.vae_stride[1])
    grid_w = engine.width // (engine.patch_size[2] * engine.vae_stride[2])
    return grid_w, grid_h


def upper_face_box(box_xyxy):
    x1, y1, x2, y2 = (float(value) for value in box_xyxy)
    return [x1, y1, x2, y1 + 0.62 * (y2 - y1)]


def torso_box(box_xyxy, video_width, video_height):
    """Return a clothing-focused upper-body box below a detected face."""
    x1, y1, x2, y2 = (float(value) for value in box_xyxy)
    face_width = max(1.0, x2 - x1)
    face_height = max(1.0, y2 - y1)
    center_x = (x1 + x2) * 0.5
    left = max(0.0, center_x - 1.55 * face_width)
    right = min(float(video_width), center_x + 1.55 * face_width)
    top = min(float(video_height) - 1.0, y1 + 1.02 * face_height)
    bottom = min(float(video_height), y1 + 3.25 * face_height)
    return [left, top, right, max(top + 1.0, bottom)]


def face_token_indices(box_xyxy, video_size, grid_size, *, device=None):
    """Map a half-open RGB face box to flattened spatial patch indices."""
    x0, y0, x1, y1 = (float(value) for value in box_xyxy)
    video_width, video_height = (float(value) for value in video_size)
    grid_width, grid_height = (int(value) for value in grid_size)
    gx0 = max(0, min(grid_width - 1, int(np.floor(x0 / video_width * grid_width))))
    gx1 = max(gx0 + 1, min(grid_width, int(np.ceil(x1 / video_width * grid_width))))
    gy0 = max(0, min(grid_height - 1, int(np.floor(y0 / video_height * grid_height))))
    gy1 = max(gy0 + 1, min(grid_height, int(np.ceil(y1 / video_height * grid_height))))
    yy, xx = torch.meshgrid(
        torch.arange(gy0, gy1, device=device),
        torch.arange(gx0, gx1, device=device),
        indexing="ij",
    )
    return (yy * grid_width + xx).reshape(-1).long()


def sample_token_indices(indices, maximum):
    indices = torch.as_tensor(indices, dtype=torch.long).reshape(-1)
    maximum = int(maximum)
    if maximum <= 0:
        return indices[:0]
    if indices.numel() <= maximum:
        return indices
    positions = torch.linspace(
        0, indices.numel() - 1, maximum, device=indices.device,
    ).round().long()
    return indices.index_select(0, positions)


def slice_face_kv_banks(banks, face_indices, frame_len: int, reference_latents: int = REFERENCE_LATENTS):
    """Keep only upper-face tokens from the original reference K/V."""
    if face_indices is None:
        raise ValueError("native identity requires detected face tokens")
    index = torch.as_tensor(face_indices, dtype=torch.long).reshape(-1)
    if index.numel() == 0:
        return banks
    limit = reference_latents * frame_len
    if int(index.max()) >= frame_len or int(index.min()) < 0:
        raise ValueError("face token indices are outside one latent")
    select = torch.cat([index + offset * frame_len for offset in range(reference_latents)])
    if int(select.max()) >= limit:
        raise ValueError("sliced face tokens exceed the reference bank")
    sliced: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for step_index, layer_map in banks.items():
        sliced[step_index] = {}
        for layer_id, (key, value) in layer_map.items():
            if key.shape[1] < limit or value.shape[1] < limit:
                raise ValueError("reference bank is shorter than the face-token slice")
            gather = select.to(device=key.device)
            sliced[step_index][layer_id] = (key.index_select(1, gather), value.index_select(1, gather))
    return sliced


def concat_kv_banks(left, right):
    """Concatenate token banks while preserving step/layer/layout."""
    if left.keys() != right.keys():
        raise ValueError("identity KV banks have different denoising steps")
    combined = {}
    for step_index in left:
        if left[step_index].keys() != right[step_index].keys():
            raise ValueError("identity KV banks have different layers")
        combined[step_index] = {}
        for layer_id in left[step_index]:
            key_a, value_a = left[step_index][layer_id]
            key_b, value_b = right[step_index][layer_id]
            if key_a.shape[0] != key_b.shape[0] or value_a.shape[0] != value_b.shape[0]:
                raise ValueError("identity KV banks have different heads")
            combined[step_index][layer_id] = (
                torch.cat((key_a, key_b), dim=1),
                torch.cat((value_a, value_b), dim=1),
            )
    return combined


def cond_image_from_rgb_u8(rgb_hwc, height: int, width: int, device) -> torch.Tensor:
    """Convert a decoded HxWx3 uint8 frame into I2V ``cond_image`` (1 C 1 H W)."""
    image = Image.fromarray(_as_rgb_u8(rgb_hwc))
    if image.size != (width, height):
        image = image.resize((width, height), Image.BICUBIC)
    tensor = torch.from_numpy(np.asarray(image).copy()).to(dtype=torch.float32)
    return (
        (tensor / 127.5 - 1.0)
        .to(device=device, dtype=torch.bfloat16)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(2)
        .contiguous()
    )


def _quantize_pair(attn, key: torch.Tensor, value: torch.Tensor):
    quant_k, scale_k = attn._quantize_kv_tensor(key)
    quant_v, scale_v = attn._quantize_kv_tensor(value)
    return quant_k, scale_k, quant_v, scale_v


def write_cache_slots(layer_cache: dict, start: int, end: int, key, value, attn=None) -> None:
    tokens = end - start
    if key.shape[1] != tokens or value.shape[1] != tokens:
        raise ValueError(
            f"reference KV tokens {key.shape[1]} do not match slot width {tokens}"
        )
    if layer_cache.get("fp8_kv_cache"):
        if attn is None:
            raise ValueError("FP8 KV write requires an attention module for quantize")
        quant_k, scale_k, quant_v, scale_v = _quantize_pair(attn, key, value)
        layer_cache["k"][:, start:end].copy_(quant_k)
        layer_cache["v"][:, start:end].copy_(quant_v)
        layer_cache["k_scale"][:, start:end].copy_(scale_k)
        layer_cache["v_scale"][:, start:end].copy_(scale_v)
        return
    layer_cache["k"][:, start:end].copy_(key.to(dtype=layer_cache["k"].dtype))
    layer_cache["v"][:, start:end].copy_(value.to(dtype=layer_cache["v"].dtype))


def clear_cache_slots(layer_cache: dict, start: int, end: int) -> None:
    layer_cache["k"][:, start:end].zero_()
    layer_cache["v"][:, start:end].zero_()
    if layer_cache.get("k_scale") is not None:
        layer_cache["k_scale"][:, start:end].fill_(1.0)
    if layer_cache.get("v_scale") is not None:
        layer_cache["v_scale"][:, start:end].fill_(1.0)


def apply_reference_slots(
    kv_cache: Mapping[int, Mapping[int, dict]],
    banks: Mapping[int, Mapping[int, tuple[torch.Tensor, torch.Tensor]]],
    frame_len: int,
    *,
    attn=None,
    reference_latents: int = REFERENCE_LATENTS,
    clear_long_term: bool = True,
) -> dict[str, int]:
    """Overwrite slot 0-1 from captured banks; optionally zero slot 2-3."""
    ref_start, ref_end = slot_token_range(frame_len, 0, reference_latents)
    long_start, long_end = slot_token_range(frame_len, LONG_TERM_START, LONG_TERM_END)
    steps = 0
    layers = 0
    for step_index, step_cache in kv_cache.items():
        bank = banks.get(step_index)
        if bank is None:
            raise ValueError(f"missing reference bank for denoise step {step_index}")
        steps += 1
        for layer_id, layer_cache in step_cache.items():
            pair = bank.get(layer_id)
            if pair is None:
                raise ValueError(f"missing reference K/V for step {step_index} layer {layer_id}")
            write_cache_slots(layer_cache, ref_start, ref_end, pair[0], pair[1], attn=attn)
            if clear_long_term:
                clear_cache_slots(layer_cache, long_start, long_end)
            layers += 1
    return {
        "steps": steps,
        "layers": layers,
        "reference_tokens": ref_end - ref_start,
        "cleared_long_term_tokens": (long_end - long_start) if clear_long_term else 0,
    }


@torch.no_grad()
def capture_reference_kv(engine, static, variant, seed, reference_count: int = REFERENCE_LATENTS):
    return dict(capture_reference_kv_steps(engine, static, variant, seed, reference_count))


def capture_reference_kv_steps(engine, static, variant, seed, reference_count=REFERENCE_LATENTS):
    """Same-step reference K/V without touching the live generation cache."""
    if reference_count not in (1, 2):
        raise ValueError("reference_count must be 1 or 2")
    model = getattr(engine.wan_i2v_model, "_orig_mod", engine.wan_i2v_model)
    tokens = reference_count * engine.frame_len
    clip = static["cond_image"].expand(-1, -1, 1 + 4 * (reference_count - 1), -1, -1).contiguous()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        clean = engine.vae.encode(clip).to(engine.device)
    if clean.shape[1] != reference_count:
        raise RuntimeError(
            f"reference encode produced {tuple(clean.shape)}, expected {reference_count} latents"
        )
    generator = torch.Generator(device=clean.device).manual_seed(int(seed) + 710003)
    noise = torch.randn(
        (clean.shape[0], 2, *clean.shape[2:]),
        generator=generator,
        device=clean.device,
        dtype=clean.dtype,
    )[:, :reference_count].contiguous()
    conditioning = static["y"][:, :, :reference_count].contiguous()
    scratch = engine._allocate_kv_cache(engine.frame_len, capacity_latents=reference_count)
    banks: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for step_index, time_value in enumerate(variant.timesteps[:-1]):
        cache = scratch[step_index]
        for entry in cache.values():
            entry.update(
                write_start=0,
                write_end=tokens,
                valid_tokens=tokens,
                active_range_fp8=True,
            )
        t = torch.tensor([time_value], device=clean.device, dtype=torch.float32)
        z = ((1 - time_value / 1000) * clean + (time_value / 1000) * noise).to(clean.dtype)
        anchor_flags = [getattr(block.self_attn, "_speed_anchor_enabled", False) for block in model.blocks]
        for block in model.blocks:
            block.self_attn._speed_anchor_enabled = False
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(
                    [z],
                    t=t,
                    context=static["context"],
                    clip_fea=static["clip_context"],
                    y=conditioning,
                    audio=None,
                    skip_audio=True,
                    ref_target_masks=static.get("ref_target_masks"),
                    kv_cache=cache,
                    start_idx=0,
                    end_idx=tokens,
                    update_cache=False,
                    temporal_start=0,
                    roi_mode="full",
                )
        finally:
            for block, flag in zip(model.blocks, anchor_flags):
                block.self_attn._speed_anchor_enabled = flag
        step_bank = {}
        attn = model.blocks[0].self_attn
        for layer_id, layer_cache in cache.items():
            if layer_cache.get("fp8_kv_cache"):
                key = attn._dequantize_kv_tensor(
                    layer_cache["k"][:, :tokens],
                    layer_cache["k_scale"][:, :tokens],
                    torch.bfloat16,
                ).contiguous()
                value = attn._dequantize_kv_tensor(
                    layer_cache["v"][:, :tokens],
                    layer_cache["v_scale"][:, :tokens],
                    torch.bfloat16,
                ).contiguous()
            else:
                key = layer_cache["k"][:, :tokens].contiguous()
                value = layer_cache["v"][:, :tokens].contiguous()
            step_bank[layer_id] = (key, value)
        yield step_index, step_bank
    del scratch


@torch.no_grad()
def rebuild_static_from_cond_image(engine, static: dict, cond_image: torch.Tensor) -> dict:
    """Replace appearance tensors on a run-local static dict."""
    static["cond_image"] = cond_image
    static["clip_context"] = engine.clip.visual(cond_image)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        encoded = engine.vae.encode(cond_image).to(engine.device)
    if encoded.ndim == 4:
        encoded = encoded.unsqueeze(0)
    static["reference_latent"] = encoded[0, :, :1]
    y = static.get("y")
    if y is not None and y.shape[2] >= 1:
        static["y"] = y.clone()
        static["y"][:, 4:, :1] = encoded[:, :, :1]
    _replace_background_reference(engine, static, cond_image)
    return static


def _replace_background_reference(engine, static: dict, cond_image: torch.Tensor) -> None:
    if static.get("background_reference_latents") is None:
        return
    frame_num = static["background_reference_latents"].shape[1]
    repeated = cond_image.expand(-1, -1, 1 + 4 * (frame_num - 1), -1, -1).contiguous()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        static["background_reference_latents"] = engine.vae.encode(repeated).to(engine.device)


@torch.no_grad()
def rgb_from_latent(engine, latent) -> torch.Tensor:
    """Decode a clean latent chunk and return the last HxWx3 uint8 frame."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        videos = engine.vae.decode(latent)
    rgb = engine._tensor_to_rgb_u8(videos)
    return rgb[-1]


class IdentitySpeedAnchor:
    """Concat original-photo K/V without rewriting ConvKV."""

    def __init__(self, model, banks):
        self.model = getattr(model, "_orig_mod", model)
        self.shot_generated = True
        self.banks = banks
        self.steps = list(banks)
        self.calls = 0
        self.always = False

    def configure(self, step_index, steady):
        if not self.steps:
            return
        key = self.steps[min(max(int(step_index), 0), len(self.steps) - 1)]
        bank = self.banks[key]
        enabled = bool(steady) or bool(self.always)
        for layer_id, block in enumerate(self.model.blocks):
            attn = block.self_attn
            attn._speed_anchor_enabled = enabled
            attn._speed_ref_k, attn._speed_ref_v = bank[layer_id]
        if enabled:
            self.calls += len(self.model.blocks)


@torch.no_grad()
def _shot_static_keep_clip(engine, static, shot_cond):
    """Encode the new shot latent while leaving the current CLIP identity."""
    shot = dict(static)
    shot["cond_image"] = shot_cond
    shot["clip_context"] = static["clip_context"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        encoded = engine.vae.encode(shot_cond).to(engine.device)
    if encoded.ndim == 4:
        encoded = encoded.unsqueeze(0)
    y = static["y"].clone()
    y[:, 4:, :1] = encoded[:, :, :1]
    shot["y"] = y
    shot["reference_latent"] = encoded[0, :, :1]
    _replace_background_reference(engine, shot, shot_cond)
    return shot


def _apply_shot_slots(engine, static, variant, seed, attn, *, clear_long_term: bool):
    banks = capture_reference_kv(
        engine, static, variant, seed, reference_count=REFERENCE_LATENTS
    )
    live_steps = {step_index: engine.kv_cache[step_index] for step_index in banks}
    applied = apply_reference_slots(
        live_steps, banks, engine.frame_len, attn=attn, clear_long_term=clear_long_term
    )
    engine._shot_reference_banks = banks
    return applied, banks


def rotate_identity_banks(engine, banks):
    """Attention concat expects rotated keys; ConvKV slot writes expect raw keys."""
    from model_liveact.model_memory import causal_rope_apply
    model = getattr(engine.wan_i2v_model, '_orig_mod', engine.wan_i2v_model)
    width, height = latent_grid(engine)
    grid = [(REFERENCE_LATENTS, height, width)]
    return {step: {layer: (causal_rope_apply(key, grid, model.freqs, start_frame=0).type_as(value), value)
                   for layer, (key, value) in bank.items()} for step, bank in banks.items()}


def identity_reference_banks(engine, static, original, variant, seed):
    cached = static.get('_shot_identity_cache')
    if cached is not None:
        return cached
    service = getattr(engine, '_service_ref2', None)
    times = variant.timesteps[:-1]
    if service is not None and all(time in service.banks for time in times):
        # StepAnchor captures AFTER RoPE, and its banks are the immutable
        # original-photo reference already used by the running service.
        banks = {index: service.banks[time] for index, time in enumerate(times)}
    else:
        banks = rotate_identity_banks(engine, capture_reference_kv(
            engine, original, variant, seed, reference_count=REFERENCE_LATENTS))
    original_rgb = cond_image_to_rgb_u8(original['cond_image'])
    box, _points = _detect_face(original_rgb)
    if box is None:
        raise RuntimeError('native shot lock requires a detectable original face')
    video_size = (engine.width, engine.height)
    grid = latent_grid(engine)
    full_banks = banks
    banks = slice_face_kv_banks(
        full_banks,
        face_token_indices(upper_face_box(box), video_size, grid),
        engine.frame_len,
    )
    try:
        clothing_max = max(0, int(os.environ.get("LIVEACT_SHOT_CLOTHING_TOKENS_MAX", "64") or 64))
    except ValueError:
        clothing_max = 64
    if clothing_max:
        clothing_indices = sample_token_indices(
            face_token_indices(torso_box(box, engine.width, engine.height), video_size, grid),
            clothing_max,
        )
        if clothing_indices.numel():
            banks = concat_kv_banks(
                banks,
                slice_face_kv_banks(full_banks, clothing_indices, engine.frame_len),
            )
    first_layers = next(iter(banks.values()), {})
    if 0 in first_layers:
        static['_shot_identity_tokens'] = int(first_layers[0][0].shape[1])
    static['_shot_clothing_tokens'] = (
        int(clothing_indices.numel()) if clothing_max and clothing_indices.numel() else 0
    )
    clip = engine.clip.visual(cond_image_from_rgb_u8(
        original_face_clip_rgb(original_rgb, engine.height, engine.width),
        engine.height, engine.width, engine.device))
    static['_shot_identity_cache'] = (banks, clip)
    return banks, clip


@torch.no_grad()
def prepare_native_shot(engine, static, variant, params, rgb_hwc):
    """Build run-local tensors without installing them in either live cache.

    Called on the generation thread between forwards: scratch capture briefly
    changes attention flags, so it must never race a forward on the same model.
    The independent decoder and auxiliary step0 may continue emitting/working.
    """
    prepared = None
    for prepared in prepare_native_shot_steps(engine, static, variant, params, rgb_hwc):
        pass
    return prepared


def prepare_native_shot_steps(engine, static, variant, params, rgb_hwc):
    """Yield after each reference step so stable output can continue between slices."""
    seed = int(params.get("seed", 42))
    original = static.setdefault("_shot_original_static",
        {key: value for key, value in static.items() if not key.startswith("_shot_")})
    identity_banks, identity_clip = identity_reference_banks(engine, static, original, variant, seed)
    source = {key: value for key, value in static.items() if key != "_shot_prepared"}
    source["clip_context"] = identity_clip
    shot = _shot_static_keep_clip(engine, source, cond_image_from_rgb_u8(
        rgb_hwc, engine.height, engine.width, engine.device))
    banks = {}
    preserve_identity = bool(static.get('_shot_version'))
    for step, bank in capture_reference_kv_steps(engine, shot, variant, seed, REFERENCE_LATENTS):
        banks[step] = bank
        yield {"static": shot, "banks": banks, "identity_banks": identity_banks,
               "ready": len(banks) == variant.denoise_steps,
               "preserve_identity": preserve_identity}


@torch.no_grad()
def advance_native_shot(engine, iterator):
    prepared = next(iterator)
    torch.cuda.synchronize(engine.device)
    return prepared


@torch.no_grad()
def commit_native_shot(engine, static, prepared):
    """Only install already prepared tensors at the common stage fence."""
    model = getattr(engine.wan_i2v_model, "_orig_mod", engine.wan_i2v_model)
    banks = prepared["banks"]
    applied = apply_reference_slots(
        {step: engine.kv_cache[step] for step in banks}, banks, engine.frame_len,
        attn=model.blocks[0].self_attn, clear_long_term=False)
    for name in ("clip_context", "cond_image", "y", "reference_latent", "background_reference_latents"):
        if name in prepared["static"]:
            static[name] = prepared["static"][name]
    engine._shot_reference_banks = banks
    engine._speed_anchor = IdentitySpeedAnchor(model, prepared["identity_banks"])
    engine._speed_anchor.always = True
    engine._speed_anchor.configure(0, True)
    torch.cuda.synchronize(engine.device)
    applied.update(lock="generated", identity="native", identity_kv_concat=True, face_clip=True)
    if "_shot_identity_tokens" in static:
        applied["identity_tokens"] = static["_shot_identity_tokens"]
    if "_shot_clothing_tokens" in static:
        applied["clothing_tokens"] = static["_shot_clothing_tokens"]
    return applied


@torch.no_grad()
def rebase_generated_frame(
    engine, static, variant, params, rgb_hwc, *, artifact_dir=None,
    keep_identity=True, identity="native",
) -> dict[str, Any]:
    """Lock the current generated frame as the new shot."""
    identity = str(identity or ("native" if keep_identity else "generated")).strip().lower()
    if identity not in IDENTITY_MODES:
        raise ValueError(f"unsupported shot rebase identity: {identity}")
    seed = int(params.get("seed", 42))
    model = getattr(engine.wan_i2v_model, "_orig_mod", engine.wan_i2v_model)
    attn = model.blocks[0].self_attn
    if identity == "native":
        applied = commit_native_shot(engine, static, prepare_native_shot(
            engine, static, variant, params, rgb_hwc))
    else:
        rebuild_static_from_cond_image(
            engine,
            static,
            cond_image_from_rgb_u8(rgb_hwc, engine.height, engine.width, engine.device),
        )
        applied, shot_banks = _apply_shot_slots(
            engine, static, variant, seed, attn, clear_long_term=True
        )
        speed = getattr(engine, "_speed_anchor", None)
        if speed is not None and getattr(speed, "banks", None) is not None:
            speed.banks = shot_banks
            speed.steps = list(shot_banks)
            speed.always = False
            speed.configure(0, False)
        applied.update(identity="generated", identity_kv_concat=False, face_clip=False)
    if artifact_dir:
        path = f"{artifact_dir}/lock_frame.jpg"
        Image.fromarray(_as_rgb_u8(rgb_hwc)).save(path, quality=92)
        applied["lock_frame"] = path
    applied["lock"] = "generated"
    return applied
