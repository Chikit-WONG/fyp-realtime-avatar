from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps


BIREFNET_MODEL_ID = "ZhengPeng7/BiRefNet_lite-matting"
BIREFNET_REVISION = "99c33412e3f58e1f33187abdc8c435c645243690"
PATCH_STRIDE = 16
BORDER_STRIP_MIN_SAVINGS = 0.125
BORDER_STRIP_EDGE_HALO = {
    "top": 1,
    "left": 2,
    "right": 2,
    "bottom": 2,
}

ROI_BUCKETS: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    # Keys and values are (width, height) pixels and (height, width) tokens.
    (416, 720): ((23, 13), (29, 18), (35, 22), (45, 26)),
    (256, 416): ((13, 8), (17, 11), (21, 13), (26, 16)),
}

# The original paired buckets force both axes to grow together.  A portrait
# touching the left/right edge therefore falls back to full height even when
# several top rows are certain background.  V2 adds a few full-width,
# reduced-height shapes without taking the Cartesian product of every axis;
# this caps dynamic=False graph families at seven/six shapes per resolution.
ROI_BUCKETS_V2: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    (416, 720): (
        (23, 13), (29, 18), (35, 22),
        (35, 26), (39, 26), (42, 26), (45, 26),
    ),
    (256, 416): (
        (13, 8), (17, 11), (21, 13),
        (21, 16), (24, 16), (25, 16), (26, 16),
    ),
}


@dataclass(frozen=True)
class RoiSelection:
    x0: int
    y0: int
    x1: int
    y1: int
    token_height: int
    token_width: int
    coverage: float
    full_frame: bool
    diagnostics: dict[str, object] | None = None


@dataclass
class MaskRecord:
    avatar_id: str
    image_sha256: str
    model_id: str
    model_revision: str
    method: str
    status: str
    revision: int
    width: int
    height: int
    coverage: float
    prepare_ms: float
    original_path: str
    auto_mask_path: str
    edited_mask_path: str
    overlay_path: str
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def normalized_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def mask_cache_key(image: Image.Image, *, preprocess_version: str = "v1") -> str:
    rgb = normalized_rgb(image)
    digest = hashlib.sha256()
    digest.update(rgb.width.to_bytes(4, "big"))
    digest.update(rgb.height.to_bytes(4, "big"))
    digest.update(rgb.tobytes())
    digest.update(BIREFNET_MODEL_ID.encode())
    digest.update(BIREFNET_REVISION.encode())
    digest.update(preprocess_version.encode())
    return digest.hexdigest()


def _soften_mask(mask: np.ndarray, radius: float = 2.0) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float32)
    if mask.max(initial=0.0) > 1.0:
        mask /= 255.0
    mask = np.clip(mask, 0.0, 1.0)
    pil = Image.fromarray(np.uint8(mask * 255))
    if radius > 0:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(pil, dtype=np.float32) / 255.0


def _dilate_and_feather(
    alpha: np.ndarray,
    *,
    dilation_pixels: int,
    feather_pixels: float,
) -> np.ndarray:
    if isinstance(dilation_pixels, bool) or not isinstance(dilation_pixels, int):
        raise TypeError("dilation_pixels must be an integer")
    if dilation_pixels < 0 or feather_pixels < 0:
        raise ValueError("mask dilation and feather values must be non-negative")
    base = _soften_mask(alpha, radius=0)
    image = Image.fromarray(np.uint8(base * 255))
    if dilation_pixels:
        image = image.filter(ImageFilter.MaxFilter(2 * dilation_pixels + 1))
    if feather_pixels:
        image = image.filter(ImageFilter.GaussianBlur(radius=feather_pixels))
    return np.asarray(image, dtype=np.float32) / 255.0


def _normalized_alpha(alpha: np.ndarray) -> np.ndarray:
    raw = np.nan_to_num(
        np.asarray(alpha, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
    )
    if raw.max(initial=0.0) > 1.0:
        raw = raw / 255.0
    return np.clip(raw, 0.0, 1.0)


def _connected_components_8(
    support: np.ndarray,
    seed: np.ndarray,
    *,
    prefer_cv2: bool = True,
) -> tuple[np.ndarray, list[dict[str, int]], str]:
    """Label an eight-connected binary mask with an optional OpenCV fast path.

    The Python implementation is intentionally retained for minimal installs,
    but a production-size portrait contains more than one hundred thousand
    pixels and must not pay for a Python deque visit per pixel during avatar
    preparation.  OpenCV is already an optional dependency of the GrabCut
    fallback, so use its native connected-component implementation when it is
    available.
    """

    support = np.ascontiguousarray(support, dtype=np.uint8)
    seed = np.asarray(seed, dtype=bool)
    if prefer_cv2:
        try:
            import cv2

            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                support,
                connectivity=8,
                ltype=cv2.CV_32S,
            )
            seed_counts = np.bincount(
                labels[seed],
                minlength=count,
            )
            components = [
                {
                    "label": label,
                    "pixels": int(stats[label, cv2.CC_STAT_AREA]),
                    "seed_pixels": int(seed_counts[label]),
                }
                for label in range(1, count)
            ]
            return labels, components, "opencv"
        except Exception:
            # OpenCV is optional.  A missing/broken local build must preserve
            # the conservative functional fallback instead of breaking mask
            # preparation entirely.
            pass

    height, width = support.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components: list[dict[str, int]] = []
    label = 0
    for start_y in range(height):
        for start_x in range(width):
            if not support[start_y, start_x] or labels[start_y, start_x] != 0:
                continue
            label += 1
            labels[start_y, start_x] = label
            queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
            size = 0
            seed_pixels = 0
            while queue:
                y, x = queue.popleft()
                size += 1
                seed_pixels += int(seed[y, x])
                for yy in range(max(0, y - 1), min(height, y + 2)):
                    for xx in range(max(0, x - 1), min(width, x + 2)):
                        if support[yy, xx] and labels[yy, xx] == 0:
                            labels[yy, xx] = label
                            queue.append((yy, xx))
            components.append(
                {"label": label, "pixels": size, "seed_pixels": seed_pixels}
            )
    return labels, components, "python"


def _primary_subject_alpha(
    alpha: np.ndarray,
    *,
    prefer_cv2: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Keep confident subject components while removing only tiny islands.

    BiRefNet occasionally leaves low-confidence foreground islands in otherwise
    static border strips.  V3 labels the same conservative 0.10 support used by
    the latent lock/composite policy with eight-connectivity.  The dominant
    component is always retained; additional confident components large enough
    to be a detached hand, microphone or cable bundle are retained as well.
    Only tiny seeded islands are removed.  This fail-safe preference spends
    tokens rather than silently cutting a legitimate foreground object, then
    restores a four-pixel soft edge before later dilation.  This is avatar
    preparation work and is never counted in online TTFF.
    """

    normalized = _normalized_alpha(alpha)
    support = normalized >= 0.10
    seed = normalized >= 0.55
    labels, components, component_backend = _connected_components_8(
        support,
        seed,
        prefer_cv2=prefer_cv2,
    )

    seeded = [item for item in components if int(item["seed_pixels"]) > 0]
    if not seeded:
        return np.zeros_like(normalized), {
            "status": "fallback_full_frame",
            "reason": "no confident connected subject seed",
            "component_count": len(components),
            "removed_component_count": len(components),
            "retained_pixels": 0,
            "removed_pixels": int(support.sum()),
            "component_backend": component_backend,
        }
    primary = max(seeded, key=lambda item: int(item["pixels"]))
    # About 0.1% of the image (at least 64 pixels), with a small relative
    # floor, rejects the observed tiny BiRefNet speckles while preserving
    # independently segmented hands/accessories.  Keeping a questionable
    # component is the quality-safe outcome: the indexed selector may then
    # choose a larger bucket or fall back to full-frame execution.
    secondary_min_pixels = max(
        64,
        int(np.ceil(normalized.size * 0.001)),
        int(np.ceil(int(primary["pixels"]) * 0.002)),
    )
    retained = [
        item
        for item in seeded
        if item is primary or int(item["pixels"]) >= secondary_min_pixels
    ]
    retained_labels = np.asarray(
        [int(item["label"]) for item in retained], dtype=labels.dtype
    )
    retained_support = np.isin(labels, retained_labels)
    # Recover the original soft matte immediately around the confident body.
    expanded = Image.fromarray(np.uint8(retained_support) * 255).filter(
        ImageFilter.MaxFilter(9)
    )
    expanded_support = np.asarray(expanded, dtype=np.uint8) > 0
    cleaned = normalized * expanded_support
    retained_pixels = int(retained_support.sum())
    removed_pixels = int(support.sum()) - retained_pixels
    return cleaned, {
        "status": "ready",
        "reason": None,
        "component_count": len(components),
        "retained_component_count": len(retained),
        "removed_component_count": max(len(components) - len(retained), 0),
        "retained_pixels": retained_pixels,
        "removed_pixels": max(removed_pixels, 0),
        "subject_seed_pixels": sum(int(item["seed_pixels"]) for item in retained),
        "secondary_component_min_pixels": secondary_min_pixels,
        "retained_component_pixels": [int(item["pixels"]) for item in retained],
        "removed_component_pixels": [
            int(item["pixels"]) for item in components if item not in retained
        ],
        "component_backend": component_backend,
    }


def _mask_profile_analysis(
    alpha: np.ndarray,
    *,
    profile: str | None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, object]]:
    """Normalize and analyze one mask exactly once for a profile build."""

    raw = np.asarray(alpha, dtype=np.float32)
    if raw.ndim != 2 or not raw.size:
        return None, None, {
            "status": "fallback_full_frame",
            "reason": "mask must be a non-empty 2D array",
            "coverage": 0.0,
        }
    finite = bool(np.isfinite(raw).all())
    normalized = _normalized_alpha(raw)
    # Use the same 8-bit semantic representation for diagnostics and mask
    # construction so the retained component cannot diverge at a threshold.
    semantic = _soften_mask(normalized, radius=0)
    coverage = float((normalized >= 0.10).mean())
    if not finite:
        status, reason = "fallback_full_frame", "mask contains non-finite values"
    elif coverage < 0.02:
        status, reason = "fallback_full_frame", "foreground coverage is below 2%"
    elif coverage > 0.985:
        status, reason = "fallback_full_frame", "foreground coverage exceeds 98.5%"
    else:
        status, reason = "ready", None
    result: dict[str, object] = {
        "status": status,
        "reason": reason,
        "coverage": coverage,
    }
    subject = None
    if profile in {"border_strip_v3", "indexed_compute_v4"} and status == "ready":
        subject, component_diagnostics = _primary_subject_alpha(semantic)
        result.update(component_diagnostics)
        cleaned_coverage = float((subject >= 0.10).mean())
        result["cleaned_coverage"] = cleaned_coverage
        if cleaned_coverage < 0.02:
            result["status"] = "fallback_full_frame"
            result["reason"] = "connected subject coverage is below 2%"
        elif cleaned_coverage > 0.985:
            result["status"] = "fallback_full_frame"
            result["reason"] = "connected subject coverage exceeds 98.5%"
    return semantic, subject, result


def mask_profile_diagnostics(
    alpha: np.ndarray,
    *,
    profile: str | None = None,
) -> dict[str, object]:
    """Return a fail-closed quality gate for latent background operations.

    A visually imperfect matte can still be useful for RGB feathering, but an
    empty or nearly full accidental mask must never freeze most of the latent
    as background.  Suspicious inputs therefore fall back to full-frame
    generation rather than trying to infer a replacement foreground online.
    """

    return _mask_profile_analysis(alpha, profile=profile)[2]


def build_mask_profiles(
    alpha: np.ndarray,
    *,
    profile: str,
) -> dict[str, np.ndarray]:
    profiles, _ = build_mask_profiles_with_diagnostics(alpha, profile=profile)
    return profiles


def build_mask_profiles_with_diagnostics(
    alpha: np.ndarray,
    *,
    profile: str,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build distinct semantic, compute, lock and composite masks.

    A single aggressive mask is a poor fit for all four jobs.  ``semantic``
    preserves the matting edge, ``compute`` is a motion-safe envelope used for
    ROI selection, ``lock`` defines where latent denoising remains unfrozen,
    and ``composite`` feathers the generated person back over the exact input
    background.  All arrays stay full resolution and in ``[0, 1]``.
    """

    semantic, subject, diagnostics = _mask_profile_analysis(alpha, profile=profile)
    if semantic is None:
        raise ValueError("mask must be a non-empty 2D array")
    if profile == "semantic_v1":
        return (
            {
                "semantic": semantic,
                "compute": semantic,
                "lock": semantic,
                "composite": semantic,
            },
            diagnostics,
        )
    if profile not in {"motion_safe_v2", "border_strip_v3", "indexed_compute_v4"}:
        raise ValueError(f"unknown mask profile: {profile!r}")

    if diagnostics["status"] != "ready":
        safe = np.ones_like(semantic, dtype=np.float32)
        return (
            {
                "semantic": safe,
                "compute": safe,
                "lock": safe,
                "composite": safe,
            },
            diagnostics,
        )

    if profile == "indexed_compute_v4":
        if subject is None:
            raise RuntimeError("indexed_compute_v4 subject analysis was not produced")
        # This is intentionally a more aggressive experiment than P.  The
        # compute and latent-lock masks share a three-pixel safety dilation so
        # every protected token fits one fixed non-rectangular compile bucket;
        # the final RGB composite retains the wider feather used by v2/v3.
        compute_and_lock = _dilate_and_feather(
            subject,
            dilation_pixels=3,
            feather_pixels=1.0,
        )
        composite = _dilate_and_feather(
            subject,
            dilation_pixels=8,
            feather_pixels=6.0,
        )
        diagnostics = dict(diagnostics)
        diagnostics.update({
            "experimental_edge_risk": True,
            "compute_dilation_pixels": 3,
            "lock_dilation_pixels": 3,
            "composite_dilation_pixels": 8,
            "token_support_threshold": 0.10,
        })
        return (
            {
                "semantic": subject,
                "compute": compute_and_lock,
                "lock": compute_and_lock.copy(),
                "composite": composite,
            },
            diagnostics,
        )

    if profile == "border_strip_v3":
        if subject is None:
            raise RuntimeError("border_strip_v3 subject analysis was not produced")
        compute = _dilate_and_feather(
            subject,
            dilation_pixels=4,
            feather_pixels=1.0,
        )
        lock = _dilate_and_feather(
            subject,
            dilation_pixels=16,
            feather_pixels=3.0,
        )
        composite = _dilate_and_feather(
            subject,
            dilation_pixels=8,
            feather_pixels=6.0,
        )
        return (
            {
                "semantic": subject,
                "compute": compute,
                "lock": lock,
                "composite": composite,
            },
            diagnostics,
        )

    # Keep an uncertainty band around hair, earphone cords, hands and shoulders.
    # The compute mask plus the ROI selector's 16-pixel token halo retains a
    # 32-pixel envelope, while the latent lock independently retains 24 pixels.
    # These costs occur during avatar preparation and do not enter TTFF.
    compute = _dilate_and_feather(
        semantic,
        dilation_pixels=16,
        feather_pixels=2.0,
    )
    lock = _dilate_and_feather(
        semantic,
        dilation_pixels=24,
        feather_pixels=4.0,
    )
    composite = _dilate_and_feather(
        semantic,
        dilation_pixels=8,
        feather_pixels=6.0,
    )
    return (
        {
            "semantic": semantic,
            "compute": compute,
            "lock": lock,
            "composite": composite,
        },
        diagnostics,
    )


def _full_frame_mask(width: int, height: int) -> np.ndarray:
    return np.ones((height, width), dtype=np.float32)


def _grabcut_mask(image: Image.Image) -> np.ndarray:
    try:
        import cv2
    except Exception:
        return _full_frame_mask(image.width, image.height)

    rgb = np.asarray(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    margin_x = max(int(w * 0.04), 1)
    margin_y = max(int(h * 0.03), 1)
    rect = (margin_x, margin_y, max(w - 2 * margin_x, 1), max(h - 2 * margin_y, 1))
    labels = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, labels, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
        alpha = np.where(
            (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 1.0, 0.0
        ).astype(np.float32)
        if alpha.mean() < 0.01:
            return _full_frame_mask(w, h)
        return _soften_mask(alpha)
    except Exception:
        return _full_frame_mask(w, h)


def _birefnet_mask(image: Image.Image, model_dir: Path, device: str) -> np.ndarray:
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    transform = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    sample = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.float16, enabled=device.startswith("cuda")
    ):
        output = model(sample)
        if isinstance(output, (tuple, list)):
            output = output[-1]
        elif hasattr(output, "logits"):
            output = output.logits
        alpha = output.sigmoid()[0, 0].float().cpu().numpy()
    del model, sample, output
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    alpha = np.asarray(
        Image.fromarray(np.uint8(alpha * 255)).resize(
            image.size, Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    return _soften_mask(alpha)


def _full_frame_roi(
    *,
    width: int,
    height: int,
    token_height: int,
    token_width: int,
    strategy: str,
    reason: str,
    diagnostics: dict[str, object] | None = None,
) -> RoiSelection:
    details = dict(diagnostics or {})
    details.update(
        {
            "strategy": strategy,
            "fallback": True,
            "fallback_reason": reason,
            "selected_savings_ratio": 0.0,
            "lock_support_covered": True,
        }
    )
    return RoiSelection(
        0,
        0,
        width,
        height,
        token_height,
        token_width,
        1.0,
        True,
        details,
    )


def _border_strip_roi(
    compute_alpha: np.ndarray,
    lock_alpha: np.ndarray,
    *,
    width: int,
    height: int,
    mask_diagnostics: dict[str, object] | None,
) -> RoiSelection:
    """Select a fixed rectangular bucket by removing safe outer token strips.

    Every cropped row/column must be high-confidence background for both the
    cleaned compute envelope and the latent lock support.  Person contact is
    handled per edge: a left-edge portrait keeps full left extent while a safe
    top strip may still be removed.  Only existing V2 buckets are allowed.
    """

    buckets = ROI_BUCKETS_V2.get((width, height))
    if not buckets:
        full_h = height // PATCH_STRIDE
        full_w = width // PATCH_STRIDE
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="fixed_bucket_unavailable",
        )
    full_h, full_w = buckets[-1]
    base_diagnostics: dict[str, object] = {
        "minimum_savings_ratio": BORDER_STRIP_MIN_SAVINGS,
        "full_token_height": full_h,
        "full_token_width": full_w,
    }
    if not isinstance(mask_diagnostics, dict) or mask_diagnostics.get("status") != "ready":
        reason = "abnormal_mask"
        if isinstance(mask_diagnostics, dict) and mask_diagnostics.get("reason"):
            reason = f"abnormal_mask:{mask_diagnostics['reason']}"
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason=reason,
            diagnostics=base_diagnostics,
        )

    def resized(mask: np.ndarray) -> np.ndarray:
        image = Image.fromarray(np.uint8(np.clip(mask, 0, 1) * 255))
        return np.asarray(
            image.resize((width, height), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    compute = resized(compute_alpha)
    lock = resized(lock_alpha)
    if compute.shape != (height, width) or lock.shape != (height, width):
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="mask_shape_mismatch",
            diagnostics=base_diagnostics,
        )

    def cell_fraction(binary: np.ndarray) -> np.ndarray:
        return binary.reshape(
            full_h, PATCH_STRIDE, full_w, PATCH_STRIDE
        ).mean(axis=(1, 3))

    occupancy = cell_fraction(compute >= 0.10)
    uncertainty = cell_fraction((compute > 0.02) & (compute < 0.98))
    lock_support = cell_fraction(lock >= 0.10) > 0.0
    compute_support = (occupancy >= 0.01) | (uncertainty >= 0.02)
    protected = compute_support | lock_support
    ys, xs = np.where(protected)
    if not len(xs):
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="empty_token_support",
            diagnostics=base_diagnostics,
        )

    compute_ys, compute_xs = np.where(compute_support)
    edge_touch = {
        "top": bool(len(compute_ys) and np.any(compute_ys == 0)),
        "bottom": bool(len(compute_ys) and np.any(compute_ys == full_h - 1)),
        "left": bool(len(compute_xs) and np.any(compute_xs == 0)),
        "right": bool(len(compute_xs) and np.any(compute_xs == full_w - 1)),
    }
    safe_strips = {
        "top": int(ys.min()),
        "bottom": int(full_h - 1 - ys.max()),
        "left": int(xs.min()),
        "right": int(full_w - 1 - xs.max()),
    }
    required_y0 = max(safe_strips["top"] - BORDER_STRIP_EDGE_HALO["top"], 0)
    required_y1 = min(
        full_h - safe_strips["bottom"] + BORDER_STRIP_EDGE_HALO["bottom"],
        full_h,
    )
    required_x0 = max(safe_strips["left"] - BORDER_STRIP_EDGE_HALO["left"], 0)
    required_x1 = min(
        full_w - safe_strips["right"] + BORDER_STRIP_EDGE_HALO["right"],
        full_w,
    )
    need_h = required_y1 - required_y0
    need_w = required_x1 - required_x0
    candidates = [
        (candidate_h, candidate_w)
        for candidate_h, candidate_w in buckets
        if candidate_h >= need_h and candidate_w >= need_w
    ]
    diagnostics = {
        **base_diagnostics,
        "edge_touch": edge_touch,
        "safe_background_tokens": safe_strips,
        "halo_tokens": dict(BORDER_STRIP_EDGE_HALO),
        "required_token_bounds": [
            required_y0,
            required_x0,
            required_y1,
            required_x1,
        ],
        "compute_active_tokens": int(compute_support.sum()),
        "lock_active_tokens": int(lock_support.sum()),
    }
    if not candidates:
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="required_fixed_bucket_unavailable",
            diagnostics=diagnostics,
        )
    bucket_h, bucket_w = candidates[0]

    def aligned_start(required_start: int, required_end: int, bucket: int, full: int) -> int:
        minimum = max(0, required_end - bucket)
        maximum = min(required_start, full - bucket)
        if minimum > maximum:
            raise ValueError("ROI bucket cannot contain its aligned safety envelope")
        centered = (required_start + required_end - bucket) // 2
        return min(max(centered, minimum), maximum)

    try:
        crop_y0 = aligned_start(required_y0, required_y1, bucket_h, full_h)
        crop_x0 = aligned_start(required_x0, required_x1, bucket_w, full_w)
    except ValueError:
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="fixed_bucket_alignment_failed",
            diagnostics=diagnostics,
        )
    crop_y1 = crop_y0 + bucket_h
    crop_x1 = crop_x0 + bucket_w
    lock_y, lock_x = np.where(lock_support)
    lock_covered = bool(
        len(lock_x)
        and lock_y.min() >= crop_y0
        and lock_y.max() < crop_y1
        and lock_x.min() >= crop_x0
        and lock_x.max() < crop_x1
    )
    candidate_savings = 1.0 - (
        bucket_h * bucket_w / float(full_h * full_w)
    )
    diagnostics.update(
        {
            "candidate_token_height": bucket_h,
            "candidate_token_width": bucket_w,
            "candidate_savings_ratio": candidate_savings,
            "lock_support_covered": lock_covered,
        }
    )
    if not lock_covered:
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="lock_support_outside_candidate",
            diagnostics=diagnostics,
        )
    if candidate_savings + 1e-12 < BORDER_STRIP_MIN_SAVINGS:
        return _full_frame_roi(
            width=width,
            height=height,
            token_height=full_h,
            token_width=full_w,
            strategy="border_strip_v3",
            reason="candidate_savings_below_12.5_percent",
            diagnostics=diagnostics,
        )
    diagnostics.update(
        {
            "fallback": False,
            "fallback_reason": None,
            "selected_savings_ratio": candidate_savings,
            "cropped_token_rows_top": crop_y0,
            "cropped_token_rows_bottom": full_h - crop_y1,
            "cropped_token_columns_left": crop_x0,
            "cropped_token_columns_right": full_w - crop_x1,
        }
    )
    return RoiSelection(
        crop_x0 * PATCH_STRIDE,
        crop_y0 * PATCH_STRIDE,
        crop_x1 * PATCH_STRIDE,
        crop_y1 * PATCH_STRIDE,
        bucket_h,
        bucket_w,
        1.0 - candidate_savings,
        False,
        diagnostics,
    )


def choose_roi(
    alpha: np.ndarray,
    *,
    width: int,
    height: int,
    halo_cells: int = 2,
    threshold: float = 0.10,
    strategy: str = "paired_bucket_v1",
    lock_alpha: np.ndarray | None = None,
    mask_diagnostics: dict[str, object] | None = None,
) -> RoiSelection:
    if strategy == "border_strip_v3":
        return _border_strip_roi(
            alpha,
            alpha if lock_alpha is None else lock_alpha,
            width=width,
            height=height,
            mask_diagnostics=mask_diagnostics,
        )
    alpha_img = Image.fromarray(np.uint8(np.clip(alpha, 0, 1) * 255))
    resized = np.asarray(
        alpha_img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0
    ys, xs = np.where(resized >= threshold)
    buckets = ROI_BUCKETS.get((width, height))
    if buckets is None:
        buckets = ((height // PATCH_STRIDE, width // PATCH_STRIDE),)
    full_h, full_w = buckets[-1]
    if strategy not in {"paired_bucket_v1", "independent_bucket_v2"}:
        raise ValueError(f"unknown ROI strategy: {strategy!r}")
    v2_buckets = ROI_BUCKETS_V2.get((width, height))
    if strategy == "independent_bucket_v2" and v2_buckets is not None:
        full_h, full_w = v2_buckets[-1]
    if not len(xs):
        return RoiSelection(0, 0, width, height, full_h, full_w, 1.0, True)

    # Express the required envelope in the same aligned token coordinates used
    # by runtime.roi_token_bounds.  Centering an unaligned pixel crop and then
    # flooring it at runtime can otherwise shift the actual crop by 15 pixels
    # and clip the right/bottom safety margin.
    required_x0 = max(int(xs.min()) // PATCH_STRIDE - halo_cells, 0)
    required_y0 = max(int(ys.min()) // PATCH_STRIDE - halo_cells, 0)
    required_x1 = min(int(xs.max()) // PATCH_STRIDE + 1 + halo_cells, full_w)
    required_y1 = min(int(ys.max()) // PATCH_STRIDE + 1 + halo_cells, full_h)
    need_w = required_x1 - required_x0
    need_h = required_y1 - required_y0
    if strategy == "independent_bucket_v2" and v2_buckets is not None:
        bucket_h, bucket_w = v2_buckets[-1]
        for candidate_h, candidate_w in v2_buckets:
            if candidate_h >= need_h and candidate_w >= need_w:
                bucket_h, bucket_w = candidate_h, candidate_w
                break
    else:
        bucket_h, bucket_w = buckets[-1]
        for candidate_h, candidate_w in buckets:
            if candidate_h >= need_h and candidate_w >= need_w:
                bucket_h, bucket_w = candidate_h, candidate_w
                break

    def aligned_start(required_start: int, required_end: int, bucket: int, full: int) -> int:
        minimum = max(0, required_end - bucket)
        maximum = min(required_start, full - bucket)
        if minimum > maximum:
            raise ValueError("ROI bucket cannot contain its aligned safety envelope")
        centered = (required_start + required_end - bucket) // 2
        return min(max(centered, minimum), maximum)

    crop_token_x0 = aligned_start(required_x0, required_x1, bucket_w, full_w)
    crop_token_y0 = aligned_start(required_y0, required_y1, bucket_h, full_h)
    crop_x0 = crop_token_x0 * PATCH_STRIDE
    crop_y0 = crop_token_y0 * PATCH_STRIDE
    crop_x1 = crop_x0 + bucket_w * PATCH_STRIDE
    crop_y1 = crop_y0 + bucket_h * PATCH_STRIDE
    coverage = (bucket_h * bucket_w) / float(full_h * full_w)
    return RoiSelection(
        crop_x0,
        crop_y0,
        crop_x1,
        crop_y1,
        bucket_h,
        bucket_w,
        coverage,
        bucket_h == full_h and bucket_w == full_w,
    )


def overlay_image(image: Image.Image, alpha: np.ndarray) -> Image.Image:
    rgb = np.asarray(image, dtype=np.float32)
    a = np.clip(alpha[..., None], 0.0, 1.0)
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    mixed = rgb * (1.0 - 0.38 * a) + red * (0.38 * a)
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 255)))


class MaskManager:
    def __init__(self, root: str | Path, model_dir: str | Path):
        self.root = Path(root)
        self.model_dir = Path(model_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _record_path(self, avatar_id: str) -> Path:
        return self.root / avatar_id / "metadata.json"

    def _save_record(self, record: MaskRecord) -> None:
        path = self._record_path(record.avatar_id)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)

    def get(self, avatar_id: str) -> MaskRecord | None:
        path = self._record_path(avatar_id)
        if not path.exists():
            return None
        return MaskRecord(**json.loads(path.read_text(encoding="utf-8")))

    def prepare(self, source: str | Path, *, device: str = "cuda:1") -> MaskRecord:
        started = time.perf_counter()
        image = normalized_rgb(Image.open(source))
        image_sha = hashlib.sha256(image.tobytes()).hexdigest()
        avatar_id = mask_cache_key(image)[:24]
        directory = self.root / avatar_id
        directory.mkdir(parents=True, exist_ok=True)
        existing = self.get(avatar_id)
        if existing and existing.status == "ready":
            return existing

        original_path = directory / "original.png"
        auto_path = directory / "auto.png"
        edited_path = directory / "edited.png"
        overlay_path = directory / "overlay.jpg"
        image.save(original_path)
        method = "birefnet"
        error = None
        try:
            if not self.model_dir.exists():
                raise FileNotFoundError(f"BiRefNet snapshot not found: {self.model_dir}")
            alpha = _birefnet_mask(image, self.model_dir, device)
        except Exception as exc:
            error = str(exc)
            method = "grabcut"
            alpha = _grabcut_mask(image)
            if np.all(alpha >= 0.999):
                method = "full_frame_fallback"

        mask_u8 = np.uint8(np.clip(alpha, 0, 1) * 255)
        Image.fromarray(mask_u8).save(auto_path)
        Image.fromarray(mask_u8).save(edited_path)
        overlay_image(image, alpha).save(overlay_path, quality=90)
        record = MaskRecord(
            avatar_id=avatar_id,
            image_sha256=image_sha,
            model_id=BIREFNET_MODEL_ID,
            model_revision=BIREFNET_REVISION,
            method=method,
            status="ready",
            revision=0,
            width=image.width,
            height=image.height,
            coverage=float((alpha >= 0.1).mean()),
            prepare_ms=round((time.perf_counter() - started) * 1000, 3),
            original_path=str(original_path),
            auto_mask_path=str(auto_path),
            edited_mask_path=str(edited_path),
            overlay_path=str(overlay_path),
            error=error,
        )
        self._save_record(record)
        return record

    def update(self, avatar_id: str, mask: Image.Image, expected_revision: int) -> MaskRecord:
        with self._lock:
            record = self.get(avatar_id)
            if record is None:
                raise KeyError(avatar_id)
            if record.revision != expected_revision:
                raise ValueError(
                    f"mask revision mismatch: expected {expected_revision}, current {record.revision}"
                )
            alpha_img = mask.convert("L").resize((record.width, record.height), Image.Resampling.BILINEAR)
            alpha = _soften_mask(np.asarray(alpha_img, dtype=np.float32) / 255.0)
            alpha_u8 = np.uint8(alpha * 255)
            Image.fromarray(alpha_u8).save(record.edited_mask_path)
            original = Image.open(record.original_path).convert("RGB")
            overlay_image(original, alpha).save(record.overlay_path, quality=90)
            record.revision += 1
            record.coverage = float((alpha >= 0.1).mean())
            self._save_record(record)
            return record

    def reset(self, avatar_id: str, expected_revision: int) -> MaskRecord:
        record = self.get(avatar_id)
        if record is None:
            raise KeyError(avatar_id)
        return self.update(
            avatar_id,
            Image.open(record.auto_mask_path).convert("L"),
            expected_revision,
        )


def load_alpha(record: MaskRecord) -> np.ndarray:
    return np.asarray(Image.open(record.edited_mask_path).convert("L"), dtype=np.float32) / 255.0


def accepted_resolutions() -> Iterable[tuple[int, int]]:
    return ROI_BUCKETS.keys()
