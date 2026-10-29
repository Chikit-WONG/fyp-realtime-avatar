"""KV anchor rebase for the listening-to-speech splice.

Experiment (default off, ``LIVEACT_KV_ANCHOR_REBASE=1``): when speech is
spliced into a stream that has been generating listening frames ahead of
the viewer, the self-attention cache's recent *raw* slots describe poses
the viewer has not seen yet (and, with the gateway cap, never will).
Rebasing copies the raw K/V window that ends at the last latent the
viewer will actually see into the slots immediately before the speech
stage writes, so the audio-conditioned step continues from the shown
pose instead of the generated head.

The compressed slots (2-3 in the post-compression layout) are left
untouched on purpose: they summarise older history that the viewer has
normally already seen, and a single frame's K/V is not a valid summary.

Slot bookkeeping mirrors ``compact_kv_memory``: before a compressing
stage, slots [2, 7) and [7, 12) collapse into slots 2 and 3, slots 12-13
move to 4-5 and any spill past latent 14 lands at slot 6 onward.
"""

from __future__ import annotations

import os
import math

# Post-compression layout: slots 0-1 are the earliest anchor history and
# 2-3 are compressed summaries.  Rebasing never rewrites those.
FIRST_RAW_SLOT = 4
DEFAULT_WINDOW = 6
# Learned compression reads slots [7, 12) as one summary. A rebase that
# lands inside that band sits next to unrebased neighbors, and the next
# fold mixes the two timelines into every later frame.
COMPRESS_SOURCE_START = 7
COMPRESS_SOURCE_END = 12
# compact_kv_memory moves 12/13 to 4/5 and the optional spill 14 to 6.
# All three bypass summary compression; flex steady4 needs the spill.
FOLD_RAW_SLOTS = (12, 13, 14)
# Flex compression keeps this many raw latents (slots 4-5, plus a spill
# only until the next write). A dynamic 4-latent stage is longer than
# that tail; asking for it returns "not resident" and the mouth continues
# from a pose the viewer has not reached.
RAW_TAIL_LATENTS = 2


def enabled() -> bool:
    return os.environ.get("LIVEACT_KV_ANCHOR_REBASE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def resolve_anchor_frame(candidate, kept_seconds, *, consumed_seconds=None,
                         min_frame=0, preferred_frame=None, fps=20, stride=4):
    """Agree on one complete latent at the PCM truncate transaction.

    A real consumed boundary replaces the gateway's worst-case stage guess.
    Never select a latent beyond retained PCM or before already committed JPEGs.
    """
    kept = float(kept_seconds)
    if not math.isfinite(kept) or kept < 0:
        raise ValueError('invalid retained audio duration')
    last = math.ceil(kept * fps - 1e-9) - 1
    cap = (last // stride) * stride
    minimum = max(0, int(min_frame))
    if cap < minimum:
        return None
    desired = max(minimum, int(candidate))
    if consumed_seconds is not None:
        consumed = float(consumed_seconds)
        if not math.isfinite(consumed) or consumed < 0:
            raise ValueError('invalid consumed audio boundary')
        committed = math.ceil(consumed * fps - 1e-9) - 1
        if cap < committed:
            return None
        desired = max(minimum, committed,
                      int(preferred_frame) if preferred_frame is not None else desired)
    aligned = ((desired + stride - 1) // stride) * stride
    return min(aligned, cap)


def latent_for_frame(frame_index: int, temporal_stride: int = 4) -> int:
    """Map an emitted frame index to its generating latent index.

    Latent 0 emits frame 0 only; latent ``g > 0`` emits frames
    ``(g - 1) * stride + 1 .. g * stride`` (see ChunkPlan output ranges),
    so the last frame of latent ``g`` is ``g * stride``.
    """
    frame_index = int(frame_index)
    if frame_index <= 0:
        return 0
    return (frame_index - 1) // int(temporal_stride) + 1


class SlotTracker:
    """Track which absolute latent currently occupies each raw cache slot."""

    def __init__(self) -> None:
        self.latent_slot: dict[int, int] = {}
        self.slot_latent: dict[int, int | None] = {}

    def note_stage(self, stage) -> None:
        """Record a stage's cache writes; call before its denoise runs."""
        if stage.compress_before:
            self._apply_compression(int(stage.cache_valid_before_latents))
        write = stage.cache_write_latents
        generated = stage.generated_latents
        for offset in range(write.length):
            slot = write.start + offset
            latent = generated.start + offset
            previous = self.slot_latent.get(slot)
            if previous is not None and self.latent_slot.get(previous) == slot:
                del self.latent_slot[previous]
            self.slot_latent[slot] = latent
            self.latent_slot[latent] = slot

    def _apply_compression(self, valid_before: int) -> None:
        old = dict(self.slot_latent)
        new: dict[int, int | None] = {0: old.get(0), 1: old.get(1), 2: None, 3: None}
        new[4] = old.get(12)
        new[5] = old.get(13)
        slot = 6
        for source in range(14, max(14, valid_before)):
            new[slot] = old.get(source)
            slot += 1
        self.slot_latent = new
        self.latent_slot = {
            latent: slot for slot, latent in new.items() if latent is not None
        }

    def plan_rebase(self, anchor_latent: int, stage, window: int = DEFAULT_WINDOW):
        """Plan copies that end the raw history at ``anchor_latent``.

        Returns ``{"copies": [(source_slot, target_slot)], "latents":
        [latent, ...]}`` where targets are the raw slots immediately
        before the stage's write slot, or ``None`` when any source
        latent's raw K/V is no longer resident (already compressed or
        overwritten).  ``copies`` is empty when history already ends at
        the anchor.
        """
        write_slot = int(stage.cache_write_latents.start)
        width = min(int(window), write_slot - FIRST_RAW_SLOT, int(anchor_latent) + 1)
        if width <= 0:
            return None
        latents = [int(anchor_latent) - width + 1 + index for index in range(width)]
        copies = []
        for index, latent in enumerate(latents):
            source = self.latent_slot.get(latent)
            if source is None:
                return None
            target = write_slot - width + index
            if source != target:
                copies.append((source, target))
        return {"copies": copies, "latents": latents}

    def plan_rebase_precompress(self, anchor_latent: int, stage,
                                pre_compression_latent_slot, window: int = 2):
        """Plan copies for a compressing stage whose cache has not folded yet.

        Compression moves the last raw slots into the short-term slots
        behind the write slot (slots 12-13 land at 4-5 in the 14-slot
        layout; a 15-slot flex cache also spills slot 14 to 6), so the
        anchor pair is written to the last two pre-compression raw slots
        and the stage's own forward folds it into place.  Only the pair
        is placed; the summaries stay as generated.  Returns the same
        plan shape as :meth:`plan_rebase`, or ``None`` when a source
        latent is not resident in the pre-compression map.
        """
        if not stage.compress_before:
            return None
        valid_before = int(stage.cache_valid_before_latents)
        latents = [int(anchor_latent) - int(window) + 1 + index
                   for index in range(int(window))]
        copies = []
        for index, latent in enumerate(latents):
            source = pre_compression_latent_slot.get(latent)
            if source is None:
                return None
            target = valid_before - int(window) + index
            if source != target:
                copies.append((source, target))
        return {"copies": copies, "latents": latents}

    def commit_rebase(self, plan, stage) -> None:
        """Update bookkeeping after ``plan`` was applied for ``stage``.

        Call after :meth:`note_stage` has established this stage's logical
        post-compression layout, and after the physical copies succeeded.
        """
        write_slot = int(stage.cache_write_latents.start)
        latents = plan["latents"]
        first_target = write_slot - len(latents)
        for target in range(first_target, write_slot):
            previous = self.slot_latent.get(target)
            if previous is not None and self.latent_slot.get(previous) == target:
                del self.latent_slot[previous]
        for index, latent in enumerate(latents):
            target = first_target + index
            self.slot_latent[target] = latent
            self.latent_slot[latent] = target


def plan_for_anchor(tracker, anchor_latent: int, stage, *,
                    precompress: bool = False, pre_slots=None):
    """Plan a rebase ending exactly at the agreed ``anchor_latent``.

    The window is the post-compression raw tail, not the current stage
    size: a runtime burst may be 1, 2 or 4 latents, but only two raw
    latents survive every fold. Candidates older than that tail are
    already summaries. Returns ``(resolved_latent, plan)`` or
    ``(None, None)`` when nothing in the tail is resident.
    """
    anchor_latent = int(anchor_latent)
    window = RAW_TAIL_LATENTS
    resident = (pre_slots or {}) if precompress else tracker.latent_slot
    for candidate in (anchor_latent,):
        # note_stage records writes before denoising; they are not history yet.
        if candidate >= int(stage.generated_latents.start):
            continue
        slot = resident.get(candidate)
        # Slots 0-3 are the permanent prefix and the summaries. Copying
        # them would rewind to the start of the run, not the raw tail.
        if slot is not None and int(slot) < FIRST_RAW_SLOT:
            continue
        if precompress:
            plan = tracker.plan_rebase_precompress(
                candidate, stage, pre_slots or {}, window=window)
        else:
            plan = tracker.plan_rebase(candidate, stage, window=window)
        if plan is not None:
            return candidate, plan
    return None, None


def copies_preserve_compression(copies, compress_before: bool) -> bool:
    """True when applying ``copies`` will not poison the next summary.

    An empty copy is already aligned. A compressing stage may write the
    raw tail (including flex spill) moved intact onto slots 4-6. Other stages may
    write only the post-fold raw tail, below the summary source band.
    """
    if not copies:
        return True
    targets = [int(target) for _source, target in copies]
    if compress_before:
        return all(target in FOLD_RAW_SLOTS for target in targets)
    return all(target < COMPRESS_SOURCE_START for target in targets)


def anchor_prefetch_requires_fence(tracker, stage, anchor_frame):
    """Preview the next ring layout without changing the active tracker.

    Only an actionable, nonempty copy invalidates a prefetched prediction.
    Future, missing, deferred and already-aligned anchors do not mutate KV.
    """
    if anchor_frame is None:
        return False
    if tracker is None:
        return True  # Unknown ring state: preserve the conservative fence.
    anchor = latent_for_frame(anchor_frame)
    if anchor >= stage.generated_latents.start:
        return False
    preview = SlotTracker()
    preview.latent_slot = dict(tracker.latent_slot)
    preview.slot_latent = dict(tracker.slot_latent)
    pre_slots = dict(preview.latent_slot)
    preview.note_stage(stage)
    _resolved, plan = plan_for_anchor(
        preview, anchor, stage, precompress=stage.compress_before, pre_slots=pre_slots)
    return bool(plan and plan['copies']
                and copies_preserve_compression(plan['copies'], stage.compress_before))


def dual_anchor_at_boundary(tracker, stage, producer, main_cache, frame_len,
                            anchor_frame, *, prefetched=False, pre_slots=None):
    """Resolve the shared splice without invalidating an in-flight prediction."""
    if anchor_frame is None:
        return "none", None, None
    anchor = latent_for_frame(anchor_frame)
    if anchor >= stage.generated_latents.start:
        return "future", None, None
    resolved, plan = plan_for_anchor(
        tracker, anchor, stage, precompress=stage.compress_before, pre_slots=pre_slots)
    if plan is None:
        return "missing", None, None
    if not copies_preserve_compression(plan['copies'], stage.compress_before):
        return "deferred", resolved, plan
    if prefetched and plan['copies']:
        return "prefetched", None, None
    apply_dual_rebase(producer, main_cache, plan['copies'], frame_len)
    tracker.commit_rebase(plan, stage)
    return "applied", resolved, plan


def apply_dual_rebase(producer, main_cache, copies, frame_len, timeout=30):
    """Fence both owning CUDA streams before the next step0 submission.

    Auxiliary step0 KV is authoritative. GPU0's unused step0 cache must never
    be read or copied into it. A failed fence aborts before main-cache mutation.
    """
    if not copies:
        return 0
    producer.rebase_kv_async(copies).result(timeout=timeout)
    return apply_rebase({step: cache for step, cache in main_cache.items() if step != 0},
                        copies, frame_len)


def prepare_stage_anchor(tracker, stage, anchor_latent, kv_cache, frame_len):
    """Apply a producer anchor before its forward, using the main ring's rules.

    The actual cache has not compressed yet, although note_stage updates the
    logical map. Preserve the pre-fold source map for compressing stages.
    """
    pre_slots = dict(tracker.latent_slot)
    tracker.note_stage(stage)
    if anchor_latent is None:
        return "none", None
    resolved, plan = plan_for_anchor(
        tracker, anchor_latent, stage, precompress=stage.compress_before,
        pre_slots=pre_slots)
    if plan is None:
        return "missing", None
    if not copies_preserve_compression(plan["copies"], stage.compress_before):
        return "deferred", plan
    apply_rebase(kv_cache, plan["copies"], frame_len)
    tracker.commit_rebase(plan, stage)
    return "applied", plan


def apply_rebase(kv_cache, copies, frame_len: int) -> int:
    """Copy K/V (and FP8 scales) between slots in every step/layer cache.

    ``kv_cache`` maps denoise step -> layer -> cache dict, matching
    ``WanEngine.kv_cache``.  Returns the number of layer caches updated.
    Duck-typed tensor slices keep this testable without CUDA tensors.
    """
    if not copies:
        return 0
    updated = 0
    for step_cache in kv_cache.values():
        for layer_cache in step_cache.values():
            # Snapshot sources that another copy may overwrite, including swaps.
            targets = {int(target) for _source, target in copies}
            snapshots = {}
            for source, target in copies:
                if int(source) not in targets or source == target:
                    continue
                src = slice(int(source) * frame_len, (int(source) + 1) * frame_len)
                for name in ("k", "v", "k_scale", "v_scale"):
                    tensor = layer_cache.get(name)
                    if tensor is not None and (name, source) not in snapshots:
                        value = tensor[:, src]
                        snapshots[name, source] = (
                            value.clone() if hasattr(value, "clone") else value.copy())
            for source, target in copies:
                src = slice(int(source) * frame_len, (int(source) + 1) * frame_len)
                dst = slice(int(target) * frame_len, (int(target) + 1) * frame_len)
                for name in ("k", "v", "k_scale", "v_scale"):
                    tensor = layer_cache.get(name)
                    if tensor is not None:
                        tensor[:, dst] = snapshots.get((name, source), tensor[:, src])
            updated += 1
    return updated
