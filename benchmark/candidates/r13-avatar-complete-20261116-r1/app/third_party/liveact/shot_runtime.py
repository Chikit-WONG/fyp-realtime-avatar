"""Worker-side shot boundary adapter, installed beside demo.py without engine imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


def publish(path, hold, stage, stage_index, status, **extra):
    payload = {"command_id": hold.command_id, "relocation_version": 1,
               "relocation_status": status, "stage_index": stage_index,
               "first_index": int(stage.output_frames.start),
               "end_index": int(stage.output_frames.end), **extra}
    target = Path(path).with_name("stream_prompt_state.json")
    tmp = target.with_suffix(".shot.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(target)


def prepare_ahead(engine, static, variant, params, hold, stage_index, frames):
    try:
        _prepare_ahead(engine, static, variant, params, hold, stage_index, frames)
    except Exception as exc:
        hold.relocation_status = "failed"
        discard_preparation(static)
        path = params.get("stream_prompt_path")
        if path:
            target = Path(path).with_name("stream_prompt_state.json")
            tmp = target.with_suffix(".shot.tmp")
            try:
                tmp.write_text(json.dumps({"command_id": hold.command_id,
                    "relocation_version": 1, "relocation_status": "failed",
                    "stage_index": stage_index, "message": str(exc)}), encoding="utf-8")
                tmp.replace(target)
            except OSError:
                pass  # Preserve the preparation error; the run also fails.
        raise


def discard_preparation(static):
    pending = static.pop("_shot_prepared", None)
    close = getattr((pending or {}).get("iterator"), "close", None)
    if close is not None:
        close()


def is_prepared(static, command_id):
    pending = static.get("_shot_prepared")
    return bool(pending and pending["command_id"] == command_id
                and pending.get("prepared", {}).get("ready"))


def remember_frame(frames, stage_index, rgb):
    frames.update(stage_index=stage_index, rgb=rgb)
    window = frames.get("keyframe_window")
    if window is not None and window[0] <= stage_index < window[1]:
        frames.update(candidate_stage=stage_index, candidate_rgb=rgb)


def _prepare_ahead(engine, static, variant, params, hold, stage_index, frames):
    """Advance at most one reference forward per stage budget, without decode waits."""
    if not getattr(hold, "settling", False):
        discard_preparation(static)
        return
    if hold.settle_start_stage is None:
        hold.settle_start_stage = stage_index
    pending = static.get("_shot_prepared")
    if pending is not None and pending["command_id"] != hold.command_id:
        discard_preparation(static)
        pending = None
    if is_prepared(static, hold.command_id):
        return
    from shot_rebase import prepare_native_shot_steps, advance_native_shot
    if pending is None:
        snapshot = frames.copy()
        if getattr(hold, "reference", "generated") == "original":
            from shot_rebase import cond_image_to_rgb_u8
            original = static.get("_shot_original_static") or static
            source_stage, rgb = -1, cond_image_to_rgb_u8(original["cond_image"])
        else:
            start = max(getattr(hold, "motion_start_stage", None) or 0, hold.settle_start_stage - 2)
            candidates = [(snapshot.get("stage_index", -1), snapshot.get("rgb")),
                          (snapshot.get("candidate_stage", -1), snapshot.get("candidate_rgb"))]
            candidates = [(index, rgb) for index, rgb in candidates
                          if start <= index < hold.settle_start_stage and rgb is not None]
            if not candidates:
                return
            source_stage, rgb = max(candidates, key=lambda pair: pair[0])
        pending = dict(command_id=hold.command_id, source_stage=source_stage,
            iterator=prepare_native_shot_steps(engine, static, variant, params, rgb),
            prepare_ms=0.0, max_slice_ms=0.0, last_stage=None)
        static["_shot_prepared"] = pending
    if pending["last_stage"] == stage_index:
        return
    started = time.perf_counter()
    prepared = advance_native_shot(engine, pending["iterator"])
    if prepared["ready"] and engine.stream_step0 is not None:
        prepared["producer"] = engine.stream_step0.prepare_shot(
            prepared["static"], prepared["banks"][0], prepared["identity_banks"][0],
            preserve_identity=prepared.get("preserve_identity", False))
    elapsed_ms = (time.perf_counter() - started) * 1000
    pending.update(prepared=prepared, last_stage=stage_index,
                   prepare_ms=pending["prepare_ms"] + elapsed_ms,
                   max_slice_ms=max(pending["max_slice_ms"], elapsed_ms))
    print(f"[ShotPrepareSlice] run={params['run_id']} command={hold.command_id} "
          f"stage={stage_index} ready={prepared['ready']} elapsed_ms={elapsed_ms:.1f}", flush=True)
    if prepared["ready"]:
        print(f"[ShotPrepare] run={params['run_id']} command={hold.command_id} "
              f"stage={stage_index} keyframe_stage={pending['source_stage']} "
              f"elapsed_ms={pending['prepare_ms']:.1f} max_slice_ms={pending['max_slice_ms']:.1f}", flush=True)


def prefetch_version(engine, static, hold, stage_index):
    """Queue the new auxiliary reference before its first stage, never on the main model."""
    if not is_prepared(static, hold.command_id):
        raise RuntimeError("shot prefetch requires completed preparation")
    pending = static["_shot_prepared"]
    if "prefetch_stage" in pending:
        raise RuntimeError("shot version was already reserved")
    prepared = pending["prepared"]
    pending["producer_future"] = engine.stream_step0.rebase_shot_async(
        prepared["producer"], version=hold.command_id)
    pending["prefetch_stage"] = stage_index
    return {**prepared["static"], "_shot_version": hold.command_id}


def boundary(engine, static, variant, params, hold, event, stage, stage_index,
             path, frames, futures):
    if event == "settle":
        hold.settle_start_stage = stage_index
        frames["keyframe_window"] = (max(hold.motion_start_stage or 0, stage_index - 2), stage_index)
    if not getattr(hold, "settling", False):
        if getattr(hold, "lock", "") and event != "skip" and hold.motion_start_stage is None:
            hold.motion_start_stage = stage_index
        for key in ("keyframe_window", "candidate_stage", "candidate_rgb"):
            frames.pop(key, None)
    prepare_ahead(engine, static, variant, params, hold, stage_index, frames)
    if event != "lock":
        return
    publish(path, hold, stage, stage_index, "anchoring")
    try:
        pending = static.get("_shot_prepared")
        if not is_prepared(static, hold.command_id):
            raise RuntimeError("shot boundary requires a prepared stable keyframe")
        start = max(getattr(hold, "motion_start_stage", None) or 0, hold.settle_start_stage - 2)
        if (getattr(hold, "reference", "generated") != "original"
                and not start <= pending["source_stage"] < hold.settle_start_stage):
            raise RuntimeError("shot keyframe is outside the final motion stages")
        if engine.stream_step0 is not None and engine.stream_step0.graph:
            raise RuntimeError("shot rebase requires stream step0 graphs disabled")
        from shot_rebase import commit_native_shot
        started = time.perf_counter()
        prepared = pending["prepared"]
        prefetched = getattr(engine, "_stream_prefetch_index", None) == stage_index
        if prefetched:
            if pending.get("prefetch_stage") != stage_index:
                raise RuntimeError("shot boundary has a stale prefetched version")
            pending["producer_future"].result(timeout=60)
        result = commit_native_shot(engine, static, prepared)
        if engine.stream_step0 is not None and not prefetched:
            engine.stream_step0.rebase_shot_async(prepared["producer"],
                version=hold.command_id).result(timeout=60)
        static["_shot_version"] = hold.command_id
        elapsed_ms = (time.perf_counter()-started)*1000
        result.update(keyframe_stage=pending["source_stage"], prepare_ms=pending["prepare_ms"])
        print(f"[ShotRebase] run={params['run_id']} command={hold.command_id} "
              f"stage={stage_index} keyframe_stage={pending['source_stage']} "
              f"elapsed_ms={elapsed_ms:.1f}", flush=True)
        engine._publish(params["run_id"], "shot_rebase", stage_index=stage_index,
                        command_id=hold.command_id, elapsed_ms=elapsed_ms, **result)
        params["_shot_revision"] = int(params.get("_shot_revision", 0)) + 1
        discard_preparation(static)
        hold.settling = False
        hold.relocation_status = "anchored"
        publish(path, hold, stage, stage_index, "anchored", **result)
    except Exception as exc:
        publish(path, hold, stage, stage_index, "failed", message=str(exc))
        raise


def warm_native_mode(engine, plan, variant, static, audio_embedding, params):
    """Compile native relocation shapes before publishing any real run frames.

    Original idle conditioning and both live rings are restored afterwards.
    Only immutable original identity features are retained, not warmup frames.
    """
    if not detector_ready():
        return 0.0  # Ordinary idle generation remains available without this feature.
    from shot_rebase import IdentitySpeedAnchor, identity_reference_banks
    previous_anchor = getattr(engine, '_speed_anchor', None)
    previous_clip = static['clip_context']
    banks, face_clip = identity_reference_banks(engine, static, static, variant,
                                               int(params.get('seed', 42)))
    # The shared warmup helper and producer use timestep keys; runtime shot
    # installation uses step indexes. Both point at the exact same tensors.
    warm_banks = {time: banks[index] for index, time in enumerate(variant.timesteps[:-1])}
    engine._speed_anchor = IdentitySpeedAnchor(engine.wan_i2v_model, warm_banks)
    static['clip_context'] = face_clip
    producer = engine.stream_step0
    def start(bank):
        if producer is not None:
            producer.start_run(plan.cache_capacity_latents, static['y'], static['clip_context'],
                static['ref_target_masks'], variant.timesteps, reference_bank=bank)
    started = time.perf_counter()
    try:
        start(banks[0])
        options = {}
        if (producer is not None and getattr(engine, 'pipeline_vae', None)
                and os.environ.get('LIVEACT_DIT_WARM_ALL_PHASES') == '1'):
            # The native mode is entered only after motion: the common full-
            # phase primer covers it without repeating serial bootstrap work.
            options['reference_only'] = True
        elapsed = engine._warmup_flexible_plan(plan, variant, static, audio_embedding, params, **options)
        print(f"[ShotWarmup] run={params['run_id']} tokens={banks[0][0][0].shape[1]} "
              f"elapsed_ms={elapsed:.1f}", flush=True)
    finally:
        static['clip_context'] = previous_clip
        if previous_anchor is None:
            del engine._speed_anchor
            model = getattr(engine.wan_i2v_model, '_orig_mod', engine.wan_i2v_model)
            for block in model.blocks:
                block.self_attn._speed_anchor_enabled = False
        else:
            engine._speed_anchor = previous_anchor
            previous_anchor.configure(0, False)
        engine._reset_kv_cache()
        start(previous_anchor.banks[variant.timesteps[0]] if previous_anchor is not None else None)
    return (time.perf_counter() - started) * 1000


def write_capabilities(directory, engine, first_roi, steady_roi, *, motion_allowed=True):
    supported = (motion_allowed and not engine.use_dist and first_roi == steady_roi == 'full'
                 and (engine.stream_step0 is None or not engine.stream_step0.graph))
    supported = supported and detector_ready()
    payload = {"relocation_version": 1 if supported else 0}
    (Path(directory) / 'shot_capabilities.json').write_text(json.dumps(payload), encoding='utf-8')


def capabilities(directory):
    try:
        return json.loads((Path(directory) / 'shot_capabilities.json').read_text())['relocation_version']
    except (OSError, ValueError, KeyError):
        return 0


def clear_run_anchor(engine):
    """Only clear this feature's previous run, preserving unrelated identity modes."""
    if not getattr(getattr(engine, '_speed_anchor', None), 'shot_generated', False):
        return
    model = getattr(engine.wan_i2v_model, '_orig_mod', engine.wan_i2v_model)
    for block in model.blocks:
        block.self_attn._speed_anchor_enabled = False
        for name in ('_speed_ref_k', '_speed_ref_v'):
            if hasattr(block.self_attn, name):
                delattr(block.self_attn, name)
    del engine._speed_anchor
    if hasattr(engine, '_shot_reference_banks'):
        del engine._shot_reference_banks


def detector_ready():
    try:
        from shot_rebase import _face_detector
        _face_detector()
        return True
    except Exception as exc:
        print(f"[ShotRebase] identity detector unavailable: {exc}", flush=True)
        return False
