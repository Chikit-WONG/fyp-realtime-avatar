"""Session-owned relocation commands; speech and media clocks remain independent."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from copy import deepcopy
import math
import logging
import time

MAX_TEXT = 1000
TERMINAL = {"anchored", "failed", "cancelled"}
_installed = False


def text(value, name):
    if (not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT
            or any(ord(c) < 32 for c in value)):
        raise ValueError(f"{name} must contain 1 to {MAX_TEXT} printable characters")
    return value.strip()


def validate(packet):
    kind = packet["type"]
    if kind == "avatar_target":
        text(packet.get("target_id"), "target_id")
        text(packet.get("description"), "description")
    elif kind == "avatar_relocate":
        text(packet.get("target_id"), "target_id")
        transition = packet.get("transition")
        if not isinstance(transition, dict) or set(transition) != {"description", "duration_ms"}:
            raise ValueError("transition requires description and duration_ms")
        text(transition["description"], "transition.description")
        duration = transition["duration_ms"]
        if type(duration) is not int or not 800 <= duration <= 10000:
            raise ValueError("duration_ms must be an integer from 800 to 10000")
        if "_transient_original" in packet and packet["_transient_original"] is not True:
            raise ValueError("_transient_original must be true")
    elif kind == "avatar_relocation_status":
        text(packet.get("relocation_id"), "relocation_id")


@dataclass
class Scene:
    owner: tuple
    targets: dict = field(default_factory=dict)
    requests: OrderedDict = field(default_factory=OrderedDict)
    current: str = ""
    task: asyncio.Task | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def state(live):
    owner = (live.sid, live.run_id)
    scene = getattr(live, "_dh_scene", None)
    if scene is None or scene.owner != owner:
        if scene and scene.task:
            scene.task.cancel()
        lock = getattr(live, "_dh_gesture_lock", None)
        if lock is None:
            lock = live._dh_gesture_lock = asyncio.Lock()
        scene = live._dh_scene = Scene(owner, lock=lock)
    pacer = getattr(live, "_dh_idle_pacer", None)
    if pacer is not None:
        # Resolve ownership dynamically: a new run must not inherit the old
        # scene's busy flag, and ordinary reply completion cannot skip motion.
        pacer.video._scene_busy = lambda: visual_busy(live, pacer.video)
    return scene


def busy(live):
    scene = getattr(live, "_dh_scene", None)
    return bool(scene and scene.owner == (live.sid, live.run_id)
                and any(r["status"] not in TERMINAL for r in scene.requests.values()))


def visual_busy(live, video):
    if busy(live):
        return True
    scene = getattr(live, "_dh_scene", None)
    if scene is None or scene.owner != (live.sid, live.run_id):
        return False
    # Worker completion can precede sender presentation by several batches.
    # Do not enable ordinary idle catch-up over the unplayed motion tail.
    return any(record["status"] == "anchored" and record.get("end_index") is not None
               and (video._drawn_run_id != live.run_id or video._drawn is None
                    or video._drawn < record["end_index"] - 1)
               for record in scene.requests.values())


def compose(live, prompt):
    scene = getattr(live, "_dh_scene", None)
    if (scene and scene.owner == (live.sid, live.run_id) and scene.current
            and not prompt.startswith("Keep the current anchored composition and person position. ")):
        default_rest = getattr(live, "LISTEN_PROMPT", "")
        from .listen_style import CONVERSATION_POSTURE, LISTEN_HAND_CONTINUITY, REST_PROMPT
        if default_rest and default_rest.startswith(CONVERSATION_POSTURE):
            # The quiet body pose also applies after a relocation. Only rewrite
            # the legacy seated description used while an actual hand returns.
            default_rest = REST_PROMPT
        if default_rest and prompt.startswith(default_rest):
            # Replacing the rest prompt used to drop the lowering instruction.
            # An anchored shot then told the model the hands were already gone,
            # or to hold a portrait that no longer contained the raised hand.
            tail = prompt[len(default_rest):]
            prompt = (
                LISTEN_HAND_CONTINUITY
                + "Maintain the reached body posture, head steady and level, lips "
                "naturally pressed together, teeth not visible, mouth closed and "
                "motionless, only natural blinking. " + tail
            )
        return ("Keep the current anchored composition and person position. "
                + scene.current + " " + prompt)
    return prompt


def public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def owns(live, scene):
    return (getattr(live, "_dh_scene", None) is scene
            and scene.owner == (live.sid, live.run_id)
            and live.alive and not live._closed)


def require_owner(live, scene):
    if not owns(live, scene):
        raise ValueError("session or run ended")


async def command(live, packet):
    from . import avatar_actions
    validate(packet)
    if not live or not live.alive or not live.run_id or live._closed:
        raise ValueError("avatar is not ready")
    scene = state(live)
    async with scene.lock:
        require_owner(live, scene)
        kind = packet["type"]
        if kind == "avatar_target":
            key = text(packet["target_id"], "target_id")
            if busy(live):
                raise ValueError("relocation is busy")
            if key not in scene.targets and len(scene.targets) >= 32:
                raise ValueError("target limit reached")
            scene.targets[key] = text(packet["description"], "description")
            return {"type": "avatar.target", "target_id": key}
        if kind == "avatar_relocation_status":
            record = scene.requests.get(packet["relocation_id"])
            if record is None:
                raise ValueError("unknown relocation_id")
            return {"type": "avatar.relocation", **public(record)}
        key = packet["command_id"]
        if key in scene.requests:
            record = scene.requests[key]
            if record["_packet"] != packet:
                raise ValueError("command_id was already used with a different request")
            return {"type": "avatar.relocation", **public(record)}
        if busy(live):
            raise ValueError("relocation is busy")
        destination = scene.targets.get(text(packet["target_id"], "target_id"))
        if destination is None:
            raise ValueError("unknown target_id")
        # Check before clearing gestures or sending anything: old workers must
        # never silently interpret this as a finite gesture and snap back.
        response = await asyncio.wait_for(live.client.client.get(
            f"{live.client.base_url}/api/runs/{live.run_id}/prompt-plan"), 5)
        require_owner(live, scene)
        response.raise_for_status()
        if response.json().get("relocation_version") != 1:
            raise ValueError("worker does not support shot relocation")
        step = float(live.STEADY_CHUNK_SEC)
        stages = math.ceil(packet["transition"]["duration_ms"] / 1000 / step)
        if not 1 <= stages <= 16:
            raise ValueError("duration exceeds worker stage budget")
        worker_id = str(time.time_ns())
        prompt = ("Continuous shot of the same person. " + packet["transition"]["description"]
                  + " Destination: " + destination
                  + " Keep the same identity and clothing. Move naturally without a cut.")
        environment_lock = (
            " Preserve the complete currently visible environment exactly as established: "
            "keep every background element, object, surface, piece of furniture, light, "
            "color, material, shape and spatial relationship unchanged. Do not add, remove, "
            "replace, redesign or move anything in the environment."
        )
        after = "Hold this exact reached composition and person position. " + destination + environment_lock
        phases = [{"prompt": prompt, "stages": stages}]
        final_destination = destination
        reference = (
            "original"
            if packet["target_id"] == "dh_agent.reanchor_reference"
            else "generated"
        )
        if packet.get("_transient_original"):
            subject_lock = (
                " Only the described small torso posture changes; all other person motion stops."
                if packet["target_id"] == "dh_agent.lean_back"
                else " Only the virtual camera viewpoint changes. The subject remains completely "
                     "still in the original relaxed pose."
            )
            prompt += subject_lock
            return_prompt = (
                "Continuous shot of the same person. Slowly and smoothly reverse only the "
                "preceding small camera or posture adjustment. Return to the exact original "
                "front-facing reference composition, scale, seated pose and viewpoint without "
                "a cut. Preserve the same identity, hair, clothing and complete environment."
                + environment_lock
                + " Keep the original relaxed pose unchanged."
            )
            after = (
                "Hold the exact original front-facing reference composition, scale, seated pose "
                "and viewpoint. Keep the same identity, hair and clothing."
                + environment_lock
                + " Keep the original relaxed pose unchanged."
            )
            phases = [
                {"prompt": prompt, "stages": 6},
                {"prompt": return_prompt, "stages": 6},
            ]
            final_destination = ""
            reference = "original"
        record = {"command_id": key, "target_id": packet["target_id"], "status": "accepted",
                  "_packet": deepcopy(packet), "_worker_id": worker_id}
        # Keep all request IDs for the session so an evicted ID cannot replay.
        if len(scene.requests) >= 256:
            raise ValueError("relocation request limit reached")
        avatar_actions.clear(live)
        scene.requests[key] = record
        pacer = getattr(live, "_dh_idle_pacer", None)
        if pacer is not None:
            pacer.video.set_continuous_handoff(True)
        try:
            response = await asyncio.wait_for(live.client.client.post(
                f"{live.client.base_url}/api/runs/{live.run_id}/prompt", json={
                    "prompt": prompt, "phases": phases,
                    "after": after, "command_id": worker_id, "lock": "generated",
                    "identity": "native",
                    "reference": reference,
                }), 5)
            response.raise_for_status()
            result = response.json()
            if result.get("relocation_version") != 1 or result.get("command_id") != worker_id:
                raise RuntimeError("worker did not acknowledge relocation")
        except (Exception, asyncio.CancelledError) as exc:
            if not owns(live, scene):
                record.update(status="cancelled", message="Session or run ended")
                raise
            if getattr(getattr(exc, "response", None), "status_code", 0) in {400, 404, 409, 422}:
                record.update(status="failed", message="Worker rejected relocation")
                raise
            # Delivery may have succeeded. Retain the ID and keep observing;
            # never resend a potentially accepted move after an HTTP timeout.
            record["status"] = "accepted"
            record["message"] = "Dispatch outcome unknown; observing worker"
            scene.task = asyncio.create_task(observe(live, scene, record, final_destination))
            raise
        require_owner(live, scene)
        scene.task = asyncio.create_task(observe(live, scene, record, final_destination))
        return {"type": "avatar.relocation", **public(record)}


async def observe(live, scene, record, destination):
    deadline = time.monotonic() + 90
    while owns(live, scene):
        try:
            response = await asyncio.wait_for(live.client.client.get(
                f"{live.client.base_url}/api/runs/{live.run_id}/prompt-plan"), 5)
            if not owns(live, scene):
                break
            response.raise_for_status()
            status = response.json()
            if status.get("command_id") == record["_worker_id"]:
                observed = status.get("relocation_status")
                if observed in {"moving", "anchoring", "anchored", "failed"}:
                    record["status"] = observed
                for field in ("first_index", "end_index", "stage_index", "message"):
                    if field in status:
                        record[field] = status[field]
                if observed == "anchored":
                    if live.video_frames < int(status["end_index"]):
                        record["status"] = "anchoring"
                    else:
                        scene.current = destination
                        live._dh_motion_pose = None
                        live._prompt = ""
                        record["message"] = "Generation anchored; presentation is not confirmed"
                        return
                elif observed == "failed":
                    return
            elif status.get("command_id") and int(status["command_id"]) > int(record["_worker_id"]):
                record.update(status="failed", message="Worker command superseded")
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        if time.monotonic() >= deadline:
            # Unknown is still busy: do not let another command race a worker
            # that may be anchoring. Explicit reset/reconnect resolves it.
            record.update(status="unknown", message="Worker observation timed out; reset required")
            return
        await asyncio.sleep(0.2)
    record.update(status="cancelled", message="Session or run ended")


async def close(live):
    scene = getattr(live, "_dh_scene", None)
    if scene:
        # Fence ownership before cancelling. On Python 3.10 wait_for can race
        # an already-completed HTTP await and consume cancellation; the task
        # must still stop at its next loop check.
        live._dh_scene = None
        if scene.task:
            scene.task.cancel()
            await asyncio.gather(scene.task, return_exceptions=True)
        for record in scene.requests.values():
            if record["status"] not in TERMINAL:
                record.update(status="cancelled", message="Session or run ended")


def install():
    """Guard visual policy only; audio feeding and interruption keep running."""
    global _installed
    if _installed:
        return
    from server.avatar.live import AvatarLive
    from server.session import Session
    from . import listen_style
    _installed = True

    original_live_avatar = Session._live_avatar

    def live_avatar(self):
        # A scene reset closes its run rather than parking rebased KV. Retire
        # the closed owner in both the session view and process-level bundle.
        if getattr(getattr(self, "_avatar_live", None), "_closed", False):
            self._avatar_live = None
        for bundle in (self.comps, getattr(self.comps, "base", None)):
            if bundle is not None and getattr(getattr(bundle, "avatar_live", None), "_closed", False):
                bundle.avatar_live = None
        live = original_live_avatar(self)
        if live is not None:
            live.lang = getattr(self, "lang", "zh")
        return live

    Session._live_avatar = live_avatar
    original_set = AvatarLive.set_prompt
    original_apply = AvatarLive.apply_action
    original_reset = AvatarLive.reset_listen_prompt
    original_close = AvatarLive.close
    original_detach = AvatarLive.detach_session
    original_idle = listen_style._idle

    async def set_prompt(self, prompt):
        if not busy(self):
            return await original_set(self, compose(self, prompt))

    async def apply(self, prompt):
        if not busy(self):
            return await original_apply(self, prompt)

    async def reset(self, **kwargs):
        if not busy(self):
            return await original_reset(self, **kwargs)

    async def closing(self):
        cue = getattr(self, "_dh_finite_prompt_task", None)
        if cue is not None and not cue.done():
            cue.cancel()
        owned = getattr(self, "_dh_scene", None)
        run_id = self.run_id
        try:
            await close(self)
            if owned and owned.owner == (self.sid, run_id) and run_id:
                # The legacy client cancel shim finishes PCM instead of stopping
                # generation. A scene must stop pending reference work explicitly.
                try:
                    response = await asyncio.wait_for(self.client.client.post(
                        f"{self.client.base_url}/api/runs/{run_id}/cancel"), 5)
                    response.raise_for_status()
                except Exception as exc:
                    logging.getLogger(__name__).warning("scene run cancel failed: %s", exc)
        finally:
            await original_close(self)

    async def detach(self, sid):
        if self.sid == sid and getattr(self, "_dh_scene", None) is not None:
            # Rebased KV belongs to this session. A subsequent lease must not
            # inherit another agent's shot from the persistent parked run.
            await self.close()
        return await original_detach(self, sid)

    AvatarLive.set_prompt = set_prompt
    AvatarLive.apply_action = apply
    AvatarLive.reset_listen_prompt = reset
    AvatarLive.close = closing
    AvatarLive.detach_session = detach
    listen_style._idle = lambda live: not busy(live) and original_idle(live)


def cue_busy(live):
    task = getattr(live, "_dh_finite_prompt_task", None)
    return (task is not None and not task.done()
            and getattr(live, "_dh_finite_prompt_owner", None)
            == (getattr(live, "sid", None), live.run_id))


async def finite_prompt(live, prompt, *, stages, after, phases=None, background=False):
    if cue_busy(live):
        return False
    ready = asyncio.get_running_loop().create_future()
    if not background:
        ready.add_done_callback(lambda result: None if result.cancelled() else result.exception())
    task = asyncio.create_task(_finite_prompt(
        live, prompt, stages=stages, after=after, phases=phases, ready=ready))
    live._dh_finite_prompt_task = task
    live._dh_finite_prompt_owner = (getattr(live, "sid", None), live.run_id)
    owner = live._dh_finite_prompt_owner

    async def restore_pose():
        if (owner != (getattr(live, "sid", None), live.run_id)
                or getattr(live, "_closed", False) or cue_busy(live)):
            return
        from . import avatar_actions
        setter = getattr(live, "set_prompt", None)
        if setter is not None:
            try:
                await setter(avatar_actions.terminal_pose(live))
            except Exception as exc:
                logging.getLogger(__name__).warning("finite prompt restore failed: %s", exc)

    def finished(done):
        if not ready.done():
            if done.cancelled():
                ready.cancel()
            elif done.exception() is not None:
                ready.set_exception(done.exception())
            else:
                ready.set_result(done.result())
        elif not done.cancelled() and done.exception() is not None:
            logging.getLogger(__name__).warning("finite prompt failed: %s", done.exception())
        if phases and not done.cancelled() and done.exception() is None and done.result():
            asyncio.create_task(restore_pose())

    task.add_done_callback(finished)
    # Cancelling a scheduler must not abandon an acknowledged worker-owned
    # hand descent or release its visual ownership early.
    return await asyncio.shield(ready if background else task)


async def _finite_prompt(live, prompt, *, stages, after, phases, ready):
    from . import listen_style
    lock = getattr(live, "_dh_gesture_lock", None)
    if lock is None:
        lock = live._dh_gesture_lock = asyncio.Lock()
    async with lock:
        if busy(live) or listen_style.user_listening(live):
            return False
        after = compose(live, after)
        if not phases:
            await live.client.set_prompt(
                live.run_id, compose(live, prompt), stages=stages, after=after)
            return True
        command_id = str(time.time_ns())
        live._dh_action_release_requested = None
        payload = [
            {"prompt": compose(live, text), "stages": int(count)}
            for text, count in phases
        ]
        response = await asyncio.wait_for(live.client.client.post(
            f"{live.client.base_url}/api/runs/{live.run_id}/prompt", json={
                "prompt": payload[0]["prompt"],
                "phases": payload,
                "after": after,
                "command_id": command_id,
            }), 5)
        response.raise_for_status()
        result = response.json()
        if result.get("plan_version") != 1 or result.get("command_id") != command_id:
            raise RuntimeError("worker does not support bounded prompt plans")
        ready.set_result(True)
        deadline = time.monotonic() + 30
        while True:
            if getattr(live, "_dh_finite_prompt_owner", None) != (getattr(live, "sid", None), live.run_id) or getattr(live, "_closed", False):
                return False
            status = await asyncio.wait_for(live.client.client.get(
                f"{live.client.base_url}/api/runs/{live.run_id}/prompt-plan"), 3)
            status.raise_for_status()
            state = status.json()
            observed = str(state.get("command_id") or "")
            if len(payload) > 1:
                from . import avatar_actions
                replacement = await avatar_actions.interrupt_release(
                    live, state, command_id, payload)
                if replacement:
                    command_id = replacement
                    payload = payload[-1:]
                    continue
            if observed == command_id and state.get("terminal"):
                end_index = int(state["end_index"])
                video = getattr(getattr(live, "_dh_idle_pacer", None), "video", None)
                if live.video_frames >= end_index and (video is None or (
                    getattr(video, "_drawn_run_id", None) == live.run_id
                    and getattr(video, "_drawn", -1) >= end_index - 1
                )):
                    return True
            elif observed.isdecimal() and int(observed) > int(command_id):
                return False  # A newer plan owns the prompt; do not restore over it.
            if time.monotonic() >= deadline:
                raise TimeoutError("finite prompt plan observation timed out")
            from . import avatar_actions
            event = avatar_actions.release_event(live)
            try:
                await asyncio.wait_for(event.wait(), 0.2)
            except asyncio.TimeoutError:
                pass
            event.clear()
