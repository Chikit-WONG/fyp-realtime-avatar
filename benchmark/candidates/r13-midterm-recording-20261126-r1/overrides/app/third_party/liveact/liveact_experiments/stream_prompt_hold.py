"""Pure-Python worker prompt plans; also mounted into LiveAct without engine imports."""
from __future__ import annotations

from collections import deque
from copy import copy


class StreamPromptHold:
    """State machine for stream_prompt.txt updates.

    skip=1 leaves one upcoming stage on the listening prompt (the 2-latent
    mouth splice), then applies the action for ``stages`` blocks before reverting.
    """

    def __init__(self) -> None:
        self.phases = deque()
        self.command_id = ""
        self.chin_side = None
        self.phase_index = 0
        self.terminal = False
        self.terminal_end_index = None
        self.skip_left = 0
        self.pending: tuple[str, int | None, str] | None = None
        self.stages_left: int | None = None
        self.after = ""
        self.current = ""
        self.lock = ""
        self.identity = ""
        self.reference = ""
        self.settling = False
        self.settle_start_stage = None
        self.anchor_ready = False
        self.motion_start_stage = None
        self.settle_prompt = ""

    def set_spec(
        self,
        prompt: str,
        stages: int | None = None,
        after: str = "",
        skip: int = 0,
        phases: list[dict] | None = None,
        command_id: str = "",
        lock: str = "",
        identity: str = "native",
        reference: str = "generated",
        chin_side: str | None = None,
    ) -> str | None:
        """Load a new prompt. Returns text to apply immediately, or None if skipped."""
        if lock not in {"", "generated"} or (lock and identity != "native"):
            raise ValueError("shot lock requires generated lock and native identity")
        if reference not in {"generated", "original"}:
            raise ValueError("shot reference must be generated or original")
        if reference == "original" and not lock:
            raise ValueError("original shot reference requires a generated lock")
        if lock and (stages is None and phases is None or not after):
            raise ValueError("shot lock requires a finite plan and terminal pose")
        if phases is not None:
            phases = validate_phases(phases)
            prompt, stages = phases[0]["prompt"], phases[0]["stages"]
            if not str(after or "").strip():
                raise ValueError("a terminal pose is required")
        if chin_side is not None and (chin_side not in ("left", "right") or lock or not phases or len(phases) != 2):
            raise ValueError("a chin hold requires two finite phases and one anatomical side")
        self.chin_side = chin_side
        self.lock = lock
        self.settling = False
        self.settle_start_stage = None
        self.anchor_ready = False
        self.motion_start_stage = None
        last_motion = phases[-1]["prompt"] if phases else prompt
        self.settle_prompt = (last_motion + " Hold the reached destination and pose. "
                              "Do not return to the original position.") if lock else ""
        self.identity = identity if lock else ""
        self.reference = reference if lock else ""
        self.relocation_status = "moving" if lock else ""
        self.phases = deque(phases[1:] if phases else ())
        self.command_id = str(command_id)
        self.phase_index = 0
        self.terminal = False
        self.terminal_end_index = None
        text = (prompt or "").strip()
        if not text:
            return None
        after_text = (after or "").strip()
        skip_n = max(0, int(skip or 0))
        hold = None
        if stages is not None and after_text:
            hold = max(1, int(stages))
        else:
            skip_n = 0
        if skip_n > 0:
            # A new delayed action supersedes the old finite action.  During
            # skipped stages show its idle fallback, not another old gesture.
            fallback = self.after if self.stages_left is not None and self.after else None
            self.stages_left = None
            self.after = ""
            self.pending = (text, hold, after_text)
            self.skip_left = skip_n
            if fallback:
                self.current = fallback
            return fallback
        self.pending = None
        self.skip_left = 0
        self.current = text
        self.stages_left = hold
        self.after = after_text
        return text

    def changes_next_stage(self) -> bool:
        """A prefetched step0 must never straddle a scheduled prompt change."""
        return bool((self.pending is not None and self.skip_left == 0)
                    or (self.stages_left is not None and self.stages_left <= 0 and self.after))

    def preview(self, command: dict | str | None = None, *, anchor_ready=None):
        """Reserve one admission on an independent snapshot, without consuming it.

        The worker pins this snapshot and its encoded context to the same stage
        as prefetched step0. Later commands can only affect subsequent stages.
        """
        selected = copy(self)
        selected.phases = deque(self.phases)
        if isinstance(command, dict):
            selected.set_spec(str(command.get("prompt") or ""), command.get("stages"),
                              str(command.get("after") or ""), command.get("skip") or 0,
                              phases=command.get("phases"),
                              command_id=str(command.get("command_id") or ""),
                              lock=command.get("lock") or "", identity=command.get("identity") or "native",
                              reference=command.get("reference") or "generated", chin_side=command.get("chin_side"))
        elif command is not None:
            selected.set_spec(command)
        if anchor_ready is not None:
            selected.anchor_ready = anchor_ready
        _, event = selected.advance()
        return selected, event

    def advance(self) -> tuple[str | None, str]:
        """Consume one stage. Returns (prompt change, event)."""
        changed: str | None = None
        event = ""
        if self.pending is not None:
            if self.skip_left > 0:
                self.skip_left -= 1
                return None, "skip"
            prompt, hold, after_text = self.pending
            self.pending = None
            self.current = prompt
            self.stages_left = hold
            self.after = after_text
            changed = prompt
            event = "apply"

        if self.stages_left is not None:
            if self.stages_left <= 0 and self.after:
                if self.phases:
                    phase = self.phases.popleft()
                    self.phase_index += 1
                    self.current = phase["prompt"]
                    self.stages_left = phase["stages"] - 1
                    return self.current, "phase"
                if self.lock and not self.settling:
                    # Reach the target first, then generate fresh stable frames
                    # while the worker prepares an earlier decoded keyframe.
                    self.settling = True
                    self.phase_index += 1
                    self.current = self.settle_prompt
                    self.stages_left = 2  # this admission plus two more stages
                    return self.current, "settle"
                if self.lock and not self.anchor_ready:
                    return None, "settle_wait"
                self.terminal = True
                self.phase_index += 1
                text = self.after
                self.current = text
                self.after = ""
                self.stages_left = None
                event = "lock" if self.lock else "revert"
                self.lock = ""
                return text, event
            self.stages_left -= 1
            if changed:
                return changed, "apply"
            return None, "hold"
        if changed:
            return changed, "apply"
        return None, event


def validate_phases(phases: object) -> list[dict]:
    """Reject an invalid plan before replacing any active worker state."""
    if not isinstance(phases, list) or not 1 <= len(phases) <= 3:
        raise ValueError("phases must contain 1 to 3 finite phases")
    result = []
    for phase in phases:
        if not isinstance(phase, dict):
            raise ValueError("each phase must be an object")
        prompt, stages = phase.get("prompt"), phase.get("stages")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
            raise ValueError("phase prompt must contain 1 to 4096 characters")
        if type(stages) is not int or not 1 <= stages <= 16:
            raise ValueError("phase stages must be an integer from 1 to 16")
        result.append({"prompt": prompt.strip(), "stages": stages})
    return result


def write_prompt_command(directory, body: object, lock) -> dict:
    """Atomically replace a plan; legacy pose writes fence older plan requests."""
    import json
    import time
    from pathlib import Path

    if not isinstance(body, dict):
        raise ValueError("prompt command must be an object")
    if "finish_held" in body:
        owner = body["finish_held"]
        if (set(body) != {"finish_held"} or not isinstance(owner, str) or not owner.isascii()
                or not owner.isdecimal() or len(owner) > 24):
            raise ValueError("invalid held release instruction")
        path = Path(directory) / "stream_prompt.txt"
        with lock:
            active = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(active, dict) or active.get("command_id") != owner
                    or active.get("hold_for_instruction") is not True or active.get("lock")
                    or len(validate_phases(active.get("phases"))) != 2):
                raise ValueError("held command is no longer active")
            if active.get("finish_held") != owner:
                active["finish_held"] = owner
                tmp = path.with_suffix(".txt.tmp")
                tmp.write_text(json.dumps(active), encoding="utf-8")
                tmp.replace(path)
        return {"ok": True, "finish_held": owner, "plan_version": 1}
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
        raise ValueError("prompt must contain 1 to 4096 characters")
    prompt = prompt.strip()
    phases = body.get("phases")
    after = body.get("after") or ""
    stages = body.get("stages")
    skip = body.get("skip", 0)
    if type(skip) is not int or not 0 <= skip <= 4:
        raise ValueError("skip must be an integer from 0 to 4")
    command_id = str(body.get("command_id") or "")
    payload = {"prompt": prompt}
    if phases is not None:
        phases = validate_phases(phases)
        if not isinstance(after, str) or not after.strip() or len(after) > 4096:
            raise ValueError("plan requires a terminal pose")
        if not command_id.isdecimal() or len(command_id) > 24:
            raise ValueError("plan requires a numeric command_id")
        payload.update(prompt=phases[0]["prompt"], stages=phases[0]["stages"],
                       phases=phases, after=after.strip(), skip=skip)
    elif stages is not None and after:
        if type(stages) is not int or stages < 1 or not isinstance(after, str):
            raise ValueError("invalid finite prompt")
        payload.update(stages=stages, after=after, skip=skip)
    shot_lock = body.get("lock", "")
    identity = body.get("identity", "native")
    reference = body.get("reference", "generated")
    if shot_lock not in {"", "generated"} or (shot_lock and identity != "native"):
        raise ValueError("shot lock requires generated lock and native identity")
    if reference not in {"generated", "original"}:
        raise ValueError("shot reference must be generated or original")
    if reference == "original" and not shot_lock:
        raise ValueError("original shot reference requires a generated lock")
    if "chin_side" in body:
        side = body["chin_side"]
        if side not in ("left", "right") or shot_lock or not phases or len(phases) != 2:
            raise ValueError("invalid bounded chin hold")
        payload["chin_side"] = side
    if shot_lock:
        if phases is None:
            raise ValueError("shot lock requires a bounded plan")
        payload.update(lock=shot_lock, identity=identity, reference=reference)
    path = Path(directory) / "stream_prompt.txt"
    with lock:
        previous = 0
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            previous = int(old.get("command_id") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        if phases is not None:
            if int(command_id) <= previous:
                raise ValueError("stale prompt plan")
        else:
            command_id = str(max(previous + 1, time.time_ns()))
        payload["command_id"] = command_id
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    return {"ok": True, "prompt": prompt, "plan_version": 1, "command_id": command_id,
            "relocation_version": 1}
