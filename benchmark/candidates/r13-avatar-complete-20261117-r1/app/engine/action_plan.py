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
        self.phase_index = 0
        self.terminal = False
        self.terminal_end_index = None
        self.skip_left = 0
        self.pending: tuple[str, int | None, str] | None = None
        self.stages_left: int | None = None
        self.after = ""
        self.current = ""

    def set_spec(
        self,
        prompt: str,
        stages: int | None = None,
        after: str = "",
        skip: int = 0,
        phases: list[dict] | None = None,
        command_id: str = "",
    ) -> str | None:
        """Load a new prompt. Returns text to apply immediately, or None if skipped."""
        if phases is not None:
            phases = validate_phases(phases)
            prompt, stages = phases[0]["prompt"], phases[0]["stages"]
            if not str(after or "").strip():
                raise ValueError("a terminal pose is required")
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

    def preview(self, command: dict | str | None = None):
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
                              command_id=str(command.get("command_id") or ""))
        elif command is not None:
            selected.set_spec(command)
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
                self.terminal = True
                self.phase_index += 1
                text = self.after
                self.current = text
                self.after = ""
                self.stages_left = None
                return text, "revert"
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
    return {"ok": True, "prompt": prompt, "plan_version": 1, "command_id": command_id}
