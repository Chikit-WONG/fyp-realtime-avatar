"""Stream mapped or quoted action fields without exposing them as speech."""
from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Callable

# Syntax only: no user-text matching. Quoted values are JSON strings so a
# short special action can contain spaces, escaped quotes and punctuation.
TAG_RE = re.compile(
    r'[\[【]\s*emo\s*[=:：]\s*([^\s\]】,，;；]+)\s*[,，;；]?\s*'
    r'act\s*[=:：]\s*("(?:[^"\\\r\n]|\\.)*"|[^\s\]】]+)\s*[\]】]', re.I,
)
MAX_TAG_CHARS = 256
body_filter: ContextVar[Callable[[str], str] | None] = ContextVar("action_body_filter", default=None)


def _scan_tag(text: str, quoted=False, escaped=False) -> tuple[int | None, bool, bool]:
    for index, char in enumerate(text):
        if char in "\r\n":
            # A literal newline inside a quoted description invalidates the
            # entire field; keep consuming it rather than speaking its tail.
            # A bracket-ended malformed header can recover on the next line.
            if quoted and (index == 0 or text[index - 1] not in "]】"):
                continue
            return index, quoted, escaped
        if escaped:
            escaped = False
        elif char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char in "]】" and not quoted:
            return index, quoted, escaped
    return None, quoted, escaped


def install(control) -> None:
    control.CTRL_RE = TAG_RE

    def feed(self, delta: str) -> str:
        self._buf += delta
        out = []
        while self._buf:
            discard = getattr(self, "_dh_discard_action_tag", None)
            if discard is not None:
                end, quoted, escaped = _scan_tag(self._buf, *discard)
                if end is None:
                    self._dh_discard_action_tag = (quoted, escaped)
                    self._buf = ""
                    break
                self._buf = self._buf[end + 1:]
                self._dh_discard_action_tag = None
                continue
            positions = [pos for marker in ("[", "【") if (pos := self._buf.find(marker)) >= 0]
            if not positions:
                if self.ready or len(self._buf) >= 8:
                    if not self.ready:
                        self._mark_ready()
                    out.append(self._buf)
                    self._buf = ""
                break
            pos = min(positions)
            if pos:
                out.append(self._buf[:pos])
                self._buf = self._buf[pos:]
                if not self.ready:
                    self._mark_ready()
            end, quoted, escaped = _scan_tag(self._buf)
            if end is None:
                if len(self._buf) > MAX_TAG_CHARS:
                    if not self.ready:
                        self._mark_ready()
                    self._dh_discard_action_tag = (quoted, escaped)
                    self._buf = ""
                break
            tag, self._buf = self._buf[:end + 1], self._buf[end + 1:]
            match = TAG_RE.fullmatch(tag) if len(tag) <= MAX_TAG_CHARS else None
            if match:
                self._take_tag(match[2], match[1])
            elif not self.ready:
                self._mark_ready()
        text = "".join(out)
        transform = body_filter.get()
        return control.strip_spoken_extra(transform(text) if transform else text)

    def flush(self) -> str:
        if not self.ready:
            self._mark_ready()
        tail, self._buf = self._buf, ""
        # Incomplete/oversized metadata is discarded, never sent to TTS.
        if getattr(self, "_dh_discard_action_tag", None) is not None or tail.startswith(("[", "【")):
            return ""
        transform = body_filter.get()
        return control.strip_spoken_extra(transform(tail) if transform else tail)

    control.ReplyControl.feed = feed
    control.ReplyControl.flush = flush
