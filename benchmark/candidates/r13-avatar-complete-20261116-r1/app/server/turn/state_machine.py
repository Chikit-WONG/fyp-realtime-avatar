"""OpenTurn 状态机。

只负责"何时接话 / 何时打断"，不接触模型本身。每 80ms 音频帧调用一次 `on_frame`，
外部（Smart Turn / 文本 EOT）通过 `update_audio_eot` / `update_text_eot` 喂入证据。
状态机以事件（Action）形式向编排层输出决策，由编排层去驱动 ASR / LLM / TTS。

状态:
    LISTENING  监听用户（含用户正在说话）
    ARMED      用户疑似说完，正在收集 EOT 证据
    SPEAKING   助手在播报

动作:
    USER_SPEECH_START   用户开口（在 LISTENING 中）
    SPECULATIVE         进入 ARMED，建议投机启动 LLM
    CANCEL_SPECULATIVE  用户又开口了，取消投机
    COMMIT              确认回合结束，正式生成回复
    INTERRUPT           用户在 SPEAKING 期间插话，停止播报
"""
from __future__ import annotations

import enum
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from ..config import TurnCfg
from .text_eot import looks_incomplete

_COMPACT = re.compile(r"[\s，,。.！!？?、；;：:।]")
# 「我的」「我的意思是」这种短预览，FireRed 也会过提交线。先等一拍，人还在说就回到 LISTENING。
_SHORT_PREVIEW = 6
_SHORT_CONFLICT_HANG = re.compile(r"(?:不知|没想|我想|我的)$")
_SHORT_TEXT_HANG = re.compile(r"(?:就是|我是|那个|这个|然后|但是|因为|所以|我想|我的|我觉得)$")


def _compact_len(text: str) -> int:
    return len(_COMPACT.sub("", text or ""))


class State(str, enum.Enum):
    LISTENING = "LISTENING"
    ARMED = "ARMED"
    SPEAKING = "SPEAKING"


class Action(str, enum.Enum):
    USER_SPEECH_START = "USER_SPEECH_START"
    SPECULATIVE = "SPECULATIVE"
    CANCEL_SPECULATIVE = "CANCEL_SPECULATIVE"
    COMMIT = "COMMIT"
    INTERRUPT = "INTERRUPT"
    REQUEST_EOT_CHECK = "REQUEST_EOT_CHECK"   # 请编排层跑一次 Smart Turn / 文本 EOT
    USER_SPEECH_RESUME = "USER_SPEECH_RESUME"  # 停顿后继续说；可给一次倾听反馈


@dataclass
class Evidence:
    audio_eot: Optional[float] = None   # Smart Turn 概率
    text_eot: Optional[float] = None    # 文本 EOT 概率
    audio_eot_at_ms: float = 0.0
    text_eot_at_ms: float = 0.0
    text: str = ""

    def fused(self, w_audio: float, w_text: float) -> Optional[float]:
        parts = []
        if self.audio_eot is not None:
            parts.append((w_audio, self.audio_eot))
        if self.text_eot is not None:
            parts.append((w_text, self.text_eot))
        if not parts:
            return None
        wsum = sum(w for w, _ in parts)
        return sum(w * p for w, p in parts) / wsum


@dataclass
class Snapshot:
    state: str
    user_speaking: bool
    speech_ms: int
    silence_ms: int
    vad_prob: float
    audio_eot: Optional[float]
    text_eot: Optional[float]
    fused_eot: Optional[float]
    reason: str = ""


@dataclass
class OpenTurn:
    cfg: TurnCfg
    frame_ms: int = 80

    state: State = State.LISTENING
    user_speaking: bool = False
    speech_ms: int = 0          # 当前连续语音时长
    silence_ms: int = 0         # 当前连续静音时长
    turn_speech_ms: int = 0     # 本回合累计语音时长
    last_vad: float = 0.0
    evidence: Evidence = field(default_factory=Evidence)
    armed_since_ms: float = 0.0
    last_eot_check_ms: float = 0.0
    last_reason: str = ""
    incomplete_since_ms: float = 0.0
    text_stable_since_ms: float = 0.0
    high_audio_checks: int = 0
    _early_spec_started: bool = False
    _pause_preview_started: bool = False

    # ------------------------------------------------------------------ utils
    @staticmethod
    def now_ms() -> float:
        return time.monotonic() * 1000.0

    def _reset_turn(self):
        self.user_speaking = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.turn_speech_ms = 0
        self.evidence = Evidence()
        self.armed_since_ms = 0.0
        self.last_eot_check_ms = 0.0
        self.incomplete_since_ms = 0.0
        self.text_stable_since_ms = 0.0
        self.high_audio_checks = 0
        self._early_spec_started = False
        self._pause_preview_started = False

    def snapshot(self) -> Snapshot:
        return Snapshot(
            state=self.state.value,
            user_speaking=self.user_speaking,
            speech_ms=self.speech_ms,
            silence_ms=self.silence_ms,
            vad_prob=self.last_vad,
            audio_eot=self.evidence.audio_eot,
            text_eot=self.evidence.text_eot,
            fused_eot=self.evidence.fused(self.cfg.w_audio, self.cfg.w_text),
            reason=self.last_reason,
        )

    # -------------------------------------------------------------- evidence
    def update_audio_eot(self, prob: float):
        self.evidence.audio_eot = prob
        self.evidence.audio_eot_at_ms = self.now_ms()
        self.high_audio_checks = self.high_audio_checks + 1 if prob >= 0.90 else 0

    def update_text_eot(self, prob: float, text: Optional[str] = None):
        self.evidence.text_eot = prob
        self.evidence.text_eot_at_ms = self.now_ms()
        if text is None:
            return
        new = text.strip()
        old = self.evidence.text
        self.evidence.text = new
        if new != old:
            self.text_stable_since_ms = self.now_ms() if new else 0.0
            self.high_audio_checks = 0
        if (
            new
            and new != old
            and prob < self.cfg.eot_threshold
        ):
            self.incomplete_since_ms = self.now_ms()

    # --------------------------------------------------------------- control
    def on_bot_speaking(self):
        """编排层通知：TTS 音频已开始下发。"""
        self.state = State.SPEAKING
        self._reset_turn()
        self.last_reason = "tts started"

    def on_bot_done(self):
        """编排层通知：播放结束（含客户端排空）。"""
        if self.state == State.SPEAKING:
            self.state = State.LISTENING
            self._reset_turn()
            self.last_reason = "tts finished"

    # ----------------------------------------------------------------- frame
    def on_frame(self, vad_prob: float) -> list[Action]:
        """每个 80ms 帧调用一次，返回本帧触发的动作列表（可能为空）。"""
        self.last_vad = vad_prob
        actions: list[Action] = []
        threshold = (
            self.cfg.interrupt_vad_threshold if self.state == State.SPEAKING else self.cfg.vad_threshold
        )
        is_speech = vad_prob >= threshold

        if is_speech:
            self.speech_ms += self.frame_ms
            self.silence_ms = 0
        else:
            self.silence_ms += self.frame_ms
            self.speech_ms = 0

        if self.state == State.SPEAKING:
            # 打断判定：连续语音超过阈值
            if is_speech and self.speech_ms >= self.cfg.interrupt_min_speech_ms:
                self.state = State.LISTENING
                self._reset_turn()
                self.user_speaking = True
                self.speech_ms = self.cfg.interrupt_min_speech_ms
                self.turn_speech_ms = self.speech_ms
                self.last_reason = "barge-in"
                actions += [Action.INTERRUPT, Action.USER_SPEECH_START]
            return actions

        if self.state == State.LISTENING:
            if not self.user_speaking:
                if is_speech and self.speech_ms >= self.cfg.vad_start_ms:
                    self.user_speaking = True
                    self.turn_speech_ms = self.speech_ms
                    self.evidence = Evidence()
                    self.incomplete_since_ms = 0.0
                    self.text_stable_since_ms = 0.0
                    self.high_audio_checks = 0
                    self.last_reason = "speech start"
                    actions.append(Action.USER_SPEECH_START)
                return actions

            # 用户正在说话
            if is_speech:
                # 静音里已经跑过的端点预览属于上一次停顿。只清证据不够：
                # 那次预览可能已经把一句错误的开头合成出来了。
                if self._early_spec_started or self._pause_preview_started:
                    self._early_spec_started = False
                    self.last_reason = "speech resumed (cancel early spec)"
                    actions.append(Action.CANCEL_SPECULATIVE)
                self.evidence = Evidence()
                self._pause_preview_started = False
                self.incomplete_since_ms = 0.0
                self.text_stable_since_ms = 0.0
                self.high_audio_checks = 0
                self.turn_speech_ms += self.frame_ms
                return actions
            # 静音一开始就转写。等停满 vad_silence 时稿子往往已经有了，
            # 提交落在进入 ARMED 的这一帧，而不是再等一轮解码。
            if (
                not self._pause_preview_started
                and self.frame_ms <= self.silence_ms < self.cfg.vad_silence_ms
                and self.turn_speech_ms >= self.cfg.min_speech_for_turn_ms
            ):
                self._pause_preview_started = True
                self.last_reason = "silence preview"
                actions.append(Action.REQUEST_EOT_CHECK)
            # 静音刚起就开投机，给 LLM/TTS 多抢几十到上百 ms
            early_ms = getattr(self.cfg, "speculative_early_ms", 0) or 0
            if (
                self.cfg.speculative
                and early_ms > 0
                and self.silence_ms >= early_ms
                and self.silence_ms < self.cfg.vad_silence_ms
                and self.turn_speech_ms >= self.cfg.min_speech_for_turn_ms
                and not self._early_spec_started
            ):
                self._early_spec_started = True
                self.last_reason = "early speculative"
                actions.append(Action.SPECULATIVE)
            if self.silence_ms >= self.cfg.vad_silence_ms:
                if self.turn_speech_ms < self.cfg.min_speech_for_turn_ms:
                    # 太短，当作噪声，放弃本回合
                    self._reset_turn()
                    self.last_reason = "too short, dropped"
                    return actions
                self.state = State.ARMED
                self.armed_since_ms = self.now_ms()
                self.last_eot_check_ms = self.armed_since_ms
                self.last_reason = "silence -> armed"
                if not self._pause_preview_started:
                    actions.append(Action.REQUEST_EOT_CHECK)
                self._pause_preview_started = False
                # 若还没开过投机，这里补开；已 early 开过则不再重复
                if self.cfg.speculative and not self._early_spec_started:
                    actions.append(Action.SPECULATIVE)
                actions.extend(self.try_commit())
            return actions

        if self.state == State.ARMED:
            if is_speech and self.speech_ms >= self.frame_ms * 2:
                # 用户又说了，回到 LISTENING
                self.state = State.LISTENING
                self.user_speaking = True
                self.turn_speech_ms += self.speech_ms
                self.evidence = Evidence()
                self.incomplete_since_ms = 0.0
                self.text_stable_since_ms = 0.0
                self.high_audio_checks = 0
                self._pause_preview_started = False
                self.last_reason = "speech resumed"
                # 中文停顿定稿也会先跑 LLM，投机开关关掉时仍要取消。
                actions.append(Action.CANCEL_SPECULATIVE)
                actions.append(Action.USER_SPEECH_RESUME)
                return actions

            actions.extend(self.try_commit())
            if (
                Action.COMMIT not in actions
                and self.now_ms() - self.last_eot_check_ms >= self.cfg.recheck_interval_ms
            ):
                self.last_eot_check_ms = self.now_ms()
                actions.append(Action.REQUEST_EOT_CHECK)
            return actions

        return actions

    def maybe_joint_commit(self) -> list[Action]:
        """静音已开始，而且声音和文本都过了提交线：不必再攒满 VAD 静音。

        端点预览往往在第一帧静音里就返回。分数已经够提交时，再等下一帧只是把
        回复整体推迟。句子看起来没说完，或者任一路没过线，仍交给原来的 ARMED 流程。
        """
        if self.state != State.LISTENING or not self.user_speaking:
            return []
        if self.silence_ms <= 0 or self.turn_speech_ms < self.cfg.min_speech_for_turn_ms:
            return []
        audio = self.evidence.audio_eot
        text_p = self.evidence.text_eot
        if audio is None or text_p is None:
            return []
        if audio < self.cfg.eot_threshold or text_p < self.cfg.eot_threshold:
            return []
        spoken = (self.evidence.text or "").strip()
        if not spoken or looks_incomplete(spoken):
            return []
        if _compact_len(spoken) <= _SHORT_PREVIEW:
            return []
        self.last_reason = f"joint eot audio={audio:.2f} text={text_p:.2f}"
        actions: list[Action] = []
        self._commit(actions)
        return actions

    def try_commit(self) -> list[Action]:
        """证据已经齐时立刻提交。解码在两帧之间返回时不必再等下一帧。"""
        if self.state != State.ARMED:
            return []
        # 续说第一帧尚未达到两帧确认条件，但不能沿用上次停顿的证据
        # 提交。此入口也由异步 EOT 回调调用，必须统一保护。
        if self.speech_ms > 0:
            return []
        actions: list[Action] = []
        armed_ms = self.now_ms() - self.armed_since_ms
        fused = self.evidence.fused(self.cfg.w_audio, self.cfg.w_text)
        # 双路证据都到且很高：不必等满 hard_timeout / 下一次 recheck
        both = self.evidence.audio_eot is not None and self.evidence.text_eot is not None
        early = getattr(self.cfg, "early_commit_eot", 0.72)
        # 音频判停先到且足够高时可以单独落锤，但要先留出一口气的时间。
        # 句中停顿常在 200–400ms，立刻落锤会把后半句切成打断，前半句的识别
        # 还没跑完就被新回合清掉。
        single_min = getattr(self.cfg, "single_evidence_eot", 0.9)
        single_hold = getattr(self.cfg, "single_evidence_hold_ms", 320)
        if (
            self.evidence.audio_eot is not None
            and self.evidence.text_eot is None
            and self.evidence.audio_eot >= single_min
            and armed_ms >= single_hold
        ):
            self.last_reason = f"audio eot={self.evidence.audio_eot:.2f}"
            self._commit(actions)
            return actions
        # 单路证据不走融合快路径：音频分再高也要先等 single_hold。
        # 文本分低于提交线时，不许被音频分抬过线。句中换气（如「今天」后）
        # 会把后半句切成下一轮；继续听，直到宽限/armed_max 或用户接着说。
        has_text = bool((self.evidence.text or "").strip())
        # FireRed 略低于提交线（0.40–0.55）且不像悬挂半句时，仍允许被音频分抬过线。
        # 低于 0.40 或 looks_incomplete 的继续挡住融合，避免「然后 / 没想」被 Smart Turn 拽走。
        text_eot = self.evidence.text_eot
        text_incomplete = (
            text_eot is not None
            and text_eot < self.cfg.eot_threshold
            and (
                text_eot < 0.40
                or looks_incomplete(self.evidence.text or "")
            )
        )
        if not both or text_incomplete:
            fused = None
        armed_max = getattr(self.cfg, "armed_max_ms", 0) or 0
        grace = getattr(self.cfg, "incomplete_grace_ms", 0) or 0
        waiting_asr = (not has_text) and armed_max > 0
        incomplete_hold = (
            text_incomplete
            and has_text
            and grace > 0
            and looks_incomplete(self.evidence.text)
        )
        complete_hold = (
            text_incomplete
            and has_text
            and not looks_incomplete(self.evidence.text)
        )
        can_fuse = fused is not None and not self._hold_short_preview(armed_ms, single_hold)
        if can_fuse and fused >= self.cfg.eot_threshold:
            self.last_reason = f"eot fused={fused:.2f}"
            self._commit(actions)
        elif can_fuse and both and fused >= early:
            self.last_reason = f"early eot fused={fused:.2f}"
            self._commit(actions)
        elif complete_hold and self._settled_commit(armed_ms, single_min, single_hold, actions):
            return actions
        elif incomplete_hold:
            if self.incomplete_since_ms <= 0:
                self.incomplete_since_ms = self.armed_since_ms or self.now_ms()
            waited = self.now_ms() - self.incomplete_since_ms
            if armed_max and armed_ms >= armed_max:
                self.last_reason = f"armed max {int(armed_ms)}ms"
                self._commit(actions)
            elif waited >= grace:
                self.last_reason = f"incomplete grace {int(waited)}ms"
                self._commit(actions)
        elif waiting_asr:
            if armed_ms >= armed_max:
                self.last_reason = f"armed max {int(armed_ms)}ms"
                self._commit(actions)
        elif self._short_text_commit(actions):
            return actions
        elif self._settled_commit(armed_ms, single_min, single_hold, actions):
            return actions
        elif self._short_ready_commit(armed_ms, single_hold, actions):
            return actions
        elif self._short_conflict_commit(actions):
            return actions
        elif self._hold_low_text_eot(armed_ms, armed_max, actions):
            return actions
        elif armed_ms >= self.cfg.hard_timeout_ms:
            self.last_reason = f"hard timeout {int(armed_ms)}ms"
            self._commit(actions)
        return actions

    def _hold_short_preview(self, armed_ms: float, single_hold: int) -> bool:
        """短预览即使融合分够，也先等 single_hold，避免「我的一」第一次检查就交卷。"""
        n = _compact_len(self.evidence.text or "")
        return 0 < n <= _SHORT_PREVIEW and armed_ms < single_hold

    def _short_conflict_commit(self, actions: list[Action]) -> bool:
        """End a stable Chinese short answer when audio repeatedly says it ended."""
        hold = self.cfg.short_conflict_silence_ms
        spoken = (self.evidence.text or "").strip()
        if (
            hold <= 0
            or self.silence_ms < hold
            or not 3 <= _compact_len(spoken) <= 6
            or looks_incomplete(spoken)
            or _SHORT_CONFLICT_HANG.search(spoken)
            or self.evidence.text_eot is None
            or self.evidence.text_eot >= 0.15
            or self.high_audio_checks < 2
            or not self.text_stable_since_ms
            or self.now_ms() - self.text_stable_since_ms < 320
            or self.now_ms() - self.evidence.audio_eot_at_ms > 250
        ):
            return False
        self.last_reason = f"short conflict audio={self.evidence.audio_eot:.2f} text={self.evidence.text_eot:.2f}"
        self._commit(actions)
        return True

    def _short_text_commit(self, actions: list[Action]) -> bool:
        """完整高分中文短句在稳定静音后提交，避免低音频分拖到硬超时。"""
        spoken = (self.evidence.text or "").strip()
        text_p = self.evidence.text_eot
        if (
            self.cfg.short_text_silence_ms <= 0
            or self.silence_ms < self.cfg.short_text_silence_ms
            or not 1 <= _compact_len(spoken) <= _SHORT_PREVIEW
            or looks_incomplete(spoken)
            or _SHORT_TEXT_HANG.search(_COMPACT.sub("", spoken))
            or text_p is None
            or text_p < max(self.cfg.short_text_eot_min, self.cfg.eot_threshold)
            or not self.text_stable_since_ms
            or self.now_ms() - self.text_stable_since_ms < self.cfg.short_text_stable_ms
        ):
            return False
        self.last_reason = f"short text ready text={text_p:.2f} silence={self.silence_ms}ms"
        self._commit(actions)
        return True

    def _short_ready_commit(self, armed_ms: float, single_hold: int, actions: list[Action]) -> bool:
        """短句已经不像半句，文本分也过了最低线时，不必空等到 armed_max。

        文本分很低说明还不像说完，继续听。「没想」「我不知」都按住。
        """
        text_p = self.evidence.text_eot
        audio = self.evidence.audio_eot
        spoken = (self.evidence.text or "").strip()
        if audio is None or text_p is None or not spoken or looks_incomplete(spoken):
            return False
        n = _compact_len(spoken)
        if n <= 0 or n > 6 or audio < 0.85 or armed_ms < single_hold:
            return False
        if text_p < 0.15:
            return False
        self.last_reason = f"short ready audio={audio:.2f} text={text_p:.2f}"
        self._commit(actions)
        return True

    def _hold_low_text_eot(self, armed_ms: float, armed_max: int, actions: list[Action]) -> bool:
        """FireRed 明确没说完时，不要 1s 硬超时把「没想」交卷。

        短稿 + 文本分很低：等到 armed_max。印地语长句低分仍走 hard timeout。
        """
        text_p = self.evidence.text_eot
        spoken = (self.evidence.text or "").strip()
        if text_p is None or text_p >= 0.35 or not spoken or armed_max <= 0:
            return False
        settled_min = getattr(self.cfg, "settled_text_min", 0.35)
        if settled_min >= self.cfg.eot_threshold:
            n = _compact_len(spoken)
            # 印地语提交线更高：>4 字低分仍走 hard timeout。中文 5～12 字半句按住。
            if self.cfg.eot_threshold >= 0.68:
                if n > 4:
                    return False
            elif n > 12:
                return False
        if armed_ms >= armed_max:
            self.last_reason = f"armed max {int(armed_ms)}ms"
            self._commit(actions)
            return True
        return True

    def _settled_commit(
        self, armed_ms: float, single_min: float, single_hold: int, actions: list[Action],
    ) -> bool:
        """短接话没有句号时，启发式文本分停在提交线下方，不必再空等 hard_timeout。

        半句（「今天」「然后」）仍走原来的超时。声音分不够高时也继续听。
        """
        text_p = self.evidence.text_eot
        audio = self.evidence.audio_eot
        spoken = (self.evidence.text or "").strip()
        settled_min = getattr(self.cfg, "settled_text_min", 0.35)
        if (
            audio is None
            or text_p is None
            or text_p < settled_min
            or not spoken
            or looks_incomplete(spoken)
        ):
            return False
        if audio >= single_min and armed_ms >= single_hold:
            self.last_reason = f"settled audio={audio:.2f} text={text_p:.2f}"
            self._commit(actions)
            return True
        settled_hold = getattr(self.cfg, "settled_hold_ms", 480)
        soft = min(self.cfg.hard_timeout_ms, max(single_hold, settled_hold))
        if audio >= self.cfg.eot_threshold and armed_ms >= soft:
            self.last_reason = f"settled hold audio={audio:.2f} text={text_p:.2f}"
            self._commit(actions)
            return True
        return False

    def _commit(self, actions: list[Action]):
        # COMMIT 后进入 SPEAKING 前的过渡期：编排层会在 TTS 首包时调用 on_bot_speaking。
        # 为避免过渡期间重复 COMMIT，先切到 SPEAKING（用户此时插话按打断处理）。
        self.state = State.SPEAKING
        self._reset_turn()
        actions.append(Action.COMMIT)
