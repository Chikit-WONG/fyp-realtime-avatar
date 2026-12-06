"""Worker-window admission and generation-only budgets for plain listening.

This module never changes a media clock or drops frames. A worker which does
not publish the versioned protocol keeps the existing admission policy.
"""
from collections import defaultdict, deque
import math
import os
import time

from . import av_trace


def enabled():
    return os.getenv('DH_ADAPTIVE_LISTEN', '0') == '1'


class ListenBudget:
    def __init__(self):
        self.disabled = False
        self.proof_disabled = False
        self.decoder_deadline_disabled = False
        self.interrupt_window_disabled = False
        self.run = None
        self.generation = 0
        self.supported = False
        self.wait_poll = False
        self.windows = {}
        self.ready_at = {}
        self.idle_state = {}
        self.pending_decoders = {}
        self._opening_hold = None
        self._opening_delivery = None
        self.last_event = 0.
        self.margin = .15
        self.low_episode = False
        self.samples = defaultdict(lambda: deque(maxlen=32))
        self.producer_samples = defaultdict(lambda: deque(maxlen=32))

    @property
    def active(self):
        return enabled() and not self.disabled

    def reset(self, run, generation=0):
        if run != self.run:
            self.samples.clear()
            self.producer_samples.clear()
            self.margin = .15
            self.wait_poll = False
            self.supported = False
        self.run, self.generation = run, generation
        self.windows.clear()
        self.ready_at.clear()
        self.idle_state.clear()
        self.pending_decoders.clear()
        self._opening_hold = None
        self._opening_delivery = None
        self.low_episode = False
        self.last_event = time.monotonic()

    def observe(self, run, event, payload):
        if not self.active:
            return
        generation = int(payload.get('generation', 0))
        if run != self.run or generation > self.generation:
            self.reset(run, generation)
        if generation < self.generation:
            return
        if event == 'audio_window' and payload.get('budget_protocol') == 1:
            try:
                index = int(payload['index'])
                first, end = int(payload['first_frame']), int(payload['end_frame'])
                required = float(payload['required_audio_sec'])
                if first < 0 or end <= first or not math.isfinite(required) or required <= 0:
                    return
            except (KeyError, TypeError, ValueError):
                return
            self.supported = True
            self.wait_poll = payload.get('rewind_wait_poll') is True
            self.windows[index] = (first, end, required)
            self.last_event = time.monotonic()
            self.idle_state.pop(index, None)
            self.pending_decoders.pop(index, None)
            if (not payload.get('ready') and payload.get('idle_proof') == 1
                    and payload.get('main_waiting_pcm') is True):
                self.idle_state[index] = (payload.get('producer_ready') is True,
                                          payload.get('decoder_idle') is True,
                                          self.last_event)
                if payload.get('decoder_pending') is True:
                    self.pending_decoders[index] = True
            if payload.get('ready'):
                self.ready_at.setdefault(index, self.last_event)
            av_trace.event('listen_window', run=run, generation=generation, index=index,
                           first=first, end=end, required=required, ready=bool(payload.get('ready')),
                           idle_proof=payload.get('idle_proof'),
                           producer_ready=payload.get('producer_ready'), decoder_idle=payload.get('decoder_idle'),
                           decoder_pending=payload.get('decoder_pending'))
        elif event == 'chunk':
            index = int(payload.get('index', -1))
            delivery = self._opening_delivery
            if (delivery is not None and index in delivery['windows']
                    and payload.get('budget_protocol') == 1
                    and payload.get('role') == 'steady'
                    and payload.get('service_frames') == delivery['windows'][index][1]-delivery['windows'][index][0]):
                delivery['completed'].add(index)
            self.windows.pop(index, None)
            self.ready_at.pop(index, None)
            self.idle_state.pop(index, None)
            self.pending_decoders.pop(index, None)
            self.last_event = time.monotonic()
            if payload.get('role') != 'steady' or payload.get('budget_protocol') != 1:
                return
            try:
                seconds = float(payload['service_ms']) / 1000
                frames = int(payload['service_frames'])
                if frames > 0 and math.isfinite(seconds) and seconds > 0:
                    self.samples[frames].append(seconds)
                    producer = payload.get('step0_ms')
                    if producer is not None:
                        producer = float(producer)/1000
                        if math.isfinite(producer) and producer > 0:
                            self.producer_samples[frames].append(producer)
                    self.margin = max(.15, self.margin - .01)
                    av_trace.event('listen_service', run=run, generation=generation,
                                   index=index, frames=frames, seconds=seconds)
            except (KeyError, TypeError, ValueError):
                pass

    def service(self, frames, fps):
        """Use wall time after PCM was available, through decoded frame emit.

        Never scale a long stage down to predict a short one. Until a short
        stage is measured, a full-stage estimate is the conservative fallback.
        """
        samples = self.samples.get(frames)
        if samples:
            ordered = sorted(samples)
            return ordered[math.ceil(len(ordered) * .95) - 1]
        # A long idle stage can overlap its step0 with PCM waiting. Do not
        # infer a faster fresh opening from that overlap until measured.
        larger = [(size, x) for size, values in self.samples.items() if size >= frames for x in values]
        return max([max(.4, frames/fps)] + [max(size/fps, x) for size, x in larger])

    def reserve(self, stage_frames, fps):
        values = list(self.samples.get(stage_frames, ()))
        # A single measured 1.8s VAE stall disappeared from P95 once there
        # were 20 samples. Keep the recent tail for inventory, separately
        # from the typical service estimate used to compare opening paths.
        tail = max(values, default=self.service(stage_frames, fps))
        try:
            minimum = float(os.getenv('DH_LISTEN_MIN_RESERVE_SEC', '0'))
            if not math.isfinite(minimum) or minimum < 0:
                minimum = 0.
        except ValueError:
            minimum = 0.
        return max(minimum, stage_frames / fps, tail + self.margin)

    def opening_inflight(self, live, frames):
        remaining = self._opening_decoder_remaining(live)
        if remaining is not None:
            return remaining
        # With an unfunded next window and no decode outstanding, the new
        # worker can handle undo directly in its PCM wait. Only the owning
        # producer's already-submitted step0 may still have to finish.
        if self.wait_poll and not self.ready_at and self.windows:
            index = min(self.windows)
            first, end, required = self.windows[index]
            if required > live.fed_sec + 1e-9:
                state = self.idle_state.get(index) if not self.proof_disabled else None
                if state is not None:
                    producer_ready, decoder_idle, observed = state
                    if (self.run == live.run_id
                            and self.generation == getattr(live, '_rewind_generation', self.generation)
                            and producer_ready and decoder_idle and time.monotonic()-observed <= .3):
                        return 0.
                    return self.service(frames, live.fps)
                values = self.producer_samples.get(end-first)
                if values:
                    return max(values)
        return self.service(frames, live.fps)

    def fresh_service(self, frames):
        """Bound a fresh stage without assuming step0 was prefetched."""
        samples, producer = self.samples.get(frames), self.producer_samples.get(frames)
        if not samples or not producer or len(samples) < 3 or len(producer) < 3:
            return None
        return max(samples)+max(producer)

    def _opening_decoder_remaining(self, live):
        """Estimate only the decoder tail of a confirmed PCM-wait boundary."""
        if (os.getenv('DH_OPENING_DECODER_DEADLINE', '0') != '1'
                or not self.active or not self.supported or not self.wait_poll
                or self.proof_disabled or self.decoder_deadline_disabled or self.run != live.run_id
                or self.generation != getattr(live, '_rewind_generation', self.generation)):
            return None
        waiting = [(i,w) for i,w in self.windows.items() if w[2] > live.fed_sec+1e-9]
        if len(waiting) != 1:
            return None
        index, window = waiting[0]
        state = self.idle_state.get(index)
        now = time.monotonic()
        if (state is None or not state[0] or state[1] or not self.pending_decoders.get(index)
                or not 0 <= now-state[2] <= .3):
            return None
        ready = [(i,self.windows[i]) for i in sorted(self.ready_at) if i in self.windows]
        if not ready:
            delivery = self._valid_opening_delivery(live)
            if delivery is not None:
                return max(.05,delivery['deadline']-now)
            return None
        if (any(i >= index or w[2] > live.fed_sec+1e-9 for i,w in ready)
                or ready[-1][1][1] != window[0]
                or any(a[1][1] != b[1][0] for a,b in zip(ready,ready[1:]))):
            return None
        deadlines = []
        for i,(first,end,_) in ready:
            samples = self.samples.get(end-first)
            if not samples or len(samples) < 3:
                return None
            deadline = self.ready_at[i]+max(samples)+.04
            if deadline < now:
                return None  # An overdue stage disproves this estimate.
            deadlines.append(deadline)
        remaining = max(.05,max(deadlines)-now)
        av_trace.event('opening_decoder_deadline', run=self.run, generation=self.generation,
                       waiting_index=index, remaining_ms=remaining*1000)
        return remaining

    def committed_head(self, live):
        return max([live.video_frames] + [end for index, (_, end, _) in self.windows.items()
                                         if index in self.ready_at])

    def _valid_opening_delivery(self, live):
        delivery = self._opening_delivery
        if (delivery is None or os.getenv('DH_OPENING_DECODER_DEADLINE','0') != '1'
                or not self.active or not self.supported or not self.wait_poll
                or self.proof_disabled or self.decoder_deadline_disabled
                or self.run != live.run_id
                or self.generation != getattr(live,'_rewind_generation',self.generation)
                or delivery['key'][:2] != (self.run,self.generation)):
            return None
        index = delivery['key'][2]
        window, state = self.windows.get(index), self.idle_state.get(index)
        now = time.monotonic()
        if (window is None or window != delivery['waiting_window']
                or window[2] <= live.fed_sec+1e-9 or state is None or not state[0]
                or not (state[1] or self.pending_decoders.get(index))
                or not 0 <= now-state[2] <= .3 or now >= delivery['deadline']
                or any(i not in delivery['windows'] for i in self.ready_at)):
            return None
        for i, original in delivery['windows'].items():
            if i in self.ready_at:
                if self.windows.get(i) != original:
                    return None
            elif i not in delivery['completed']:
                return None
        return delivery

    def hold_opening_window(self, live, video, reserve):
        """Keep the next PCM window unfunded while proven JPEGs finish.

        This does not admit an opening or change picture selection. The
        ordinary opening gate still waits for the actual JPEG prefix.
        """
        if not isinstance(reserve, (int,float)) or not math.isfinite(reserve) or reserve <= 0:
            return False
        remaining = self._opening_decoder_remaining(live)
        delivery = self._valid_opening_delivery(live)
        if remaining is None and delivery is not None:
            remaining = max(.05,delivery['deadline']-time.monotonic())
        if (remaining is None or getattr(video, '_display', None) != 'listen'
                or getattr(video, '_awaiting_epoch', True)
                or getattr(video, '_retiring_pending', True)
                or getattr(video, '_retiring_range', None) is not None
                or getattr(video, '_drawn_run_id', None) != live.run_id
                or getattr(video, '_drawn', None) is None
                or getattr(video, '_drawn_pts', None) is None):
            return False
        from . import avatar_actions
        if avatar_actions.busy(live, include_pending=False):
            return False
        frames = getattr(video, '_frames', None)
        idle, retiring = getattr(video, '_is_idle_pts', None), getattr(video, '_is_retiring_pts', None)
        if frames is None or not callable(idle) or not callable(retiring):
            return False
        next_index, previous_pts = int(video._drawn)+1, video._drawn_pts
        count = 0
        for index,pts,_,run in frames:
            if (run,index) in getattr(video, '_seen_frames', ()):
                continue
            if (run != live.run_id or index != next_index or not idle(pts) or retiring(pts)
                    or abs(pts-previous_pts-1/live.fps) > 1e-9):
                return False
            count += 1
            next_index, previous_pts = index+1, pts
        if delivery is None:
            if any(i not in self.windows for i in self.ready_at):
                return False
            ready = {i:self.windows[i] for i in sorted(self.ready_at)}
            waiting = [(i,w) for i,w in self.windows.items() if w[2] > live.fed_sec+1e-9]
            if not ready or len(waiting) != 1:
                return False
            index, window = waiting[0]
            delivery = dict(key=(self.run,self.generation,index),first=min(w[0] for w in ready.values()),
                            end=window[0],required=window[2],waiting_window=window,
                            windows=ready,completed=set())
        if not delivery['first'] <= next_index < delivery['end']:
            return False
        pending = delivery['end']-next_index
        coverage = count/live.fps
        if (coverage+1e-9 < remaining+1/live.fps
                or (count+pending)/live.fps+1e-9 < reserve):
            return False
        now = time.monotonic()
        key = delivery['key']
        previous = self._opening_hold
        deadline = now+remaining
        if previous is not None and previous[0] == key:
            deadline = min(deadline,previous[1])
        self._opening_hold = key,deadline
        if now >= deadline:
            return False
        delivery['deadline'] = deadline
        self._opening_delivery = delivery
        if previous is None or previous[0] != key:
            av_trace.event('opening_inflight_hold',run=self.run,generation=self.generation,
                           ready_ms=coverage*1000,pending_ms=pending/live.fps*1000,
                           decoder_ms=remaining*1000,reserve_ms=reserve*1000)
        return True

    def cushion_deadline(self, run, generation, first, end, fps):
        """Latest measured next-stage completion minus pictures already ready.

        This is an absolute deadline, so polling cannot count elapsed GPU work
        twice. Missing PCM readiness or same-size measurements keeps the fixed
        cushion. Never predict a short stage by scaling a larger stage.
        """
        if (not self.active or not self.supported or self.run != run
                or self.generation != generation or end <= first):
            return None
        for index, (start, stop, _) in sorted(self.windows.items()):
            if start != end or index not in self.ready_at:
                continue
            samples = self.samples.get(stop-start)
            if not samples:
                return None
            expected = self.ready_at[index] + max(samples) + .04
            if expected < time.monotonic():
                # An overdue decoder disproves this prediction.
                return None
            return expected - (end-first)/fps
        return None

    def target(self, live, cursor, queued_seconds, *, reserve_floor=0.):
        if not self.active or not self.supported or self.run != live.run_id:
            return None
        # No announced window means no extra input is needed yet. Falling
        # through to the old two-stage feed here would undo exact admission.
        if not self.windows:
            if time.monotonic() - self.last_event > max(2., 2*self.service(round(live.STEADY_CHUNK_SEC*live.fps), live.fps)):
                # Lost window metadata must not park the channel forever.
                # A source-clock target remains bounded even if polled again.
                av_trace.event('listen_window_recovery', run=live.run_id)
                return max(live.fed_sec, live._next_required_audio(live.video_frames/live.fps))
            return live.fed_sec
        index = min(self.windows)
        first, end, required = self.windows[index]
        age = time.monotonic() - self.ready_at.get(index, time.monotonic())
        if queued_seconds > .30:
            self.low_episode = False
        elif (queued_seconds <= .15 and not self.low_episode
              and age > self.service(end-first, live.fps)):
            self.margin += .20
            self.low_episode = True
            av_trace.event('listen_low_water', run=live.run_id, index=index,
                           queued=queued_seconds, ready_age=age, margin=self.margin)
        waiting = [(i, window) for i, window in sorted(self.windows.items())
                   if window[2] > live.fed_sec + 1e-9]
        if not waiting:
            return live.fed_sec
        _, (first, end, required) = waiting[0]
        reserve = max(reserve_floor, self.reserve(max(1, end - first), live.fps))
        # Only actual queued pictures can keep the player alive. A generated
        # counter whose JPEG never arrived must not prevent recovery feeding.
        if queued_seconds + 1e-6 >= reserve and first / live.fps - cursor > reserve:
            return live.fed_sec
        return required
