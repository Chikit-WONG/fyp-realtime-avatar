'use strict';
// One visual session, one monotonic frame timeline. No fetches or task keys.
// Identity/JPEG integrity is verified by the authenticated gateway and codec.
(() => {
const DEFAULT_CLOCK = {
  now: () => performance.now(),
  setTimeout: (fn, ms) => setTimeout(fn, ms), clearTimeout: id => clearTimeout(id),
  requestAnimationFrame: fn => requestAnimationFrame(fn),
  cancelAnimationFrame: id => cancelAnimationFrame(id),
};
function integer(value, name) {
  if (!Number.isSafeInteger(value) || value < 0) throw new TypeError('Invalid ' + name);
  return value;
}
function operationId() {
  const bytes = new Uint8Array(16); globalThis.crypto.getRandomValues(bytes);
  return Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('');
}
class ContinuousPlayer {
  constructor({audioContext, canvas, referenceSha, onPresented = () => {}, onEvent = () => {},
    decodeFrame, clock = DEFAULT_CLOCK, outputDestination = null, initialBufferSeconds = .55,
    initialInputEpoch = 0, maxRenderAheadFrames = 43} = {}) {
    if (!audioContext || !canvas?.getContext || !/^[a-f0-9]{64}$/.test(referenceSha || ''))
      throw new TypeError('AudioContext, canvas and reference SHA256 required');
    if (initialBufferSeconds !== .55) throw new RangeError('This experiment fixes first buffering at 0.55 seconds');
    if (![43, 53, 64].includes(maxRenderAheadFrames)) throw new RangeError('Receipt lead must be 43, 53 or 64 frames');
    this.context = audioContext; this.canvas = canvas; this.ctx = canvas.getContext('2d');
    this.referenceSha = referenceSha; this.clock = clock; this.onPresented = onPresented; this.onEvent = onEvent;
    this.decodeFrame = decodeFrame || globalThis.LiveActMediaWire?.decodeFrame;
    if (typeof this.decodeFrame !== 'function') throw new TypeError('Load LiveActMediaWire or inject decodeFrame');
    this.outputDestination = outputDestination; this.initialBufferSeconds = initialBufferSeconds;
    this.maxRenderAheadFrames = maxRenderAheadFrames;
    this.inputEpoch = integer(initialInputEpoch, 'initial input epoch'); this.mutedThroughEpoch = -1;
    this.pendingSplice = null; this.lastAck = null; this.lastPacketEpoch = initialInputEpoch; this.epochBoundaries = [];
    this.receivedFrames = 0; this.drawnFrames = 0; this.lastFrameIndex = null; this.playedSamples = 0;
    this.queue = []; this.audioWindows = []; this.sources = new Set(); this.tail = Promise.resolve(); this.decodingSpan = null;
    this.generation = 0; this.closed = false; this.failure = null; this.nextStart = null;
    this.timer = null; this.raf = null; this.underflowTimer = null; this.underflow = null;
    this.lastCoverageEnd = null; this.lastDrawAt = null; this.maxDrawGapMs = 0;
    this.lastRafAt = null; this.lastRafIntervalMs = null; this.maxRafIntervalMs = 0; this.rafCallbackCount = 0;
    this.lastDrawTimerAt = null; this.lastDrawTimerIntervalMs = null; this.drawTimerCallbackCount = 0;
    this.lastDrawTimerOverdueMs = null; this.maxDrawTimerOverdueMs = 0;
    this.oldVisualFramesAfterInterrupt = 0; this.interruptCount = 0;
    this._event('player_created', {initial_buffer_seconds: .55, max_render_ahead_frames: this.maxRenderAheadFrames});
  }
  _event(type, detail = {}) {
    try { this.onEvent({type, at_ms: this.clock.now(), audio_context_s: this.context.currentTime,
      input_epoch: this.inputEpoch, ...detail}); } catch { /* Observers cannot break playback. */ }
  }
  _assertOpen() {
    if (this.closed) throw new Error('Continuous player closed');
    if (this.failure) throw this.failure;
    if (this.context.state === 'closed') throw new Error('AudioContext closed');
  }
  receive(packet) {
    // Serialize actual decode/schedule, including callers that do not await.
    const generation = this.generation, receiveCallMs = this.clock.now();
    const work = this.tail.then(async () => {
      if (this.closed || generation !== this.generation) return {cancelled: true};
      this._assertOpen();
      try { return await this._receive(packet, generation, receiveCallMs); }
      catch (error) {
        if (!this.closed && generation === this.generation) {
          this.failure = error; this._stopAllAudio();
          this._event('player_error', {reason: String(error.message || error).slice(0, 200)});
        }
        throw error;
      }
    });
    this.tail = work.catch(() => {}); return work;
  }
  async _receive(packet, generation, receiveCallMs) {
    if (packet?.type !== 'media') throw new TypeError('Expected decoded media packet');
    const startFrame = integer(packet.frame_start, 'frame_start');
    const epoch = integer(packet.input_epoch, 'input_epoch');
    if (packet.fps !== 20 || packet.sample_rate !== 48000) throw new RangeError('Expected native 20 fps / 48 kHz PCM');
    if (!Array.isArray(packet.frames) || !packet.frames.length || packet.frames.length > 32)
      throw new RangeError('Expected 1-32 native frames');
    if (startFrame === 0 && packet.frames.length > 21) throw new RangeError('First native block has at most 21 frames');
    if (startFrame !== this.receivedFrames) throw new Error('Non-contiguous session frame_start');
    if (epoch < this.lastPacketEpoch || epoch > this.inputEpoch + (this.pendingSplice ? 1 : 0))
      throw new Error('Unexpected packet input epoch');
    if (packet.reference_sha256 !== undefined && packet.reference_sha256 !== this.referenceSha)
      throw new Error('Reference binding differs');
    if (!(packet.audio instanceof Uint8Array) || packet.audio.length !== packet.frames.length * 4800)
      throw new RangeError('PCM duration must match native frame span');
    const endFrame = startFrame + packet.frames.length;
    for (const boundary of this.epochBoundaries) {
      if (epoch < boundary.epoch ? endFrame > boundary.frame : startFrame < boundary.frame)
        throw new Error('Packet crosses its input epoch boundary');
    }
    if (endFrame - this.drawnFrames > this.maxRenderAheadFrames) {
      this._event('ahead_bound_exceeded', {received_end_frame: endFrame, drawn_frames: this.drawnFrames});
      throw new RangeError('Server lead exceeds ' + this.maxRenderAheadFrames + ' actually presented frames');
    }
    const decodeStarted = this.clock.now();
    // Only safe native timing/cursor fields, never raw frames, PCM or keys.
    const nativeTiming = {frame_start: startFrame, frames: packet.frames.length,
      input_epoch: epoch, packet_input_epoch: epoch, reference_sha256: this.referenceSha,
      max_render_ahead_frames: this.maxRenderAheadFrames};
    for (const key of ['claim_id', 'claim_consumed_frames', 'claim_required_frames'])
      if (Number.isSafeInteger(packet[key]) && packet[key] >= 0) nativeTiming[key] = packet[key];
    for (const key of ['claim_to_emit_ms', 'input_and_playback_gate_wait_ms', 'jpeg_encode_wall_ms',
      'pcm_decode_host_wall_ms', 'pcm_rank_status_host_wall_ms', 'pcm_prepare_host_wall_ms',
      'pcm_plan_broadcast_host_wall_ms', 'pcm_snapshot_attach_host_wall_ms'])
      if (Number.isFinite(packet[key]) && packet[key] >= 0) nativeTiming[key] = packet[key];
    if (Number.isSafeInteger(packet.pcm_snapshot_bytes) && packet.pcm_snapshot_bytes >= 0 && packet.pcm_snapshot_bytes <= 17280000)
      nativeTiming.pcm_snapshot_bytes = packet.pcm_snapshot_bytes;
    if (typeof packet.pcm_decoded === 'boolean') nativeTiming.pcm_decoded = packet.pcm_decoded;
    if (packet.pcm_scope === 'Full immutable PCM; CPU host calls; Gloo includes rendezvous; not pure GPU or network timings')
      nativeTiming.pcm_scope = packet.pcm_scope;
    if (packet.audio_stage_wall_ms && typeof packet.audio_stage_wall_ms === 'object') {
      const stages = {};
      for (const key of ['audio_load_wall_ms', 'audio_resample_wall_ms', 'audio_embedding_wall_ms'])
        if (Number.isFinite(packet.audio_stage_wall_ms[key]) && packet.audio_stage_wall_ms[key] >= 0)
          stages[key] = packet.audio_stage_wall_ms[key];
      if (Object.keys(stages).length) nativeTiming.audio_stage_wall_ms = stages;
    }
    if (packet.audio_stage_scope === 'Rank-zero host call wall times; no CUDA synchronization; not pure GPU timings')
      nativeTiming.audio_stage_scope = packet.audio_stage_scope;
    if (typeof packet.audio_stage_failed === 'boolean') nativeTiming.audio_stage_failed = packet.audio_stage_failed;
    this._event('native_media_received', {...nativeTiming, receive_call_ms: receiveCallMs,
      serialized_decode_start_ms: decodeStarted, serialized_wait_ms: Math.max(0, decodeStarted - receiveCallMs),
      wire_body_decode_completed_no_later_than_ms: receiveCallMs,
      clock_scope: 'Browser receive entry follows decoded wire packet; no server/browser clock synchronization or network one-way latency measured.'});
    this.decodingSpan = {startFrame, endFrame, epoch};
    // allSettled ensures partially decoded ImageBitmaps can be closed on failure.
    const decoded = await Promise.allSettled(packet.frames.map(frame => Promise.resolve().then(() => this.decodeFrame(frame))));
    this.decodingSpan = null;
    const images = decoded.filter(x => x.status === 'fulfilled').map(x => x.value);
    const failed = decoded.find(x => x.status === 'rejected');
    if (this.closed || generation !== this.generation || failed) {
      images.forEach(image => { try { image.close?.(); } catch {} });
      if (failed && !this.closed) throw failed.reason;
      return {cancelled: true};
    }
    const jpegDecodeCompleteMs = this.clock.now();
    const now = this.context.currentTime;
    const start = this.nextStart === null ? now + .55 : Math.max(this.nextStart, now);
    const duration = packet.frames.length / 20;
    if (this.nextStart !== null && start > this.nextStart + 1e-6)
      this._event('audio_schedule_gap', {gap_seconds: start - this.nextStart, from_frame: startFrame});
    const buffer = this.context.createBuffer(1, packet.audio.length / 2, 48000);
    const channel = buffer.getChannelData(0), view = new DataView(packet.audio.buffer, packet.audio.byteOffset, packet.audio.byteLength);
    for (let i = 0; i < channel.length; i++) channel[i] = view.getInt16(i * 2, true) / 32768;
    const window = {start, end: start + duration, startFrame, endFrame, epoch, buffer, source: null,
      audioState: 'pending', offsetSeconds: null};
    this.audioWindows.push(window); this.nextStart = window.end;
    for (let i = 0; i < images.length; i++) this.queue.push({image: images[i],
      index: startFrame + i, epoch, target: start + i / 20});
    this.receivedFrames = endFrame; this.lastPacketEpoch = epoch;
    this._maybeStartAudio(window);
    this._event('media_scheduled', {...nativeTiming, frame_start: startFrame, frame_end: endFrame,
      packet_input_epoch: epoch, frames: images.length, start_context_s: start, end_context_s: window.end,
      receive_call_ms: receiveCallMs, jpeg_decode_complete_ms: jpegDecodeCompleteMs,
      decode_ms: jpegDecodeCompleteMs - decodeStarted, audio_state: window.audioState,
      queued_visual_frames: this.queue.length});
    this._arm(); return {frame_start: startFrame, frame_end: endFrame, start_context_s: start};
  }
  _audioAllowed(window) {
    return !this.pendingSplice && window.epoch === this.inputEpoch && window.epoch > this.mutedThroughEpoch;
  }
  _maybeStartAudio(window) {
    if (this.closed || window.audioState !== 'pending') return;
    if (window.epoch <= this.mutedThroughEpoch || window.epoch < this.inputEpoch) {
      window.audioState = 'muted'; window.buffer = null; return;
    }
    if (!this._audioAllowed(window)) return;
    const now = this.context.currentTime, offset = Math.max(0, now - window.start);
    if (now >= window.end) { window.audioState = 'expired'; window.buffer = null; return; }
    const source = this.context.createBufferSource(); source.buffer = window.buffer;
    source.connect(this.context.destination); if (this.outputDestination) source.connect(this.outputDestination);
    window.source = source; window.offsetSeconds = offset; window.audioState = 'scheduled'; this.sources.add(source);
    source.onended = () => {
      // Audio ending never releases the canvas or clears queued real frames.
      this.sources.delete(source); window.source = null; window.buffer = null;
      if (window.audioState === 'scheduled') window.audioState = 'ended';
      try { source.disconnect(); } catch {}
    };
    source.start(Math.max(now, window.start), offset);
    this._event('audio_scheduled', {packet_input_epoch: window.epoch, frame_start: window.startFrame,
      start_context_s: Math.max(now, window.start), offset_seconds: offset,
      is_physical_speaker_measurement: false});
  }
  _stopAllAudio() {
    for (const window of this.audioWindows) if (window.source) {
      const source = window.source; window.audioState = 'muted'; window.buffer = null; window.source = null;
      this.sources.delete(source); try { source.stop(); } catch {} try { source.disconnect(); } catch {}
    }
  }
  _arm() {
    if (this.closed || this.failure || this.timer !== null || !this.queue.length) return;
    const generation = this.generation;
    // The measured browser's RAF callbacks can run at about 15Hz while its
    // timers remain responsive. Use AudioContext deadlines for Canvas calls.
    // This does NOT claim the physical display compositor presents at 20Hz.
    // A past-due frame has no artificial 1ms/RAF wait. Tiny positive waits
    // are rounded up only to avoid spinning on quantized audio-clock values.
    const remaining = (this.queue[0].target - this.context.currentTime) * 1000;
    const wait = this.context.state === 'suspended' ? 50
      : remaining > 0 ? Math.max(.5, Math.min(250, remaining)) : 0;
    const timerDueWallMs = this.clock.now() + wait;
    this.timer = this.clock.setTimeout(() => {
      this.timer = null;
      if (this.closed || this.failure || generation !== this.generation) return;
      const at = this.clock.now(); this.drawTimerCallbackCount++;
      if (this.lastDrawTimerAt !== null) this.lastDrawTimerIntervalMs = Math.max(0, at - this.lastDrawTimerAt);
      this.lastDrawTimerAt = at;
      this.lastDrawTimerOverdueMs = Math.max(0, at - timerDueWallMs);
      this.maxDrawTimerOverdueMs = Math.max(this.maxDrawTimerOverdueMs, this.lastDrawTimerOverdueMs);
      // _drawNext still rejects suspended clocks, future and unordered frames.
      // Exactly one actual draw is acknowledged per callback; none are dropped.
      this._drawNext(); this._arm();
    }, wait);
  }
  _drawNext() {
    if (this.closed || this.failure) return;
    const frame = this.queue[0]; if (!frame || this.context.state === 'suspended' || this.context.currentTime < frame.target) return;
    if (frame.index !== this.drawnFrames) { this.failure = new Error('Presentation sequence broken'); this._stopAllAudio(); this._event('player_error', {reason: this.failure.message}); return; }
    try {
      if (this.canvas.width !== frame.image.width) this.canvas.width = frame.image.width;
      if (this.canvas.height !== frame.image.height) this.canvas.height = frame.image.height;
      this.ctx.globalAlpha = 1; this.ctx.drawImage(frame.image, 0, 0);
    } catch (error) { this.failure = error; this._stopAllAudio(); this._event('player_error', {reason: 'canvas draw failed'}); return; }
    this.queue.shift(); this.drawnFrames++; this.lastFrameIndex = frame.index;
    const at = this.clock.now();
    if (this.lastDrawAt !== null) this.maxDrawGapMs = Math.max(this.maxDrawGapMs, at - this.lastDrawAt);
    this.lastDrawAt = at; this.lastCoverageEnd = frame.target + .05;
    if (frame.epoch <= this.mutedThroughEpoch) {
      this.oldVisualFramesAfterInterrupt++;
      this._event('old_epoch_visual_presented', {frame_index: frame.index, packet_input_epoch: frame.epoch,
        old_visual_frames_after_interrupt: this.oldVisualFramesAfterInterrupt,
        scope: 'Old speech mouth motion may remain; audio was stopped locally.'});
    }
    if (this.underflow) {
      this._event('video_underflow_end', {
        duration_seconds: Math.max(0, this.context.currentTime - this.underflow.coverageEndContextS),
        duration_context_from_coverage_seconds: Math.max(0, this.context.currentTime - this.underflow.coverageEndContextS),
        duration_context_since_detection_seconds: Math.max(0, this.context.currentTime - this.underflow.detectedContextS),
        duration_wall_ms: Math.max(0, at - this.underflow.detectedWallMs),
        duration_wall_since_detection_ms: Math.max(0, at - this.underflow.detectedWallMs),
        coverage_end_context_s: this.underflow.coverageEndContextS,
        detected_context_s: this.underflow.detectedContextS, detected_wall_ms: this.underflow.detectedWallMs,
        clock_scope: 'Context duration starts at media coverage end; wall duration starts at detector callback. They have distinct origins.',
        resumed_at_frame: frame.index}); this.underflow = null;
    }
    const report = {...this.snapshot(), frame_index: frame.index, packet_input_epoch: frame.epoch,
      target_context_s: frame.target, presented_context_s: this.context.currentTime,
      draw_lateness_ms: Math.max(0, (this.context.currentTime - frame.target) * 1000)};
    try { this.onPresented(report); } catch { this._event('observer_error', {observer: 'onPresented'}); }
    try { frame.image.close?.(); } catch {}
    if (!this.queue.length) this._watchUnderflow();
  }
  _watchUnderflow() {
    if (this.closed || this.underflowTimer !== null || this.underflow || this.lastCoverageEnd === null) return;
    this.underflowTimer = this.clock.setTimeout(() => {
      this.underflowTimer = null; if (this.closed || this.queue.length) return;
      if (this.context.state === 'suspended') { this._watchUnderflow(); return; }
      if (this.context.currentTime + 1e-7 < this.lastCoverageEnd) { this._watchUnderflow(); return; }
      this.underflow = {coverageEndContextS: this.lastCoverageEnd,
        detectedContextS: this.context.currentTime, detectedWallMs: this.clock.now()};
      this._event('video_underflow_start', {drawn_frames: this.drawnFrames, coverage_end_context_s: this.lastCoverageEnd,
        detected_context_s: this.underflow.detectedContextS, detected_wall_ms: this.underflow.detectedWallMs,
        detection_lag_context_ms: Math.max(0, (this.underflow.detectedContextS - this.lastCoverageEnd) * 1000),
        fallback: 'hold_last_presented_frame', cached_idle_used: false});
    }, this.context.state === 'suspended' ? 50 : Math.max(1, Math.min(250, (this.lastCoverageEnd - this.context.currentTime) * 1000)));
  }
  _playedCursor() {
    const now = this.context.currentTime;
    for (const window of this.audioWindows) if (now >= window.start) {
      const samples = window.startFrame * 2400 + Math.min((window.endFrame - window.startFrame) * 2400,
        Math.max(0, Math.floor((now - window.start) * 48000 + 1e-5)));
      this.playedSamples = Math.max(this.playedSamples, samples);
    }
    return Math.min(this.receivedFrames * 2400, this.playedSamples);
  }
  snapshot() {
    return {input_epoch: this.inputEpoch, drawn_frames: this.drawnFrames, received_frames: this.receivedFrames,
      played_samples: this._playedCursor(), played_samples_kind: 'media_timeline_cursor_including_locally_muted_pcm',
      queued_visual_frames: this.queue.length, audio_sources: this.sources.size,
      old_visual_frames_after_interrupt: this.oldVisualFramesAfterInterrupt,
      max_draw_gap_ms: this.maxDrawGapMs, pending_splice: !!this.pendingSplice,
      raf_callback_count: this.rafCallbackCount, last_raf_interval_ms: this.lastRafIntervalMs,
      max_raf_interval_ms: this.maxRafIntervalMs,
      presentation_scheduler: 'audio_context_due_timer_canvas',
      draw_timer_callback_count: this.drawTimerCallbackCount,
      last_draw_timer_interval_ms: this.lastDrawTimerIntervalMs,
      last_draw_timer_overdue_ms: this.lastDrawTimerOverdueMs,
      max_draw_timer_overdue_ms: this.maxDrawTimerOverdueMs,
      max_render_ahead_frames: this.maxRenderAheadFrames,
      closed: this.closed, failed: !!this.failure, reference_sha256: this.referenceSha};
  }
  interrupt({operation_id} = {}) {
    return this.beginInputChange({operation_id, kind: 'interrupt'});
  }
  beginInputChange({operation_id, kind = 'speech'} = {}) {
    this._assertOpen();
    if (!['speech', 'interrupt'].includes(kind)) throw new TypeError('Unknown input change kind');
    if (kind === 'interrupt') this.interruptCount++;
    this.mutedThroughEpoch = Math.max(this.mutedThroughEpoch, this.inputEpoch);
    this._stopAllAudio();
    if (this.pendingSplice && this.pendingSplice.kind !== kind) {
      // A new interruption must not let an older speech-replacement ACK reopen
      // audio. The caller reconciles that operation, then submits a fresh epoch.
      this.mutedThroughEpoch = Math.max(this.mutedThroughEpoch, this.pendingSplice.expected_epoch + 1);
      this._event('input_change_conflict', {pending_kind: this.pendingSplice.kind, requested_kind: kind,
        local_audio_stopped: true, requires_reconciliation: true});
      throw new Error('Pending input change must be reconciled before a different operation');
    }
    // No second input is admitted until this splice resolves. Repeated clicks
    // coalesce to the same idempotent operation instead of racing epochs.
    if (!this.pendingSplice) {
      const id = operation_id || operationId();
      if (!/^[a-f0-9]{32}$/.test(id)) throw new TypeError('Invalid splice operation_id');
      this.pendingSplice = {operation_id: id, expected_epoch: this.inputEpoch, interrupted_at_ms: this.clock.now(), kind};
    } else if (operation_id && operation_id !== this.pendingSplice.operation_id) {
      this._event('interrupt_coalesced', {operation_id: this.pendingSplice.operation_id});
    }
    const receipt = {...this.pendingSplice, ...this.snapshot()};
    this._event(kind === 'interrupt' ? 'interrupt_local_audio_stopped' : 'input_change_local_audio_stopped', {...receipt, interrupt_count: this.interruptCount,
      visual_queue_preserved: true, closed_mouth_immediate: false});
    return receipt;
  }
  applySpliceAck(ack) {
    this._assertOpen();
    const epoch = integer(ack?.input_epoch, 'ACK input_epoch');
    const boundaryKind = ack?.replacement_from_frame !== undefined ? 'replacement_from_frame' : 'silent_from_frame';
    const boundary = integer(ack?.[boundaryKind], boundaryKind);
    if (ack.replacement_from_frame !== undefined && ack.silent_from_frame !== undefined && ack.replacement_from_frame !== ack.silent_from_frame)
      throw new Error('Conflicting ACK boundaries');
    if (this.lastAck && ack.operation_id === this.lastAck.operation_id && epoch === this.lastAck.input_epoch) {
      if (boundary !== this.lastAck.boundary || boundaryKind !== this.lastAck.boundaryKind) throw new Error('Conflicting splice replay');
      this._event('splice_ack_replay', {operation_id: ack.operation_id}); return this.snapshot();
    }
    if (!this.pendingSplice || ack.operation_id !== this.pendingSplice.operation_id || epoch !== this.pendingSplice.expected_epoch + 1)
      throw new Error('Unmatched splice ACK');
    const admittedSpans = this.decodingSpan ? [...this.audioWindows, this.decodingSpan] : this.audioWindows;
    if (boundary - this.drawnFrames > this.maxRenderAheadFrames || admittedSpans.some(window =>
      window.epoch < epoch ? window.endFrame > boundary : window.startFrame < boundary))
      throw new Error('Splice boundary outside presented/received lead');
    const pending = this.pendingSplice;
    this.inputEpoch = epoch; this.pendingSplice = null;
    this.epochBoundaries.push({epoch, frame: boundary});
    this.lastAck = {operation_id: ack.operation_id, input_epoch: epoch, boundary, boundaryKind};
    this._event('splice_ack', {operation_id: ack.operation_id, [boundaryKind]: boundary, change_kind: pending.kind,
      ack_wait_ms: this.clock.now() - pending.interrupted_at_ms,
      old_visual_tail_frames_at_ack: Math.max(0, boundary - this.drawnFrames),
      old_visual_tail_seconds_at_ack: Math.max(0, boundary - this.drawnFrames) / 20,
      theoretical_frame_lead_bound: this.maxRenderAheadFrames, closed_mouth_immediate: false});
    for (const window of this.audioWindows) this._maybeStartAudio(window);
    return this.snapshot();
  }
  applyInputAck(ack) { return this.applySpliceAck(ack); }
  changeReference(referenceSha) {
    if (!/^[a-f0-9]{64}$/.test(referenceSha || '')) throw new TypeError('Invalid reference SHA256');
    if (referenceSha !== this.referenceSha) this.close('reference_changed');
    // Create a NEW player for the new visual session, rather than resetting
    // frame_start inside this session or carrying previous-person model state.
  }
  close(reason = 'closed') {
    if (this.closed) return; this.closed = true; this.generation++;
    this._stopAllAudio();
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    if (this.raf !== null) this.clock.cancelAnimationFrame(this.raf);
    if (this.underflowTimer !== null) this.clock.clearTimeout(this.underflowTimer);
    this.timer = this.raf = this.underflowTimer = null;
    for (const frame of this.queue) { try { frame.image.close?.(); } catch {} }
    this.queue = []; this.audioWindows = []; this.pendingSplice = null; this.decodingSpan = null;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this._event('player_closed', {reason, drawn_frames: this.drawnFrames});
    // AudioContext and shared recording destination are caller-owned.
  }
}
if (typeof module !== 'undefined') module.exports = ContinuousPlayer;
else globalThis.ContinuousPlayer = ContinuousPlayer;
})();
