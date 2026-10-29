'use strict';

// Local, silent fallback only. The caller owns GPU requests and decides when
// speech may own the canvas. This module creates no timers or network requests.
class IdlePlayback {
  constructor(draw) {
    if (typeof draw !== 'function') throw new TypeError('IdlePlayback requires a draw callback');
    this.draw = draw;
    this.clear();
  }

  cache(frames, fps) {
    if (!Array.isArray(frames)) throw new TypeError('Idle frames must be an array');
    if (!Number.isFinite(fps) || fps <= 0 || fps > 120) throw new RangeError('Invalid idle frame rate');
    // Retain references to at most six seconds at the current Demo's 20 fps.
    // Copy the array: consuming the live queue must not consume this fallback.
    this.frames = frames.slice(0, 120);
    this.fps = fps;
    this.index = 0;
    this.nextDueMs = null;
    this.lastDrawMs = null;
    return this.frames.length;
  }

  pause() {
    this.active = false;
    this.nextDueMs = null;
    this.lastDrawMs = null;
  }

  resume() {
    // idleTick may call resume repeatedly. Do not reset its playback clock.
    if (!this.active) {
      this.active = true;
      this.nextDueMs = null;
      this.lastDrawMs = null;
    }
  }

  delayUntilNextFrame(nowMs) {
    if (!Number.isFinite(nowMs)) throw new TypeError('A monotonic timestamp is required');
    if (!this.active || this.nextDueMs === null) return 25;
    // Recheck an early callback near its actual deadline, instead of waiting
    // another full frame interval. ceil also avoids sub-millisecond busy loops.
    return Math.max(1, Math.min(50, Math.ceil(this.nextDueMs - nowMs)));
  }

  tick(nowMs) {
    if (!Number.isFinite(nowMs)) throw new TypeError('A monotonic timestamp is required');
    if (!this.active || !this.frames.length) return false;
    const period = 1000 / this.fps;
    if (this.nextDueMs !== null && nowMs < this.nextDueMs) return false;

    const frame = this.frames[this.index];
    this.draw(frame);
    // Count only callbacks that actually drew. Pauses and real speech are
    // excluded; these statistics are not end-to-end reply latency measurements.
    if (this.lastDrawMs !== null) {
      const gap = Math.max(0, nowMs - this.lastDrawMs);
      this.maxDrawGapMs = Math.max(this.maxDrawGapMs, gap);
      this.excessDrawGapMs += Math.max(0, gap - period);
    }
    this.lastDrawMs = nowMs;
    this.totalDraws++;
    this.index++;
    if (this.index === this.frames.length) {
      this.index = 0;
      this.completedLoops++;
    }
    // Preserve forward order after a delayed callback, without a burst of
    // catch-up draws. Real-time speech audio/video scheduling is untouched.
    if (this.nextDueMs === null) this.nextDueMs = nowMs + period;
    else this.nextDueMs += (Math.floor((nowMs - this.nextDueMs) / period) + 1) * period;
    return true;
  }

  stats() {
    return {
      active: this.active,
      cachedFrames: this.frames.length,
      fps: this.fps,
      totalDraws: this.totalDraws,
      completedLoops: this.completedLoops,
      maxDrawGapMs: this.maxDrawGapMs,
      excessDrawGapMs: this.excessDrawGapMs,
      lastDrawMs: this.lastDrawMs,
    };
  }

  clear() {
    this.frames = [];
    this.fps = 20;
    this.index = 0;
    this.active = false;
    this.nextDueMs = null;
    this.lastDrawMs = null;
    this.totalDraws = 0;
    this.completedLoops = 0;
    this.maxDrawGapMs = 0;
    this.excessDrawGapMs = 0;
  }
}

if (typeof module !== 'undefined') module.exports = IdlePlayback;
