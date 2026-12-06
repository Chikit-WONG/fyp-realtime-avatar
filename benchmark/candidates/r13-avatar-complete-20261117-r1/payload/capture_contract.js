/* Pure event gates. A main-phase stamp proves presentation ownership, not visual gesture quality. */
(function(root) {
  'use strict';
  function gate(snapshot, plans, action) {
    const {now, frame, level, lastInput, replySeen} = snapshot;
    const sound = !!(!snapshot.inputPlaying && lastInput && replySeen && level && now-level.t_ms >= 0 &&
      now-level.t_ms <= 100 && level.rms > .008 && now > lastInput.last_spoken_t_ms);
    const picture = !!(frame && now-frame.t_ms >= 0 && now-frame.t_ms <= 250 &&
      Number.isInteger(frame.source_run_code) && Number.isInteger(frame.source_index));
    const latest = picture && [...plans].reverse().find(p => p.run_code === frame.source_run_code);
    const match = !!lastInput && latest && latest.observed_t_ms >= lastInput.scheduled_start_t_ms &&
      now-latest.observed_t_ms >= 0 && now-latest.observed_t_ms <= 1500 && latest.state.phase === 0 &&
      latest.state.terminal === false && /^\d+$/.test(String(latest.state.command_id || '')) &&
      Number.isInteger(latest.state.first_index) && Number.isInteger(latest.state.end_index) &&
      frame.source_index >= latest.state.first_index && frame.source_index < latest.state.end_index && latest;
    return {eligible: sound && picture && (!action || !!match), audible: sound,
      stamped_frame_fresh: picture, action_main_phase_presented: !!match,
      frame: frame || null, level: level || null, plan: match || null,
      observed_t_ms: now, visual_action_acceptance: false};
  }
  const api={gate};
  if(typeof module !== 'undefined' && module.exports) module.exports=api;
  root.CaptureContract=api;
})(globalThis);
