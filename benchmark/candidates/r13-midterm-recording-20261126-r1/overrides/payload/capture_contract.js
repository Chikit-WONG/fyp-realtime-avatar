/* Actual displayed-frame ownership. A known main span is not visual gesture acceptance. */
(function(root) {
  'use strict';
  const finite=Number.isFinite, integer=Number.isSafeInteger;
  const fresh=(now,t,limit)=>finite(now)&&finite(t)&&now>=t&&now-t<=limit;
  function valid(p) {
    const s=p?.state;
    return !!(p&&typeof p.run_id==='string'&&p.run_id&&integer(p.run_code)&&p.run_code>=0&&p.run_code<=65535&&
      s&&s.state_run===p.run_id&&s.state_transport==='owner-memory-v1'&&integer(s.state_sequence)&&s.state_sequence>=0&&
      /^\d+$/.test(s.command_id)&&typeof s.command_id==='string'&&integer(s.first_index)&&s.first_index>=0&&
      integer(s.end_index)&&s.end_index>s.first_index&&integer(s.phase)&&s.phase>=0&&typeof s.terminal==='boolean'&&
      /^[a-f0-9]{40}$/.test(s.prompt_sha1));
  }
  function createHistory(){return {rows:[],fault:null,unavailable:false};}
  function observe(history,value,t,generation) {
    const p=JSON.parse(JSON.stringify({...value,observed_t_ms:t,first_observed_t_ms:t,generation}));
    const previous=history.rows.filter(x=>x.run_id===p.run_id&&x.generation===generation).at(-1);
    if(!valid(p)) {history.unavailable=true;return {changed:true,unavailable:true,fault:history.fault,observation:p};}
    history.unavailable=false;
    if(history.rows.some(x=>x.run_code===p.run_code&&x.run_id!==p.run_id))history.fault='ambiguous run stamp';
    if(previous&&(p.state.state_sequence<previous.state.state_sequence||t<previous.observed_t_ms))history.fault='worker observation regressed';
    if(previous&&p.state.state_sequence===previous.state.state_sequence) {
      if(JSON.stringify(p.state)!==JSON.stringify(previous.state))history.fault='same sequence changed state';
      p.first_observed_t_ms=previous.first_observed_t_ms;
      history.rows[history.rows.indexOf(previous)]=p;
      return {changed:!!history.fault,fault:history.fault,observation:p};
    }
    history.rows.push(p);
    history.rows=history.rows.filter(x=>t-x.observed_t_ms<=120000).slice(-1024);
    return {changed:true,fault:history.fault,observation:p};
  }
  function gate(snapshot,plans,action) {
    const {now,frame,previousFrame,level,lastInput,replySeen,ack,asr,run_id,session_id,generation}=snapshot;
    const sound=!!(!snapshot.inputPlaying&&lastInput&&replySeen&&level&&fresh(now,level.t_ms,100)&&level.rms>.008&&now>lastInput.last_spoken_t_ms);
    const picture=!!(frame&&fresh(now,frame.t_ms,250)&&integer(frame.source_run_code)&&integer(frame.source_index));
    const ordered=!!(picture&&(!previousFrame||(previousFrame.source_run_code===frame.source_run_code&&previousFrame.source_index<=frame.source_index)));
    const bound=!!(ack&&asr&&lastInput&&typeof run_id==='string'&&typeof session_id==='string'&&
      ack.run_id===run_id&&ack.session_id===session_id&&ack.action_source==='reply'&&ack.plan_version===1&&
      /^\d+$/.test(ack.command_id)&&typeof ack.command_id==='string'&&/^[a-f0-9]{40}$/.test(ack.prompt_sha1)&&
      asr.t_ms>lastInput.last_spoken_t_ms-300&&ack.t_ms>=asr.t_ms&&ack.t_ms<=now);
    const rows=plans.filter(p=>valid(p)&&p.run_id===run_id&&p.generation===generation&&p.observed_t_ms<=now);
    const latest=rows.at(-1);
    const current=!!(!snapshot.observationFault&&ordered&&bound&&latest&&fresh(now,latest.observed_t_ms,1500)&&
      latest.run_code===frame.source_run_code&&latest.state.command_id===ack.command_id&&
      !plans.some(p=>p.run_code===frame.source_run_code&&p.run_id!==run_id));
    let match=null;
    if(current) {
      // Later non-overlapping release/terminal spans describe future presentation.
      // Any conflicting observation covering this same frame still rejects it.
      const covering=rows.filter(p=>p.run_code===frame.source_run_code&&
        p.state.first_index<=frame.source_index&&frame.source_index<p.state.end_index);
      const p=covering.at(-1),s=p?.state;
      if(p&&p.first_observed_t_ms>=ack.t_ms&&s.command_id===ack.command_id&&s.phase===0&&s.terminal===false&&
          s.prompt_sha1===ack.prompt_sha1&&s.frame_budget?.kind==='phase'&&s.frame_budget.overshoot===0&&
          integer(s.frame_budget.requested)&&s.frame_budget.requested>0&&s.state_sequence<=latest.state.state_sequence&&
          covering.every(x=>x.state.command_id===ack.command_id&&x.state.phase===0&&!x.state.terminal&&
            x.state.prompt_sha1===ack.prompt_sha1&&x.state.frame_budget?.kind==='phase'))match=p;
    }
    return {eligible:sound&&picture&&(!action||!!match),audible:sound,stamped_frame_fresh:picture,
      action_main_phase_presented:!!match,frame:frame||null,level:level||null,plan:match,
      current_worker_probe:action?(latest||null):null,action_ack:action?(ack||null):null,
      observed_t_ms:now,visual_action_acceptance:false};
  }
  const api={gate,createHistory,observe};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  root.CaptureContract=api;
})(globalThis);
