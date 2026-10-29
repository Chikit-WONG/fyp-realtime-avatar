'use strict';
// A single opaque handoff, never interpolation or alpha compositing. The caller
// races rAF against a bounded timer so an idle seam cannot wait for throttled rAF.
class AvatarTransition {
  constructor(drawFrame) {
    if(typeof drawFrame!=='function')throw new TypeError('Opaque draw callback required');
    this.drawFrame=drawFrame;this._job=null;this._serial=0;
    this._stats={begun:0,completed:0,cancelled:0,drawFailures:0};
  }
  begin(to,atMs,epoch=null){
    if(!to||!Number.isFinite(atMs))throw new TypeError('Picture and monotonic time required');
    this.cancel();this._job={id:++this._serial,to,atMs,epoch,finished:false};this._stats.begun++;return this._job.id;
  }
  get pending(){return this._job!==null;}
  get finished(){return !!this._job?.finished;}
  ownsCanvas(now,epoch=this._job?.epoch){return !!this._job&&epoch===this._job.epoch&&now>=this._job.atMs;}
  tick(now,epoch=this._job?.epoch){
    if(!Number.isFinite(now))throw new TypeError('Monotonic time required');
    const job=this._job;if(!job)return false;
    if(epoch!==job.epoch){this.cancel();return false;}
    if(job.finished||now<job.atMs)return false;
    try{this.drawFrame(job.to);}catch{this._stats.drawFailures++;if(this._job===job)this.cancel();return false;}
    if(this._job===job){job.finished=true;this._stats.completed++;}return true;
  }
  cancel(){const job=this._job;if(!job)return false;this._job=null;if(!job.finished)this._stats.cancelled++;job.to=null;return true;}
  stats(){return {...this._stats,pending:this.pending,finished:this.finished,scope:'Single opaque cached-frame handoff, not a blended preview or generated reply latency.'};}
}
if(typeof module!=='undefined')module.exports=AvatarTransition;
