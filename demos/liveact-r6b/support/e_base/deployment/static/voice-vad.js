// Local voice activity and endpoint detection. No microphone data leaves the
// browser until a completed utterance is submitted by the caller.
class VoiceVAD {
  constructor(rate, onStart, onEnd) { this.rate=rate;this.onStart=onStart;this.onEnd=onEnd;this.noise=.003;this.reset(); }
  reset(){this.active=false;this.chunks=[];this.pre=[];this.preTime=0;this.hot=0;this.quiet=0;this.length=0;this.voiced=0;}
  feed(input, playing=false){
    const block=new Float32Array(input),dt=block.length/this.rate;
    let sum=0;for(const v of block)sum+=v*v;const rms=Math.sqrt(sum/block.length);
    const threshold=Math.max(playing?.028:.012,this.noise*(playing?4:3));
    const speech=rms>threshold;
    if(!this.active){
      if(!speech)this.noise=.98*this.noise+.02*Math.min(rms,.015);
      this.pre.push(block);this.preTime+=dt;
      while(this.preTime>.30&&this.pre.length>1)this.preTime-=this.pre.shift().length/this.rate;
      this.hot=speech?this.hot+dt:0;
      if(this.hot>=(playing?.22:.14)){
        this.active=true;this.chunks=this.pre;this.pre=[];this.length=this.preTime;
        this.voiced=this.hot;this.quiet=0;this.onStart();
      }
      return;
    }
    this.chunks.push(block);this.length+=dt;
    if(speech){this.voiced+=dt;this.quiet=0;}else this.quiet+=dt;
    if(this.quiet>=.7||this.length>=24){
      const chunks=this.chunks,valid=this.voiced>=.22,quiet=this.quiet;
      this.reset();if(valid)this.onEnd(chunks,{quietSeconds:quiet});
    }
  }
}
if(typeof module!=='undefined')module.exports=VoiceVAD;
