/* Portrait-region appearance matching, NOT a pose/landmark detector or motion synthesis.
 * Chooses one existing opaque idle frame. No blending, reverse playback, pixel
 * warping, audio scheduling or model-state changes. Thresholds below are engineering
 * heuristics; exported boundary scores need paired video/human validation.
 */
(function (root) {
  'use strict';
  const REGIONS = Object.freeze([
    {name:'face', x0:.20, y0:.03, x1:.80, y1:.43, weight:6},
    {name:'shoulders', x0:.10, y0:.34, x1:.90, y1:.65, weight:2},
    {name:'hands', x0:.08, y0:.52, x1:.92, y1:.96, weight:3},
    {name:'whole', x0:0, y0:0, x1:1, y1:1, weight:.25},
  ]);
  const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
  const percentile = (xs,p) => {
    if(!xs.length)return 0;
    const a=xs.slice().sort((x,y)=>x-y), j=(a.length-1)*p, k=Math.floor(j);
    return a[k]+(a[Math.min(k+1,a.length-1)]-a[k])*(j-k);
  };
  function signature(image) {
    const {data,width,height}=image||{};
    if(!Number.isInteger(width)||!Number.isInteger(height)||width<8||height<12||width>128||height>192||!data||data.length!==width*height*4)
      throw new TypeError('Expected bounded 8x12 to 128x192 RGBA image; use 32x48.');
    const luma=new Float32Array(width*height);
    for(let i=0;i<luma.length;i++) {
      const j=4*i,r=data[j],g=data[j+1],b=data[j+2];
      if(!Number.isFinite(r)||!Number.isFinite(g)||!Number.isFinite(b))throw new TypeError('Nonfinite pixel');
      luma[i]=(.2126*r+.7152*g+.0722*b)/255;
    }
    const regions=REGIONS.map(r=>{
      const x0=Math.floor(r.x0*width),x1=Math.ceil(r.x1*width),y0=Math.floor(r.y0*height),y1=Math.ceil(r.y1*height);
      const w=x1-x0,h=y1-y0,raw=[];
      for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++)raw.push(luma[y*width+x]);
      const mean=raw.reduce((s,x)=>s+x,0)/raw.length;
      const sd=Math.sqrt(raw.reduce((s,x)=>s+(x-mean)**2,0)/raw.length);
      // Regional mean/contrast normalization reduces uniform exposure/color-cast
      // effects. It cannot make arbitrary illumination changes invariant.
      const scale=Math.max(sd,12/255),values=Float32Array.from(raw,x=>clamp((x-mean)/scale,-2.5,2.5)/5);
      const edges=new Float32Array((w-1)*h+w*(h-1));let k=0;
      for(let y=0;y<h;y++)for(let x=0;x<w-1;x++)edges[k++]=values[y*w+x+1]-values[y*w+x];
      for(let y=0;y<h-1;y++)for(let x=0;x<w;x++)edges[k++]=values[(y+1)*w+x]-values[y*w+x];
      return {name:r.name,values,edges,contrast:sd};
    });
    return {width,height,regions};
  }
  function distance(a,b) {
    if(!a||!b||a.width!==b.width||a.height!==b.height)throw new TypeError('Signature dimensions differ');
    let total=0,weights=0;const regions={};
    for(let k=0;k<REGIONS.length;k++) {
      const x=a.regions[k],y=b.regions[k];
      if(!x||!y||x.values.length!==y.values.length||x.edges.length!==y.edges.length)throw new TypeError('Invalid signature');
      let shape=0,edge=0;
      for(let i=0;i<x.values.length;i++)shape+=Math.abs(x.values[i]-y.values[i]);
      for(let i=0;i<x.edges.length;i++)edge+=Math.abs(x.edges[i]-y.edges[i]);
      const score=.65*shape/x.values.length+.35*edge/x.edges.length;
      regions[REGIONS[k].name]=score;total+=score*REGIONS[k].weight;weights+=REGIONS[k].weight;
    }
    return {score:total/weights,regions};
  }
  function summarize(cached) {
    const adjacent=[];
    // Exclude the loop seam: a bad seam must not loosen the normal-motion bound.
    for(let i=1;i<cached.length;i++)adjacent.push(distance(cached[i-1],cached[i]).score);
    return {adjacent_count:adjacent.length,adjacent_p50:percentile(adjacent,.5),adjacent_p95:percentile(adjacent,.95)};
  }
  function select(current,cached,legacyIndex=0,options={}) {
    if(!Array.isArray(cached)||!cached.length)throw new TypeError('No idle signatures');
    const baseline=Number.isInteger(legacyIndex)&&legacyIndex>=0&&legacyIndex<cached.length?legacyIndex:0;
    const distances=cached.map(x=>distance(current,x));let best=baseline;
    for(let i=0;i<distances.length;i++)if(distances[i].score<distances[best].score)best=i;
    const old=distances[baseline],candidate=distances[best];
    const gain=old.score-candidate.score,ratio=old.score>1e-9?gain/old.score:0;
    const improved=best!==baseline&&gain>=(options.min_absolute_improvement??.002)&&ratio>=(options.min_relative_improvement??.03)
      &&candidate.regions.face<=old.regions.face+.01;
    const index=improved?best:baseline,selected=distances[index],normal=options.summary||summarize(cached);
    const boundaryRatio=selected.score/Math.max(.005,normal.adjacent_p95);
    const reasons=[];
    if(selected.score>(options.max_boundary_error??.20))reasons.push('large_region_difference');
    if(boundaryRatio>(options.max_boundary_ratio??3)&&selected.score>.03)reasons.push('larger_than_cached_motion');
    if(current.regions[0].contrast<.025||cached[index].regions[0].contrast<.025)reasons.push('low_face_region_detail');
    return {index,baseline_index:baseline,candidate_index:best,changed:improved,
      score:selected.score,baseline_score:old.score,candidate_score:candidate.score,
      improvement_absolute:improved?gain:0,improvement_ratio:improved?ratio:0,
      candidate_improvement_ratio:ratio,region_errors:selected.regions,
      baseline_region_errors:old.regions,low_confidence:reasons.length>0,
      low_confidence_reasons:reasons,boundary_ratio:boundaryRatio,
      natural_adjacent_p95:normal.adjacent_p95,
      scope:'Fixed portrait-region appearance heuristic; no detected landmarks, motion synthesis or proof of continuity.'};
  }
  const api=Object.freeze({signature,distance,summarize,select,regions:REGIONS});
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  if(root)root.PoseMatch=api;
})(typeof globalThis!=='undefined'?globalThis:this);
