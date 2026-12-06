(() => {
  const method=document.getElementById('identityMethod'),gain=document.getElementById('identityGain'),mix=document.getElementById('identityMix'),button=document.getElementById('identityApply'),status=document.getElementById('identityStatus');
  const names={off:'关闭（原始基线）',concat:'Concat-ID 实验分支',idanim:'ID-Animator 空间参考分支'};
  function draw(){document.getElementById('identityGainValue').textContent=Number(gain.value).toFixed(2);document.getElementById('identityMixValue').textContent=Number(mix.value).toFixed(2);gain.disabled=method.value==='off';document.getElementById('identityMixRow').hidden=method.value!=='concat';}
  function fill(s){method.value=s.method;gain.value=s.gain;mix.value=s.mix;draw();}
  method.addEventListener('change',()=>{gain.value=method.value==='concat'?0.2:0.05;draw();});gain.addEventListener('input',draw);mix.addEventListener('input',draw);
  async function refresh(){try{const r=await fetch('/api/identity-settings');if(!r.ok)throw Error('设置读取失败');const x=await r.json();fill(x.settings);status.textContent='当前：'+names[x.settings.method];}catch(e){status.textContent=e.message;}}
  button.addEventListener('click',async()=>{button.disabled=true;status.textContent='正在切换并重新预热数字人流…';try{const r=await fetch('/api/identity-settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({method:method.value,gain:Number(gain.value),mix:Number(mix.value)})});const x=await r.json();if(!r.ok)throw Error(typeof x.detail==='string'?x.detail:'切换失败');fill(x.settings);status.textContent='已应用：'+names[x.settings.method]+'，等待新视频流';}catch(e){status.textContent=e.message;}finally{button.disabled=false;}});
  draw();refresh();
})();
