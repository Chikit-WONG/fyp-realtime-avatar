'use strict';
// Scene presets use complete pinned references. No live segmentation, alpha
// blending or cosmetic page background is presented as a generated scene.
(()=>{
  const groups=[
    {id:'official_neutral',label:'B · 正面双手在身前',scenes:[['official_neutral','原夜景'],['official_neutral_office','明亮办公室']]},
    {id:'original',label:'A · 原版托耳形象',scenes:[['original','原场景']]},
    {id:'charlie',label:'C · Charlie',scenes:[['charlie','原场景']]},
    {id:'gloria',label:'D · Gloria',scenes:[['gloria','原场景']]}
  ];
  function init(){
    const original=document.getElementById('referencePicker');
    if(!original||document.getElementById('sceneControls'))return;
    const panel=document.createElement('section');panel.id='sceneControls';
    panel.innerHTML='<label for="personChoice">人物</label> <select id="personChoice" disabled></select> <label for="sceneChoice">背景</label> <select id="sceneChoice" disabled></select><p id="sceneChoiceStatus" role="status">先加载人物。背景是模型使用的场景参考图，切换会重新开始对话并关闭语音。</p>';
    original.parentNode.insertBefore(panel,original);
    original.hidden=true;
    const oldLabel=original.parentNode.querySelector('label[for="referencePicker"]');if(oldLabel)oldLabel.hidden=true;
    const person=panel.querySelector('#personChoice'),scene=panel.querySelector('#sceneChoice'),status=panel.querySelector('#sceneChoiceStatus');
    function available(){const ids=new Set([...original.options].map(o=>o.value));return groups.map(g=>({...g,scenes:g.scenes.filter(s=>ids.has(s[0]))})).filter(g=>g.scenes.length);}
    function options(select,rows,value){const sig=JSON.stringify(rows);if(select.dataset.options!==sig){select.replaceChildren(...rows.map(([v,t])=>new Option(t,v)));select.dataset.options=sig;}select.value=value;}
    function sync(){
      const gs=available(),g=gs.find(g=>g.scenes.some(s=>s[0]===original.value));
      options(person,gs.map(g=>[g.id,g.label]),g?.id||'');
      options(scene,g?.scenes||[],original.value);
      person.disabled=original.disabled||!g;scene.disabled=original.disabled||!g||g.scenes.length<2;
      status.textContent=!g?'先加载人物。':g.id==='official_neutral'?'可选原夜景／办公室。办公室参考图由 AI 替换背景；切换会重新开始对话并关闭语音。':'该人物目前保留原场景；切换人物会重新开始对话并关闭语音。';
    }
    function choose(id){
      if(original.disabled){sync();return;}
      if(![...original.options].some(o=>o.value===id)){sync();return;}
      original.value=id;original.dispatchEvent(new Event('change',{bubbles:true}));sync();
    }
    person.addEventListener('change',()=>{const g=available().find(g=>g.id===person.value);if(g)choose(g.scenes[0][0]);});
    scene.addEventListener('change',()=>choose(scene.value));
    original.addEventListener('change',sync);
    new MutationObserver(sync).observe(original,{childList:true,subtree:true,attributes:true,attributeFilter:['disabled']});
    sync();
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init,{once:true});else init();
})();
