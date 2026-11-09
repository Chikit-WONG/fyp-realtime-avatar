const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert');
const file=path.resolve('output/r13-transition-20261031-r1/对照播放.html');const html=fs.readFileSync(file,'utf8');const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
function select(value=''){return {value,options:[],add(o){this.options.push(o);if(this.options.length===1&&!this.value)this.value=o.value},replaceChildren(){this.options=[];this.value=''}}}
const model=select(),voice=select('base'),chapter=select();voice.options=[{text:''},{text:''}];
const player={currentTime:0,duration:10000,paused:true,play(){this.paused=false;return Promise.resolve()},load(){if(this.onloadedmetadata)this.onloadedmetadata()}};
const map={'#model':model,'#voice':voice,'#chapter':chapter,'#player':player};
const c={document:{querySelector:k=>map[k]},Option:function(text,value){return {text,value}},Math,Number,String};vm.createContext(c);vm.runInContext(script,c);
const data=vm.runInContext('data',c);assert.equal(data.length,36);let checked=0;
for(const e of data){model.value=e.id;model.onchange();assert.equal(chapter.options.length,e.chapters.length);assert.equal(player.src,e.base);
 for(const x of e.chapters){chapter.value=String(x.start);chapter.onchange();assert(Number.isFinite(player.currentTime));assert.equal(player.currentTime,x.start);player.ontimeupdate();assert.equal(chapter.value,String(x.start));checked++}
 const t=player.currentTime;voice.value='right';voice.onchange();assert.equal(player.src,e.right);assert.equal(player.currentTime,t);voice.value='base';voice.onchange();assert.equal(player.src,e.base);
 for(const k of ['base','right'])assert(fs.existsSync(path.resolve(path.dirname(file),e[k])));
}
assert.equal(checked,498);assert(data[0].chapters.length===9);assert(['pair-3'].every(p=>data[0].chapters.some(x=>x.phase===p)));
assert(data[0].chapters.some(x=>x.phase==='stress-late')); const previous=JSON.parse(fs.readFileSync('output/r13-decode-observe-20261109-r1/job-814404/review/player-before-814404.html','utf8').match(/const data=([\s\S]*?), model=/)[1]); assert.deepEqual(data.slice(1),previous);
const result={old_35_groups_unchanged:true,passed:true,comparisons:data.length,chapter_seeks_checked:checked,voice_switch_preserves_position:true,video_files_exist:true,actual_browser_playback:false};
fs.writeFileSync('output/r13-decode-observe-20261109-r1/job-814404/review/player-handler-check.json',JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));

assert(!data[0].chapters.some(x=>['pair-1','pair-2'].includes(x.phase)));
