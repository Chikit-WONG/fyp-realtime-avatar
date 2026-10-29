'use strict';
(()=>{
function mayAcknowledge(player,value){return !!player&&!player.closed&&!player.locallyMuted&&!!value&&value.generation_id===player.generation;}
function connectMedia(start,{timeoutMs=30000}={}){
 if(typeof start!=='function'||!Number.isFinite(timeoutMs)||timeoutMs<=0||timeoutMs>30000)throw Error('Invalid media connection gate');
 let accepted=false,settled=false,resolveHeaders,rejectHeaders;
 const headers=new Promise((resolve,reject)=>{resolveHeaders=resolve;rejectHeaders=reject;});
 const timer=setTimeout(()=>{if(!settled){settled=true;rejectHeaders(Error('画面流连接超时'));}},timeoutMs);
 function failed(error){if(!settled){settled=true;clearTimeout(timer);rejectHeaders(error);}}
 const completion=Promise.resolve().then(()=>start(()=>{if(settled)return;accepted=true;settled=true;clearTimeout(timer);resolveHeaders();}));
 completion.then(()=>{if(!accepted)failed(Error('画面流在连接完成前结束'));},failed);
 return {headers,completion};
}
const api={mayAcknowledge,connectMedia};if(typeof module!=='undefined')module.exports=api;else globalThis.R8ConnectionGate=api;
})();
