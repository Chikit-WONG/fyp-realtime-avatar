from pathlib import Path
import json,hashlib,re,shutil,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');R=P/'output/r13-voice-audition-20261110-r2/job-819398';D=R/'review'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
samples=json.loads((D/'samples.json').read_text('utf8'))
M=[]
for x in samples['samples']:
 p=P/x['original_wav'];target=D/(x['id']+'.wav');assert not target.exists();shutil.copyfile(p,target);assert sha(target)==x['sha256']
 M.append({'id':x['id'],'seconds':x['measurement']['seconds'],'src':x['id']+'.wav','sha256':x['sha256'],'intent':('女声' if x['profile_intent']=='female' else '男声')+'设计目标（听感待确认）'})
data=json.dumps(M,ensure_ascii=False)
html=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>声音初选 · 六段原始小样</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f4ef;color:#202623;font:16px/1.65 system-ui,-apple-system,"Microsoft YaHei",sans-serif}main{max-width:1000px;margin:auto;padding:44px 22px 80px}h1{font-size:30px;line-height:1.2;margin:10px 0 20px}.eyebrow{font-size:13px;letter-spacing:.12em;color:#426653}p{max-width:760px}.lead{font-size:18px}.quote{padding:16px 22px;background:#e9eee7;border-left:3px solid #426653;margin:24px 0 30px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 32px}.sample{border-top:1px solid #cbd1c8;padding:20px 0 22px}.row{display:flex;align-items:center;gap:16px;justify-content:space-between}h2{font-size:20px;margin:0}.duration,.hint,footer{color:#59655c;font-size:14px}audio{width:100%;margin:14px 0 6px}label,button{cursor:pointer}input{accent-color:#31583f}button{font:inherit;background:#31583f;color:white;border:0;padding:10px 18px;border-radius:4px}textarea{width:100%;min-height:92px;font:inherit;padding:12px;border:1px solid #a8b2a5;background:#fff;border-radius:4px}section.feedback{margin-top:30px;padding-top:24px;border-top:1px solid #b6c0b1}.intent[hidden]{display:none}.intent{font-size:13px;color:#59655c;margin:0}details{margin-top:28px}a{color:#31583f}footer{margin-top:36px}@media(max-width:600px){main{padding:24px 16px 50px}.grid{grid-template-columns:1fr}h1{font-size:26px}}</style>
<main><div class="eyebrow">VOICE PREVIEW · 2026.11.10</div><h1>先听声音，再选你喜欢的</h1><p class="lead">六段真实生成的小样，均为原速、完整原始音频。可以先按听感比较，再看设计方向。</p><p>这一轮只用于初选，尚未替换数字人的声音，也还没有与现有声音完成五句对照。自然度、是否读全和有没有怪声，都以实际试听为准。</p><div class="quote"><strong>共同文案</strong><br>早上好。别着急，我们先把今天最重要的一件事做好，剩下的慢慢来。</div><label><input id="reveal" type="checkbox"> 查看设计方向</label><div id="samples" class="grid"></div>
<section class="feedback"><h2>把你的听感带回聊天</h2><p>可以选多个喜欢的声音。如果有漏字、念出英文描述、突然结束或杂音，请写出样本编号。</p><label for="notes">你的意见</label><textarea id="notes" placeholder="例如：S2 比较自然，S5 低沉但有些生硬；S1 末尾好像没说完。"></textarea><p><button id="make" type="button">整理反馈</button> <span id="feedback-status" role="status"></span></p><textarea id="summary" readonly aria-label="可复制的试听反馈" placeholder="整理后的反馈会显示在这里，可复制回聊天。"></textarea><p class="hint">这里的选择只整理试听意见，不会自动注册声音或修改通话设置。</p></section>
<details><summary>原始文件和检查范围</summary><p>作业819398，75个导出文件SHA核验；六段48000Hz单声道16位PCM，完整RIFF长度通过，没有数字满幅样本。文件完整不代表发音、自然度或结尾听审通过。工具无法回传音频供助手听审，尚无人工听审回执。</p><p><a href="verdict.json">技术审查与未完成项</a> · <a href="samples.json">逐段来源与SHA</a></p></details><footer>后续 demo：配合之前黑裙、双手在身前的原参考图；保留完整动作打断、恢复和全部等待。当前已交付的旧 demo 保留。</footer></main>
<script>const samples=DATA;
const grid=document.querySelector('#samples');
for(const s of samples){const e=document.createElement('article');e.className='sample';e.dataset.id=s.id;e.innerHTML=`<div class="row"><h2>样本 ${s.id}</h2><span class="duration">${s.seconds.toFixed(2)} 秒</span></div><audio controls preload="metadata" src="${s.src}" aria-label="播放样本 ${s.id}"></audio><div class="row"><label><input type="checkbox" class="prefer" value="${s.id}"> 更喜欢这个声音</label><a href="${s.src}" download>原始 WAV</a></div><p class="intent" hidden>${s.intent}</p>`;grid.append(e);}
const players=[...document.querySelectorAll('audio')];players.forEach(a=>a.addEventListener('play',()=>players.filter(b=>b!==a).forEach(b=>b.pause())));
document.querySelector('#reveal').addEventListener('change',e=>document.querySelectorAll('.intent').forEach(p=>p.hidden=!e.target.checked));
document.querySelector('#make').addEventListener('click',()=>{const ids=[...document.querySelectorAll('.prefer:checked')].map(x=>x.value),notes=document.querySelector('#notes').value.trim();document.querySelector('#summary').value=`声音初选819398：更喜欢 ${ids.length?ids.join('、'):'尚未选定'}。${notes?'\n听感：'+notes:''}\n这里只是参考初选，尚未授权为任何样本记录听审通过或注册完成。`;document.querySelector('#feedback-status').textContent='已整理，可在下方复制回聊天。';});
</script></html>'''.replace('DATA',data)
with (D/'listen.html').open('x',encoding='utf8',newline='\n') as f:f.write(html)
panel=P/'output/r13-transition-20261031-r1/对照播放.html';canvas=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
back=D/'panel-before';back.mkdir();proof=[]
for p in (panel,canvas):
 raw=p.read_bytes();(back/p.name).write_bytes(raw);proof.append({'path':str(p),'before_sha256':hashlib.sha256(raw).hexdigest()})
s=panel.read_text('utf8');scripts=re.findall(r'<script\b[^>]*>.*?</script>',s,re.S)
text='<p id="next-candidate">声音参考819398已完成：6段原始WAV、75文件SHA通过，费用0.472元；累计结算加全部预留441.930675元，50元缓冲完整。<a href="../r13-voice-audition-20261110-r2/job-819398/review/listen.html">试听全部六段小样</a>。尚待实际听审、登记后的五句对照与用户选声，未证明自然度改善。后续demo使用之前黑裙、双手在身前的原参考图，并完成完整p11/p12动作打断和恢复；已交付817515保留。</p>'
s,n=re.subn(r'<p id="next-candidate">.*?</p>',text,s,count=1,flags=re.S);assert n==1 and re.findall(r'<script\b[^>]*>.*?</script>',s,re.S)==scripts
panel.write_text(s,'utf8',newline='\n')
s=canvas.read_text('utf8');a=s.index('<H2>819398');b=s.index('<H2>818315',a)
block='''<H2>819398 · 六段原始声音小样已导出</H2>
<Text>北京时间2026年11月10日20:42:49–20:54:37，ACD1-23单张H100运行708秒，真实COMPLETED、归属进程回收及GPU释放。一次结算0.472元；75导出文件逐SHA通过。原监控在结算后因本地导出子进程中断而退出，原因未知；远端归档已完成，本轮只补下载和校验，没有重启或重复结算／导出。</Text>
<Text>真实女声／男声设计目标各三次、六段完整WAV均保留，时长5.12–6.40秒，数字满幅样本为0。实际音色、文案完整、怪声、截断与自然度尚待听审；工具不支持向助手返回音频输入，不冒称已经听过。注册后的五句同文案对照及完整数字人实测均未完成。</Text>
<Link href="D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/output/r13-voice-audition-20261110-r2/job-819398/review/listen.html">六段原始小样试听与反馈</Link>
<Link href="D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/output/r13-voice-audition-20261110-r2/job-819398/review/verdict.json">技术审查与听审缺口</Link>
<Text>用户新增：后续demo使用之前黑裙、双手在身前的女性原图official_neutral（SHA7f9c1d…78550）。原图及旧组会来源已核；不改生产或旧冻结包。自然声音经试听选择后，使用新独立候选完整核p11/p12动作进行中打断、停旧任务、新任务、恢复及自然尾部。</Text>
<Text>当前无活动GPU，累计402.330675元加全部预留39.600000元为441.930675元；原450元计算限余8.069325元，50元非计算缓冲完整。818315单次缓冲授权不可复用。</Text>
<Text>已交付817515完整demo继续保留。本阶段没有新数字人录像；Canvas仅文件更新，未声称渲染、听审或物理验收。</Text><Divider/>

'''
s=s[:a]+block+s[b:];canvas.write_text(s,'utf8',newline='\n')
for item,p in zip(proof,(panel,canvas)):item['after_sha256']=sha(p)
with (D/'listening-page-proof.json').open('x',encoding='utf8') as f:json.dump({'media':M,'original_audio_bytes_unchanged':True,'cut_or_gain_or_speed_processing':False,'page_sha256':sha(D/'listen.html'),'panels':proof,'old_player_script_unchanged':True,'old_groups':38,'old_chapters':528,'canvas_rendered':False,'physical_audio_audited':False,'epoch':time.time()},f,ensure_ascii=False,indent=2)
shutil.copyfile(__file__,D/Path(__file__).name)
print(json.dumps({'page':str(D/'listen.html'),'files':len(M),'old_player_script_unchanged':True,'canvas_file_updated_only':True}))
