import json,re,hashlib,shutil,datetime
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');V=P/'output/r13-host-step-observe-20261110-r1/job-817515/review';R=P/'deployment/r13-host-step-observe-review-20261110-r1';oldR=P/'deployment/r13-backend-observe-review-20261109-r1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda n:json.loads((V/n).read_text('utf8'))
p=P/'output/r13-transition-20261031-r1/对照播放.html';before=p.read_text('utf8');old=json.loads(re.search(r'const data=([\s\S]*?), model=',before).group(1));assert len(old)==37 and sum(len(x['chapters']) for x in old)==513
backup=V/'player-before-817515.html';assert not backup.exists();shutil.copy2(p,backup)
clip=read('AX-AY/clip-check.json');prefix='../r13-host-step-observe-20261110-r1/job-817515/review/'
entry=dict(id='job-817515-AX-AY',job='job-817515',tag='AY',baseline='AX',base=prefix+'AX-AY/r13-AX-vs-AY.mp4',right=prefix+'AX-AY/r13-AX-vs-AY-listen-right.mp4',chapters=clip['chapters'])
t=re.sub(r'const data=([\s\S]*?), model=',lambda m:'const data='+json.dumps([entry]+old,ensure_ascii=False)+', model=',before,count=1)
texts={'latest-attempt':'817515审查完成，仍未验收。12通输入完整，整通25个显示或回调≥250ms间隔；AX12／AY13，源前进≥500ms一次。AY晚插话有5个未知回调与终止前1138.7ms无回调，全部保留。',
'active-diagnostic':'AX／AY只有观察改动，无性能优化。AX一次1436.373ms交换中colour主机跨度1390.653ms；AY主步骤1102条均缺确切Slurm step而未验证，不能据此宣称DiT瓶颈。对照15章3359帧／25FPS＝134.36秒，PCM拼接0ms。',
'next-candidate':'GPU已释放，3568秒仅结算7.136元，105导出SHA核验；监控正常退出，不重启。累计396.892675元＋所有剩余预留39.60元＝436.492675元，硬限500元。下一步本地查scope与colour／事件循环边界，尚无新GPU预留或提交。'}
for ident,text in texts.items():t,n=re.subn(r'<p id="'+ident+r'">[\s\S]*?</p>','<p id="'+ident+'">'+text+'</p>',t,count=1);assert n==1
links=' · '.join('<a href="'+prefix+Path(x['path']).name+'">817515 '+x['arm']+'-'+x['phase']+'完整录像</a>' for x in read('full-video-check.json'))
t=t.replace('<p id="full-counterexamples">','<p id="full-counterexamples">'+links+' · ',1)
demo='<p id="latest-demo"><a href="'+prefix+'r13-AY-stress-early-full.mp4">当前完整动作打断demo：AY，2026-11-10，85.45秒</a>。约40.82秒打断；保留0.9秒停顿和停声后嘴动。选择本轮相对完整的一条，不代表最终验收或总体最优。</p>\n'
t=t.replace('<p id="full-counterexamples">',demo+'<p id="full-counterexamples">',1);p.write_text(t,'utf8')
assert json.loads(re.search(r'const data=([\s\S]*?), model=',t).group(1))[1:]==old
canvas=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx');cb=canvas.read_text('utf8');shutil.copy2(canvas,V/'canvas-before-817515.canvas.tsx')
start=cb.index('<H2>817515');end=cb.index('<H2>816064',start)
section='''<H2>817515 · 最新完整打断 demo；连续性仍未验收</H2>
<Text>2026年11月10日北京时间12:01:48–13:01:16，ACD1-22运行3568秒，六子进程回收、GPU释放、本线队列空。仅结算7.136元，105导出SHA核验，监控正常退出。累计396.892675元＋所有剩余预留39.60元＝436.492675元，硬限500元。</Text>
<Link href="DEMO">AY早打断完整85.45秒：托下巴介绍小组项目 → 插话放手 → 一句话早餐 → 恢复</Link>
<Text>当前四条完整动作打断录屏中选取AY早插话：旧声实际进行中通知打断，抽帧见放手，新任务生成一句包子推荐且完整解码声轨保留。约40.82秒开始打断；0.9秒停顿、3.399秒新回答首声等待及停声后嘴动均不剪除。生成文本不等于逐词人工听验，这不是物理声画验收，也不证明总体最优。</Text>
<Text>12通输入完整，正式3对、早晚2对、预热分开。正式普通首声AX3.422／AY2.6855秒各6，恢复3.341／4.461秒各3；AY正式1通知前自然停声排除取消计时。固定AX先AY后及不同回答不支持因果提速。</Text>
<Text>整通25个显示或回调≥250ms间隔（AX12／AY13），一次已知源前进550ms含正常50ms步长。AY晚插话最大回调1849.9ms、5未知回调、终止前1138.7ms无回调；附近loop_lag1545ms和瞬时栈不是单一原因。</Text>
<Text>两版decode/backend/reserve实际开关均开启。AX1150对、AY1102对后端trace；AX原worker LF5385 trace590／代际3／stage575／first4697交换1436.373ms，colour/bg_lock主机区间1390.653ms。重叠同步／排队不相加，不能称纯GPU内核或像素优化收益。AY1102条新主步骤记录全部缺确切Slurm step，保持未验证，PreSTP门未满足。</Text>
<Text>ordinary wait/admit AX16／16、AY15／15；AY正式2第四普通沿原speculative路径，不能计为第16次defer。两版strict owned均32＋8帧，末6584／6080有发送与浏览器但缺精确native；五次自然尾部有两次缺精确native。20个完整15秒低音量窗口仍嘴动。</Text>
<Text>实际先看23匿名图，再10密集、5尾部、5静音细节、2标题首帧。仅抽帧；所有失败、原冻结源码与旧37组保留。新增15章，播放器38组528章。下一步仅本地scope解析与colour／事件循环边界研究，无新GPU预留或提交。</Text>
<Link href="VERDICT">817515完整审查与未验证项</Link>
<Link href="COMPARE">AX／AY原速双声轨对照：134.36秒</Link>
<Text>Canvas本轮仅文件更新，未声称编辑器实际渲染。浏览器解码检查另有真实回执，不代替物理声音或完整原速人工验收。</Text><Divider/>

'''.replace('DEMO',str(V/'r13-AY-stress-early-full.mp4').replace('\\','/')).replace('VERDICT',str(V/'verdict.json').replace('\\','/')).replace('COMPARE',str(V/'AX-AY/r13-AX-vs-AY.mp4').replace('\\','/'))
new=cb[:start]+section+cb[end:];assert new[new.index('<H2>816064'):]==cb[end:];canvas.write_text(new,'utf8')
check=(oldR/'check_player_816064.cjs').read_text('utf8').replace('r13-backend-observe-20261109-r1/job-816064','r13-host-step-observe-20261110-r1/job-817515').replace('player-before-816064','player-before-817515').replace('data.length,37','data.length,38').replace('checked,513','checked,528').replace('old_36_groups','old_37_groups')
(R/'check_player_817515.cjs').write_text(check,'utf8')
browser=(oldR/'browser_player_816064.cjs').read_text('utf8').replace('r13-backend-observe-20261109-r1/job-816064','r13-host-step-observe-20261110-r1/job-817515').replace('browser-player-profile-r2','browser-player-profile-r1').replace('browser-player-chrome-r2','browser-player-chrome-r1').replace('length===37','length===38').replace('job-816064-AW-AX','job-817515-AX-AY').replace('135.48','134.36').replace('Older36','Older37')
browser=re.sub(r'for\(const start of \[[^\]]+\]\)', 'for(const start of '+json.dumps([x['start'] for x in clip['chapters']])+')',browser)
# In the same real browser, verify the selected complete demo at meaningful points.
needle="console.log(JSON.stringify({passed:true,seeks:checks.length,playback_seconds:after-before}));"
insert='''const demoPath=path.join(V,'r13-AY-stress-early-full.mp4');
  await ev(`document.querySelector('#player').src=${JSON.stringify(pathToFileURL(demoPath).href)};document.querySelector('#player').load()`);
  const demoChecks=[];
  for(const target of [0,30.4,40.82,42.8,49.9,54.32,69.32,77.5,84]){
   await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player');const until=performance.now()+12000;const poll=()=>{if(v.readyState>=2){v.currentTime=${target};resolve(true);}else if(performance.now()>until)reject(Error('demo load'));else setTimeout(poll,30)};poll()})`);
   const z=await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player'),until=performance.now()+12000;const poll=()=>{if(v.error)reject(Error(v.error.message));else if(v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-${target})<0.1)resolve({target:${target},time:v.currentTime,duration:v.duration,width:v.videoWidth,height:v.videoHeight,audioBytes:v.webkitAudioDecodedByteCount,videoBytes:v.webkitVideoDecodedByteCount});else if(performance.now()>until)reject(Error('demo seek'));else setTimeout(poll,30)};poll()})`);
   assert(z.audioBytes>0&&z.videoBytes>0&&z.duration>85&&z.duration<86);demoChecks.push(z);
  }
  fs.writeFileSync(path.join(V,'demo-browser-check.json'),JSON.stringify({passed:true,checks:demoChecks,scope:'Actual Chrome decodes and seeks complete new demo. Muted programmatic playback, not word-by-word listening or physical audiovisual acceptance.'},null,2)+'\\n');
  console.log(JSON.stringify({passed:true,seeks:checks.length,demo_seeks:demoChecks.length,playback_seconds:after-before}));'''
assert needle in browser;browser=browser.replace(needle,insert);(R/'browser_player_817515.cjs').write_text(browser,'utf8')
proof=dict(old_groups=37,new_groups=38,old_chapters=513,new_chapters=528,old_data_unchanged=True,player_before_sha256=sha(backup),player_after_sha256=sha(p),canvas_before_sha256=sha(V/'canvas-before-817515.canvas.tsx'),canvas_after_sha256=sha(canvas),canvas_old_sections_unchanged=True,canvas_scope='File updated only; editor render not claimed',epoch=datetime.datetime.now(datetime.timezone.utc).isoformat())
(V/'player-canvas-update-proof.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n','utf8');shutil.copy2(__file__,R/'update_player_817515.py');print(json.dumps(proof))
