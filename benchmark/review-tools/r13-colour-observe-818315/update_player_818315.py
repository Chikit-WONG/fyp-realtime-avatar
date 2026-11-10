from pathlib import Path
import json,re,hashlib,shutil,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');R=P/'output/r13-colour-observe-20261110-r1/job-818315/review';H=P/'deployment/r13-colour-observe-review-20261110-r1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
player=P/'output/r13-transition-20261031-r1/对照播放.html';before=player.read_text('utf8');data=re.search(r'const data=([\s\S]*?), model=',before).group(1);groups=json.loads(data);assert len(groups)==38 and sum(len(x['chapters']) for x in groups)==528
backup=R/'player-before-818315.html';assert not backup.exists();shutil.copy2(player,backup)
texts={'latest-attempt':'818315已结束并完成失败审查：AZ的fast_sr.py整文件导入因future语句位置错误而退出，旧CPU提取体检查漏掉该启动错误。AY六通输入完整；AZ无录制，因此没有有效AY／AZ对照。连续性仍未验收。','active-diagnostic':'AY整通7次显示或回调≥250ms间隔，最长2149.9ms；一次源前进550ms含正常50ms。1106条主worker host-step身份核实，colour细分记录0。回退前1911.116ms主机模型调用不接到恢复后的first1537，也不代表纯DiT或优化收益。','next-candidate':'GPU已释放，2483秒仅结算4.966元，76导出SHA通过，监控退出且OS锁释放。累计401.858675＋全部剩余预留39.60＝441.458675元；原50元缓冲已恢复，计算可预留8.541325元。下一优先事项为男女声真实同文案试听；尚无新GPU预留或部署。'}
t=before
for ident,msg in texts.items():t,n=re.subn(r'<p id="'+ident+r'">[\s\S]*?</p>','<p id="'+ident+'">'+msg+'</p>',t,count=1);assert n==1
media=json.loads((R/'full-video-check.json').read_text('utf8'));prefix='../r13-colour-observe-20261110-r1/job-818315/review/'
links=' · '.join('<a href="'+prefix+Path(x['path']).name+'">818315 AY '+x['phase']+'完整反例</a>' for x in media)
t=t.replace('<p id="full-counterexamples">','<p id="full-counterexamples">'+links+' · ',1)
assert re.findall(r'<script[^>]*>([\s\S]*?)</script>',t)==re.findall(r'<script[^>]*>([\s\S]*?)</script>',before)
assert re.search(r'<p id="latest-demo">[\s\S]*?</p>',t).group()==re.search(r'<p id="latest-demo">[\s\S]*?</p>',before).group()
player.write_text(t,'utf8')
canvas=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx');cb=canvas.read_text('utf8');shutil.copy2(canvas,R/'canvas-before-818315.canvas.tsx');start=cb.index('<H2>818315');end=cb.index('<H2>817515',start)
section='''<H2>818315 · AZ启动失败；完整证据已审查</H2>
<Text>北京时间2026年11月10日16:30:01–17:11:24，ACD1-21作业FAILED。AY完成六通，AZ的fast_sr.py导入时触发future语句位置SyntaxError，未服务ready、无录制。既有AST及提取体CPU检查漏掉整文件启动错误，原失败和冻结包保留；两行导入顺序修正仅为独立本地编译草稿，没有新部署。</Text>
<Text>七个不同子进程分别在AY步骤与最终清理中回收，GPU释放、本线队列空。2483秒仅结算4.966元，76文件逐SHA通过；监控正常退出、OS锁释放，不重启。累计401.858675元加全部剩余预留39.60元为441.458675元。原50元缓冲恢复，当前计算可预留8.541325元；旧单次缓冲授权失效。</Text>
<Text>AY六通输入完整，正式三通、早晚各一和预热分列；AZ缺失所以没有配对对照。普通首声3.136秒六样本，恢复3.561秒三样本。7次整通显示或回调至少250ms间隔，最长2149.9ms；源3070→3081跨源代际前进550ms，包含正常50ms。未知回调0，第四普通后及预热未见达到门限事件。</Text>
<Text>两版严格Slurm launch身份真实核实，AY1106条主worker阶段记录有效；AZ colour细分0条，服务启动失败。AY原LF2578代际1 first1561模型调用主机跨度1911.116ms，发生在双owner恢复ACK之前；新代际2 first1537来自trace196，不能错误拼接或称纯DiT瓶颈。另trace127交换918.560ms，匹配colour主机874.216ms，同步子段不相加。</Text>
<Text>AY普通PCM16次等待／16次准入，13次等待内有发帧，其余三次不足1.3ms；没有GPU PCM内容dump或短flush覆盖。早插话strict owned32＋8帧，末6176的发送、native、浏览器精确对应；4自然尾部中末4123缺精确native。10个完整15秒低音量窗口仍有嘴动。</Text>
<Text>实际先看18匿名图，再看7密集、4尾部、5静音细节，总34图；仅抽帧，不是完整原速人工或物理声画验收。六通AY完整原速、双方声音、全部等待与失败保留。旧38组528章及已交付817515 AY完整demo保留，新日期不等于更好。</Text>
<Link href="VERDICT">818315失败审查与原始证据</Link>
<Link href="VIDEO">AY第一正式完整反例：包含2.15秒停顿</Link>
<Text>下一优先任务为用户要求的“男女声都提供，先试听再选”。声音选择独立候选已有本地界面／HTTP／调用路径检查，真实新男女声样本和完整资格仍为0。先准备真实同文案试听和全套新资格，预算守卫通过后才能部署或GPU实测，不复用已结束作业或单次缓冲授权。</Text>
<Text>Canvas仅文件更新，未声称编辑器渲染或物理验收。</Text><Divider/>

'''.replace('VERDICT',str(R/'verdict.json').replace('\\','/')).replace('VIDEO',str(R/'r13-AY-pair-1-full.mp4').replace('\\','/'))
updated=cb[:start]+section+cb[end:];assert updated[updated.index('<H2>817515'):]==cb[end:];canvas.write_text(updated,'utf8')
proof=dict(passed=True,groups=38,chapters=528,all_old_data_identical=True,all_scripts_identical=True,old_demo_identical=True,new_full_links=6,player_before_sha256=sha(backup),player_after_sha256=sha(player),data_sha256=hashlib.sha256(data.encode('utf8')).hexdigest(),canvas_before_sha256=sha(R/'canvas-before-818315.canvas.tsx'),canvas_after_sha256=sha(canvas),canvas_old_sections_unchanged=True,canvas_scope='File update only; no editor render claim.',epoch=time.time())
(R/'player-canvas-update-proof.json').write_text(json.dumps(proof,indent=2)+'\n','utf8');shutil.copy2(__file__,H/'update_player_818315.py');print(json.dumps(proof))
