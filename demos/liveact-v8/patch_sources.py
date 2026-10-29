"""Patch isolated experiment copies only; original deployments stay untouched."""
import ast,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
assert root.name=='fyp-renderer-lab-20260926'

def edit(path,fn):
    text=fn(path.read_text());ast.parse(text);path.write_text(text)

flash=root/'source/FlashTalk'
edit(flash/'flash_talk/wan/modules/t5.py',lambda s:s.replace('device=torch.cuda.current_device(),',"device='cuda',")
     .replace('from optimum.quanto import quantize, freeze, qint8,requantize','')
     .replace('            requantize(model,', '            from optimum.quanto import requantize\n            requantize(model,'))
edit(flash/'flash_talk/src/pipeline/flash_talk_pipeline.py',lambda s:s.replace('COMPILE_MODEL = True','COMPILE_MODEL = os.environ.get("FYP_COMPILE", "0") == "1"')
     .replace('COMPILE_VAE = True','COMPILE_VAE = os.environ.get("FYP_COMPILE", "0") == "1"'))

path=flash/'flash_talk/wan/modules/attention.py'
text=path.read_text()
if 'from sdpa_compat import masked_sdpa' not in text:
    marker='    half_dtypes = (torch.float16, torch.bfloat16)'
    assert text.count(marker)==1
    text=text.replace(marker,'''    from sdpa_compat import masked_sdpa
    return masked_sdpa(q,k,v,q_lens,k_lens,dropout_p,softmax_scale,q_scale,causal,window_size)
'''+marker)
    ast.parse(text);path.write_text(text)

live=root/'source/LiveAct/demo.py'
text=live.read_text()
marker='''            # 2. Rank0 启动 ffmpeg
            if self.rank == 0:'''
if marker in text:
    text=text.replace(marker,'''            # 2. Optional recording: browser bridge already delivers media.
            if self.rank == 0 and os.environ.get('FYP_RECORD_VIDEO','0') == '1':''')
ast.parse(text);live.write_text(text)
text=live.read_text()
if 'FYP_STATIC_CACHE' not in text:
    start=text.index('            image = Image.open(img_path).convert("RGB")',text.index('def generate_and_push'))
    end=text.index('            print("\\n" + "=" * 30)',start)
    body=text[start:end]
    names='cond_image, clip_context, ref_target_masks, frame_num_init, y, edit_prompts, context_0'
    replacement='''            # Own implementation: cache only audio-independent conditioning.
            # Never cache audio-dependent predictions or reuse another turn's KV.
            import hashlib
            cache_key=(hashlib.sha256(open(img_path,'rb').read()).hexdigest(),main_prompt,
                       self.height,self.width,self.args.seed)
            allow_cache=os.environ.get('FYP_STATIC_CACHE','1')=='1' and not prompt_list
            torch.manual_seed(self.args.seed)
            if allow_cache and getattr(self,'_fyp_static_key',None)==cache_key:
                '''+names+'''=self._fyp_static_values
                stats['static_cache_hit']=1.
            else:
'''+''.join('    '+line if line.strip() else line for line in body.splitlines(keepends=True))+'''
                if allow_cache:
                    self._fyp_static_key=cache_key
                    self._fyp_static_values=('''+names+''')
'''
    text=text[:start]+replacement+text[end:]
    ast.parse(text);live.write_text(text)
print('Isolated source patches applied; GPU quality/performance not validated')

# Extremely short TTS chunks previously produced zero encoder frames and killed
# both ranks. Pad feature input only, keeping the bridge's actual PCM duration.
text=live.read_text()
start=text.index('def resample_audio(audio, sr, fps):')
end=text.index('\ndef ',start+4)
text=text[:start]+'''def resample_audio(audio, sr, fps):
    from audio_features import resample_audio_features
    return resample_audio_features(audio,sr,fps)

'''+text[end:]
ast.parse(text);live.write_text(text)
edit(root/'source/LiveAct/util_liveact.py',lambda s:s.replace(
    'video_length = audio_duration * fps', 'video_length = max(1, audio_duration * fps)'))

# Continuous speech within ONE turn. Preserve temporal KV and pre_latent across
# clauses, but always reset them for a new request/turn as upstream does.
text=live.read_text()
if 'fyp_next_audio' not in text:
    text='from fyp_liveact_bridge import next_audio as fyp_next_audio\n'+text
    start=text.index('    def generate_and_push(')
    head,body=text[:start],text[start:]
    marker='            for iteration in range(iter_total_num):\n'
    assert body.count(marker)==1
    body=body.replace(marker,'''            import itertools
            fyp_streaming=params.get('fyp_streaming',False)
            fyp_audio_path=audio_path
            for iteration in (itertools.count() if fyp_streaming else range(iter_total_num)):
                if fyp_streaming:
                    consumed=0 if iteration==0 else 21+(iteration-1)*32
                    required=21+iteration*32
                    plan=[fyp_next_audio(task_id,required,consumed,fps) if self.rank==0 else None]
                    if self.use_dist:
                        dist.broadcast_object_list(plan,src=0,group=self.control_pg)
                    plan=plan[0]
                    if plan.get('error'):raise RuntimeError(plan['error'])
                    if plan['stop']:break
                    if plan['path']!=fyp_audio_path:
                        audio_ori,sr_ori=torchaudio.load(plan['path'])
                        audio_resampled,_=resample_audio(audio_ori,sr_ori,fps)
                        audio_embedding=get_embedding(audio_resampled[0],self.wav2vec_feature_extractor,
                            self.audio_encoder,device=self.device)
                        fyp_audio_path=plan['path']
                    iter_total_num=chunks_for_audio(plan['duration'],fps,self.blksz_lst[0],self.blksz_lst[-1],self.vae_stride[0])
''')
    text=head+body
    ast.parse(text);live.write_text(text)
