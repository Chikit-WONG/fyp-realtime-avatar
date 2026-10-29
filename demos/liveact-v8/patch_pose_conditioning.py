"""Experimental split conditioning: current pose via VAE, original via CLIP.

Upstream uses one image for both. This does not add a trained identity adapter
or preserve temporal KV across turns; quality must be checked on actual video.
"""
import ast
import sys
from pathlib import Path


def patch(text):
    if '# FYP_SPLIT_POSE_IDENTITY_V1' in text:
        return text
    start=text.index('    def generate_and_push(')
    prefix,text=text[:start],text[start:]
    old="""            cache_key=(hashlib.sha256(open(img_path,'rb').read()).hexdigest(),main_prompt,
                       self.height,self.width,self.args.seed)"""
    new="""            # FYP_SPLIT_POSE_IDENTITY_V1
            identity_path=params.get('identity_path',img_path)
            identity_key=hashlib.sha256(open(identity_path,'rb').read()).hexdigest()
            cache_key=(hashlib.sha256(open(img_path,'rb').read()).hexdigest(),identity_key,main_prompt,
                       self.height,self.width,self.args.seed)"""
    assert text.count(old)==1, 'Unexpected static cache implementation'
    text=text.replace(old,new)
    old='                    clip_context = self.clip.visual(cond_image)'
    new="""                    # Fixed original image anchors visual features. The VAE
                    # conditioning below still starts from the actual current pose.
                    clip_key=(identity_key,self.height,self.width)
                    if getattr(self,'_fyp_identity_key',None)==clip_key:
                        clip_context=self._fyp_identity_context
                    else:
                        identity_image=Image.open(identity_path).convert('RGB')
                        identity_cond=self.transform(identity_image).unsqueeze(1).unsqueeze(0).to(self.device,torch.bfloat16)
                        clip_context=self.clip.visual(identity_cond)
                        self._fyp_identity_key=clip_key
                        self._fyp_identity_context=clip_context
                    if self.rank==0:
                        print(f'[PoseCondition] task={task_id} pose={cache_key[0][:12]} identity={identity_key[:12]}',flush=True)"""
    assert text.count(old)==1, 'Unexpected CLIP conditioning implementation'
    text=text.replace(old,new)
    text=prefix+text
    ast.parse(text)
    return text


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    assert root.name=='fyp-renderer-lab-20260926', 'Isolated lab only'
    target=root/'source/LiveAct/demo.py'
    before=target.read_text(encoding='utf-8')
    after=patch(before)
    backup=target.with_name('demo.before-pose-v7.py')
    if not backup.exists():backup.write_text(before,encoding='utf-8')
    target.write_text(after,encoding='utf-8')
    print('Split pose/identity conditioning installed; actual GPU quality pending')
