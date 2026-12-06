"""Offline single-GPU video comparison; never starts or calls the live service."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def head_crop(cond_image, alpha_rgb):
    import numpy as np
    import torch
    from PIL import Image
    mask = alpha_rgb.squeeze().float().cpu().numpy()
    height, width = mask.shape
    ys, xs = np.where(mask >= 0.1)
    if ys.size < 32:
        y0, y1, x0, x1 = 0, max(32, int(height * .58)), int(width * .12), int(width * .88)
    else:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max())+1, int(xs.min()), int(xs.max())+1
        face_h = max(32, int((y1-y0)*.48))
        y1 = min(height, y0+face_h)
        pad = int(.12 * max(1, x1-x0))
        x0, x1 = max(0,x0-pad), min(width,x1+pad)
        y0 = max(0,y0-int(.08*face_h))
    rgb = ((cond_image[0,:,0].float()+1)*127.5).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
    crop = Image.fromarray(rgb[y0:y1,x0:x1])
    arr = np.asarray(crop.resize((width,height), Image.Resampling.BICUBIC)).astype('float32')/127.5-1
    tensor = torch.from_numpy(arr).permute(2,0,1)[None,:,None].to(cond_image.device,cond_image.dtype)
    return tensor, crop, [x0,y0,x1,y1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--mask',type=Path,required=True)
    parser.add_argument('--audio',type=Path,required=True)
    parser.add_argument('--arms', default='baseline,native_ref,concat025,concat075')
    args=parser.parse_args()
    root=args.experiment_root.resolve()
    output=args.output.resolve()
    if output.exists(): raise FileExistsError(f'Refusing existing result directory: {output}')
    output.mkdir(parents=True)
    os.environ.update({
        'SOULX_MODEL_ROOT':'/data/models', 'SOULX_MODEL_CACHE_ROOT':str(root/'cache'),
        'PYTHONNOUSERSITE':'1', 'OMP_NUM_THREADS':'8', 'TOKENIZERS_PARALLELISM':'false',
        'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
    })
    # Visibility is set by the launcher to physical GPU 0 only.
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('This experiment must run with CUDA_VISIBLE_DEVICES=0')
    sys.path.insert(0,str(root/'liveact'))
    os.chdir(root/'liveact')
    import torch
    torch.set_num_threads(8)
    import demo
    from liveact_experiments import get_variant, get_chunk_plan
    from concat_reference import FrozenAdaLNTransport, ReferenceBank
    assert Path(demo.__file__).resolve().is_relative_to(root/'liveact')
    import model_liveact.model_memory as model_module
    assert Path(model_module.__file__).resolve().is_relative_to(root/'liveact')
    # Quality exploration only: skip expensive benchmark warmup/compilation.
    demo.DistributedVideoEngine._warmup=lambda self: print('Uncompiled offline quality run; no benchmark warmup',flush=True)
    engine_args=SimpleNamespace(
        ckpt_dir='/data/models/liveact/LiveAct',
        wav2vec_dir='/data/models/liveact/chinese-wav2vec2-base',
        size='256*416',seed=42,t5_cpu=True,no_compile=True,block_offload=False,
        fp8_kv_cache=True,pipeline_vae_device=None,vae_mode='default',
        use_light_tae=False,use_light_vae=False,use_flash_vae=False,
        video_save_path=str(output/'generated'),
    )
    engine=demo.DistributedVideoEngine(engine_args)
    engine.wan_i2v_model.requires_grad_(False)
    print('Independent LiveAct model loaded',flush=True)
    # Log model chunk progress without creating an HTTP API.
    engine._publish=lambda run,event,**kw: print(json.dumps({'run':run,'event':event,
        **{k:v for k,v in kw.items() if 'base64' not in k}},default=str),flush=True)
    variant=get_variant('V')
    common=dict(variant='V',resolution=[256,416],seed=42,fps=20,
                avatar_id='2869f8a8551fdce47b5c2335',mask_revision=0,
                prompt='A person is speaking naturally to the camera',
                img_path=str(args.image.resolve()),mask_path=str(args.mask.resolve()),
                audio_path=str(args.audio.resolve()),first_frame_audio_mode='legacy-muted',
                browser_audio_mode='visual_only',streaming_audio=False,kv_active_range=True)
    with torch.inference_mode():
        static=engine._prepare_static_conditions(common,variant)
        crop_tensor,crop_image,crop_box=head_crop(static['cond_image'],static['alpha_rgb'])
        crop_image.save(output/'reference_head_crop.png')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            reference_latent=engine.vae.encode(crop_tensor).to('cuda:0').unsqueeze(0)
        donor=FrozenAdaLNTransport(root/'weights/concat_adaln_reference',5120,40).to('cuda:0')
        from safetensors.torch import save_file, load_file
        converted={
            'source_time_projection.weight':donor.weight.cpu().contiguous(),
            'source_time_projection.bias':donor.bias.cpu().contiguous(),
            'target_reference_modulations':torch.cat([donor.modulation(i).cpu() for i in range(40)],dim=0).contiguous(),
        }
        converted_path=root/'weights/concat_adaln_factorized_liveact_v1.safetensors'
        if converted_path.exists():
            saved=load_file(str(converted_path))
            if saved.keys()!=converted.keys() or any(not torch.equal(saved[k],v) for k,v in converted.items()):
                raise ValueError('Existing converted weights differ; refusing to overwrite')
            del saved
        else:
            save_file(converted,str(converted_path),metadata={'method':'deterministic_channel_and_depth_interpolation; no_training'})
        del converted
        controller=ReferenceBank(engine.wan_i2v_model,donor,reference_latent,
                                 [float(t) for t in variant.timesteps[:-1]],video_gain=.2)
        config={
            'experiment':'frozen_Concat_ID_to_LiveAct_v1',
            'conversion':'linear channel interpolation 5120->1536 before source SiLU+Linear, then per-group 1536->5120; linear depth mapping 30->40',
            'normalization':'reference AdaLN group RMS matched to native before interpolation',
            'reference_route':'native VAE+I2V patch embedding, shared frozen self-attention+FFN, no reference text/audio; fixed side-position reference KV bank',
            'deviations_from_official':['reference bank is independently precomputed per timestep, not jointly updated with generated video',
                                        'fixed reference temporal position 0 for streaming cache',
                                        'head crop from historical mask heuristic, no official face detector/parser',
                                        'native 14B I2V patch embedding and backbone; transplanted AdaLN only'],
            'training':False,'compiled':False,'benchmark_valid':False,'input_audio_mode':'offline replay with V streaming latent/cache schedule',
            'source_weights':str(root/'weights/concat_adaln_reference'),
            'converted_weights':str(converted_path),'converted_sha256':digest(converted_path),
            'head_crop_box_xyxy':crop_box,
            'inputs':{'image_sha256':digest(args.image),'audio_sha256':digest(args.audio),'mask_sha256':digest(args.mask)},
            'video_gain':.2,'arms':{},
        }
        (output/'experiment.json').write_text(json.dumps(config,indent=2))
        all_arms={'baseline':None,'native_ref':0.,'concat025':.25,'concat075':.75}
        for label in args.arms.split(','):
            mix=all_arms[label]
            folder=output/label
            folder.mkdir()
            params=dict(common,run_id=label,artifact_dir=str(folder))
            for source,name in [(args.image,'input_avatar.png'),(args.mask,'mask-r0.png'),(args.audio,'input_audio.wav')]:
                shutil.copy2(source,folder/name)
            params.update(img_path=str(folder/'input_avatar.png'),mask_path=str(folder/'mask-r0.png'),audio_path=str(folder/'input_audio.wav'))
            engine.precompute_cache.clear()
            engine.static_condition_cache.clear()
            engine._reset_kv_cache()
            controller.enabled=False
            controller.calls=controller.applied_calls=0
            controller.residual_rms_samples=[]
            if mix is not None: controller.prepare(mix)
            key=engine._precompute_key(params,variant,get_chunk_plan(variant.chunk_plan))
            engine.static_condition_cache[key.digest]={'static':static,'prepare_ms':0.,'created_epoch_ms':time.time_ns()/1e6}
            # Online precompute is skipped; both V steps are executed at stage 0.
            run_config={**params,'donor_mix':mix,'video_gain':0 if mix is None else .2,
                        'compiled':False,'precompute_reuse':False,'conversion_experiment':True}
            (folder/'config.json').write_text(json.dumps(run_config,indent=2))
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            start=time.perf_counter()
            engine.generate_experiment(params)
            torch.cuda.synchronize()
            probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(folder/'video.mp4')]))
            diag=controller.diagnostics()
            diag.update(donor_mix=mix,elapsed_seconds=time.perf_counter()-start,ffprobe=probe,
                        video_sha256=digest(folder/'video.mp4'))
            (folder/'injection_diagnostics.json').write_text(json.dumps(diag,indent=2))
            config['arms'][label]=diag
            (output/'experiment.json').write_text(json.dumps(config,indent=2))
            print(f'ARM_COMPLETE {label} {folder / "video.mp4"}',flush=True)
        controller.enabled=False
    (output/'COMPLETE').write_text('All requested offline comparison arms completed.\n')


if __name__=='__main__':
    main()
