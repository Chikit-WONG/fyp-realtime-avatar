"""Optional run-scoped experimental identity branches for the isolated service."""
import os
import contextlib,hashlib,io,json,pathlib,sys,time
import torch
ROOT=pathlib.Path(__file__).resolve().parent
MODULES=ROOT/'identity_modules'
if str(MODULES) not in sys.path:sys.path.insert(0,str(MODULES))
from identity_settings import validate_identity

def spatial_weights(crop):
    blob=io.BytesIO();crop.save(blob,format='PNG');digest=hashlib.sha256(blob.getvalue()).hexdigest()
    cache=ROOT/'identity_cache';cache.mkdir(exist_ok=True);path=cache/(digest+'.pt')
    if path.exists():return torch.load(path,map_location='cpu',weights_only=True)['spatial_weights']
    legacy=pathlib.Path(os.environ.get('LIVEACT_IDENTITY_SPATIAL_ROOT', str(ROOT/'identity_assets/spatial')))
    if (legacy/'reports/spatial.json').is_file() and digest==json.loads((legacy/'reports/spatial.json').read_text())['reference_crop_sha256']:
        weights=torch.load(legacy/'weights/spatial.pt',map_location='cpu',weights_only=True)['spatial_weights']
    else:
        from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
        from resampler import Resampler,reshape_tensor
        assets=pathlib.Path(os.environ.get('LIVEACT_IDENTITY_ANIMATOR_ASSETS', str(ROOT/'identity_assets/animator')))
        state=torch.load(assets/'animator.ckpt',map_location='cpu',weights_only=True)['state_dict']
        state={k.removeprefix('module.image_proj_model.'):v for k,v in state.items() if k.startswith('module.image_proj_model.')}
        model=Resampler(dim=768,depth=4,dim_head=64,heads=12,num_queries=16,embedding_dim=1280,output_dim=768,ff_mult=4).eval()
        model.load_state_dict(state,strict=True)
        encoder=CLIPVisionModelWithProjection.from_pretrained(assets/'image_encoder',local_files_only=True).eval()
        captured=[]
        def capture(module,args):
            x,lat=args;x=module.norm1(x);lat=module.norm2(lat)
            q=reshape_tensor(module.to_q(lat),module.heads)
            k=reshape_tensor(module.to_kv(torch.cat([x,lat],dim=-2)).chunk(2,-1)[0],module.heads)
            captured.append(((q*module.scale)@k.transpose(-1,-2)).float().softmax(-1).mean(1)[0,:,1:257])
        model.layers[-1][0].register_forward_pre_hook(capture)
        features=encoder(**CLIPImageProcessor()(images=crop.resize((224,224)),return_tensors='pt'),output_hidden_states=True).hidden_states[-2]
        model(features);weights=captured[0];weights=weights/weights.sum(-1,keepdim=True)
    assert weights.shape==(16,256) and torch.isfinite(weights).all()
    temporary=path.with_suffix('.partial');torch.save({'spatial_weights':weights.detach().cpu()},temporary);temporary.replace(path)
    return weights

@contextlib.contextmanager
def identity_run(engine,params):
    settings=validate_identity(params.get('identity',{}))
    folder=pathlib.Path(params['artifact_dir']);report={'settings':settings,'effective':settings['method']!='off' and settings['gain']>0,'full_official_adapter_port':False}
    if not report['effective']:
        (folder/'identity_runtime.json').write_text(json.dumps(report,indent=2));yield;return
    compiled=engine.wan_i2v_model;model=getattr(compiled,'_orig_mod',compiled)
    own_forward=model.__dict__.get('forward');controller=None;start=time.monotonic()
    report.update(model_execution='uncompiled only for active experimental branch',precomputed_denoise_cache_reused=False)
    try:
        engine.wan_i2v_model=model
        engine.precompute_cache.clear()
        from liveact_experiments import get_variant
        from run_concat_videos import head_crop
        variant=get_variant(params['variant'])
        with torch.inference_mode(),torch.random.fork_rng(devices=[int(engine.device)]):
            static=engine._prepare_static_conditions(params,variant)
            tensor,crop,box=head_crop(static['cond_image'],static['alpha_rgb'])
            with torch.autocast('cuda',dtype=torch.bfloat16):latent=engine.vae.encode(tensor).to('cuda:0').unsqueeze(0)
            times=[float(t) for t in variant.timesteps[:-1]]
            if settings['method']=='concat':
                from concat_reference import FrozenAdaLNTransport
                from joint_reference import JointReference
                donor=FrozenAdaLNTransport(pathlib.Path(os.environ.get('LIVEACT_IDENTITY_CONCAT_WEIGHTS', str(ROOT/'identity_assets/concat_adaln_reference'))),5120,40).to('cuda:0')
                controller=JointReference(model,donor,latent,times);controller.use_rotated_query=True
                controller.prepare('static',settings['mix'],settings['gain'])
                report['implementation']='Previous heuristic Concat-ID AdaLN static reference transplant'
            else:
                from spatial_reference import SpatialReference
                controller=SpatialReference(model,latent,times,spatial_weights(crop),box,(engine.width,engine.height));controller.use_rotated_query=False
                controller.prepare('id',0.,settings['gain'])
                report['implementation']='ID-Animator spatial weighting of native LiveAct reference features; no SD K/V or LoRA port'
        report['prepare_seconds']=time.monotonic()-start
        (folder/'identity_runtime.json').write_text(json.dumps(report,indent=2))
        yield
    except Exception as exc:
        report['error']=str(exc)
        raise
    finally:
        if controller is not None:report['diagnostics']=controller.diagnostics()
        if own_forward is None:model.__dict__.pop('forward',None)
        else:model.forward=own_forward
        for block in model.blocks:
            for key in ['_concat_controller','_concat_layer']:
                if hasattr(block.self_attn,key):delattr(block.self_attn,key)
        engine.wan_i2v_model=compiled
        (folder/'identity_runtime.json').write_text(json.dumps(report,indent=2))
