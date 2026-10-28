"""Build explicit local-service configs without editing the pinned OAC checkout."""
import argparse,copy,json
from pathlib import Path
import yaml

def compose(source,project,models,renderer):
    if renderer not in ('flashhead','musetalk','liveact'):raise ValueError('Unknown renderer')
    template='flashhead' if renderer=='liveact' else renderer
    original=source/'config'/f'chat_with_openai_compatible_bailian_cosyvoice_{template}_duplex.yaml'
    result=yaml.safe_load(original.read_text(encoding='utf-8'));config=result['default']
    config['service'].update(host='127.0.0.1',port=18381,cert_file=None,cert_key=None)
    engine=config['chat_engine'];engine['model_root']=str(models);engine['concurrent_limit']=1
    engine['handler_search_path']=[str(source/'src/handlers'),str(project/'adapters')]
    handlers=engine['handler_configs']
    # Keep instrumentation identical; upstream enables this only for FlashHead.
    handlers['Manager']={'module':'manager/handler_data_tool'}
    handlers['RtcClient'].update(connection_ttl=1800,output_video_fps=25)
    handlers['SenseVoice']['model_name']=str(models/'SenseVoiceSmall')
    handlers['SmartTurnEOU']['model_path']=str(models/'smart_turn/smart-turn-v3.1-cpu.onnx')
    for key in ['api_url','interrupt_judge_api_url']:handlers['SemanticTurnDetector'][key]='http://127.0.0.1:18232/v1'
    for key in ['model_name','interrupt_judge_model_name']:handlers['SemanticTurnDetector'][key]='public-qwen-vl'
    for key in ['api_key','interrupt_judge_api_key']:handlers['SemanticTurnDetector'][key]='local-placeholder'
    handlers['CosyVoice']={'enabled':True,'module':'oac_tts','api_url':'http://127.0.0.1:18231','speaker':'中文女','sample_rate':22050,'output_sample_rate':24000,
                          'request_timeout':15,'max_request_seconds':60,'max_queued_sentences':8}
    handlers['LLMOpenAICompatible'].update(api_url='http://127.0.0.1:18232/v1',api_key='local-placeholder',model_name='public-qwen-vl',enable_video_input=True,history_length=6)
    image=str(project/'assets/generated/neutral-front-avatar-v1.png')
    if renderer=='flashhead':
        handlers['FlashHead'].update(ckpt_dir=str(models/'SoulX-FlashHead-1_3B'),wav2vec_dir=str(models/'wav2vec2-base-960h'),cond_image_path=image,
                                     fps=25,output_audio_sample_rate=24000,model_type='lite',debug=False)
    elif renderer=='musetalk':
        handlers['AvatarMusetalk'].update(avatar_video_path=str(Path(image).parent),model_dir=str(models/'musetalk'),avatar_model_dir=str(project/'runtime/avatar-cache/musetalk'),
                                          fps=25,batch_size=2,output_audio_sample_rate=24000,debug=False)
    else:
        handlers.pop('FlashHead')
        handlers['LiveAct']={'enabled':True,'module':'oac_liveact','api_url':'http://127.0.0.1:18233','reference_image':image,'fps':25,'sample_rate':24000}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--project',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for renderer in ['flashhead','musetalk','liveact']:
        config=compose(args.source.resolve(),args.project.resolve(),args.models.resolve(),renderer)
        (args.output/(renderer+'.yaml')).write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    print(json.dumps({'configs':['flashhead','musetalk','liveact'],'gpu_requested':False,'accepted_for_inference':False,
                      'required_checks':['Runtime import compatibility','SmartTurn feature compatibility across Transformers versions','Generated-reference preparation','GPU identity and budget gate','Real WebRTC acceptance']}))
if __name__=='__main__':main()
