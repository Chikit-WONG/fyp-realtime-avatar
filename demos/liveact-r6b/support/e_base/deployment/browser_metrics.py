"""Allow only bounded numeric telemetry and fixed enums; never save speech/text."""
import math
import re
import json
import time
from pathlib import Path

TOP_NUMBERS={'version','started_performance_ms','elapsed_s','initial_buffer_s','request_sent_s',
             'first_media_received_s','first_frame_draw_s','first_frame_animation_callback_s',
             'first_audio_output_estimated_s','generation_done_s','speech_end_to_first_audio_estimated_s',
             'vad_endpoint_delay_s','audio_scheduled_gap_count','audio_scheduled_gap_s','max_frame_callback_late_s',
             'admitted_audio_s','reply_limit_s', 'first_frames_decoded_s','first_non_silent_audio_output_estimated_s',
             'both_media_ready_s','speech_end_to_first_non_silent_audio_estimated_s','speech_end_to_first_frame_draw_s',
             'speech_end_to_both_media_ready_s','idle_cancel_start_s','idle_cancel_done_s','audio_context_ready_s',
             'round','seed','temperature','fixture_sample_rate','fixture_samples','input_speech_end_sample',
             'replay_max_late_s','non_silent_threshold'}
PACKET_NUMBERS={'received_s','frames','scheduled_audio_start_s','audio_duration_s','queued_audio_s','non_silent_offset_s'}
SERVER_NUMBERS={'asr_s','first_token_s','first_tts_s','last_tts_s','first_media_s','total_s','first_clause_s','first_tts_packet_s','first_tts_clause_s',
                'first_audio_admitted_s','renderer_started_s','first_renderer_event_s','first_tts_request_s',
                'asr_start_s','asr_done_s','llm_request_s','llm_done_s','tts_request_s',
                'first_tts_clause_complete_s','first_audio_append_request_s','first_render_request_s',
                'first_render_ack_s','server_media_complete_s','first_raw_renderer_media_s'}


def browser_window(root,job):
    try:
        state=json.loads((Path(root)/'results'/('browser-window-'+str(job)+'.json')).read_text())
        if (str(state.get('job_id'))==str(job) and state.get('phase')=='open'
                and isinstance(state.get('deadline_epoch'),(int,float)) and state['deadline_epoch']>time.time()):
            return {'open':True,'deadline_epoch':state['deadline_epoch']}
    except (OSError,ValueError,TypeError):pass
    return {'open':False}


def numbers(source,allowed):
    return {k:v for k,v in source.items() if k in allowed and isinstance(v,(int,float))
            and not isinstance(v,bool) and math.isfinite(v) and 0<=v<=1e12}


def sanitize_metric(value):
    if not isinstance(value,dict):raise ValueError('Expected metric object.')
    result=numbers(value,TOP_NUMBERS)
    if value.get('outcome') not in {'complete','interrupted','failed','incomplete'}:raise ValueError('Invalid metric outcome.')
    result['outcome']=value['outcome']
    for key in ('reply_limit_reached','hidden_during_turn','audio_context_not_running_during_turn','timed_out','hidden_during_input'):
        if isinstance(value.get(key),bool):result[key]=value[key]
    for key in ('run_id','block_id','trial_id','prompt_id','arm','backend','audio_admission'):
        item=value.get(key)
        if isinstance(item,str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,96}',item):result[key]=item
    if isinstance(value.get('fixture_sha256'),str) and re.fullmatch(r'[a-f0-9]{64}',value['fixture_sha256']):result['fixture_sha256']=value['fixture_sha256']
    for key,allowed in {'audio_clock':{'getOutputTimestamp','AudioContext latency fallback'},
                        'input_mode':{'text','uploaded_wav','microphone_vad','simulated_microphone_vad'},
                        'idle_policy':{'disabled_fixed_pose'},
                        'voice_endpoint_annotation':{'pcm_abs_gt_0.003_simulated_microphone'},
                        'failure_stage':{'fixture_or_vad','turn_preparation','browser_harness'},
                        'page_visibility_at_start':{'visible','hidden','prerender'},
                        'page_visibility_at_end':{'visible','hidden','prerender'},
                        'audio_context_state_at_end':{'running','suspended','closed'}}.items():
        if value.get(key) in allowed:result[key]=value[key]
    packets=value.get('packets',[])
    if not isinstance(packets,list) or len(packets)>128 or any(not isinstance(x,dict) for x in packets):
        raise ValueError('Invalid bounded packet metrics.')
    result['packets']=[numbers(p,PACKET_NUMBERS) for p in packets]
    if isinstance(value.get('server_timings'),dict):result['server_timings']=numbers(value['server_timings'],SERVER_NUMBERS)
    result['physical_audio_and_display']='not measured; browser clock estimate and canvas callbacks only'
    return result
