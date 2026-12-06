"""Keep the r13 inputs and clock correspondence for two paired, original-speed comparisons."""
import array
import hashlib
import json
import os
import re
import shutil
import urllib.parse
import wave
import zlib
from pathlib import Path
import demo_assets
import feedback_study
import reference_contract as c

BLACK_CASE = ("compare_chin_release", "托下巴说三句，听到放手指令后放手", "p11", "p13", True)
RATE = 24000
FPS = 20
WHITE = "d97f89062ba3cda05738b1b11f091bad920058d90a1d958f878551b3c009df33"
BLACK = "7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550"

# The operator hears the end of the first reply before injecting a new microphone recording.
# Neither the action controller nor the renderer receives the script or a future event.
COMPLETED_REPLY = """() => {
  const input = injections.at(-1);
  if (!input || input.id !== 'p11' || source || !frames.length) return false;
  const after = input.last_spoken_t_ms - 300;
  const events = logs.filter(x => x.t_ms >= after);
  const answer = events.find(x => x.type === 'llm_done');
  const done = events.find(x => x.type === 'bot_done' && x.tts_complete && x.tts_status === 'ok');
  const first = events.find(x => x.type === 'avatar_audio_start');
  const sent = first && Number.isFinite(first.pts_offset_ms) && done && done.audio_sec > 0;
  const last = levels.filter(x => x.t_ms >= after && x.rms > .008).at(-1);
  const frame = frames.at(-1);
  const status = events.filter(x => x.type === 'avatar_status').at(-1);
  return Boolean(answer && (answer.text||'').trim() && sent && last && status?.state === 'idle'
    && status.run_id === first.run_id && Number.isInteger(frame.source_index)
    && frame.source_index * 50 >= first.pts_offset_ms + done.audio_sec * 1000
    && performance.now() - last.t_ms >= 1800);
}"""
RELEASE_HEARD = """() => {
  const x=injections.at(-1);
  if (!x || x.id!=='p13') return false;
  return logs.some(e=>e.type==='asr_final' && e.t_ms>=x.last_spoken_t_ms-300 &&
    /手.*放|放.*手/.test(e.text||''));
}"""

def digest(data):
    return hashlib.sha256(data).hexdigest()

def sentence_text(text):
    return [s.strip() for s in re.split(r"[。！？!?]+|\n+", text) if s.strip()]

def bind_run(state, metrics):
    frames = [x for x in metrics["frames"] if isinstance(x.get("source_index"),int)]
    codes = {x["source_run_code"] for x in frames}
    names = {e["run_id"] for e in metrics["logs"] if e.get("run_id") and e["type"]=="avatar_status"}
    names = {n for n in names if re.fullmatch(r"[A-Za-z0-9_-]{1,128}",n)}
    matches = [n for n in names if (zlib.crc32(n.encode()) & 65535) in codes]
    if len(matches)!=1 or len(codes)!=1 or len(frames)<2:
        raise ValueError("Cannot bind the complete stamped scene to one owned worker run")
    run = state/"runs"/matches[0]
    if run.is_symlink() or run.resolve().parent != (state/"runs").resolve():
        raise ValueError("Unexpected worker path")
    cfg = c.read(run/"config.json")
    if (cfg["run_id"],cfg["streaming_audio"],cfg["stream_audio_sample_rate"],cfg["fps"]) != (run.name,True,RATE,FPS):
        raise ValueError("Worker media configuration does not match recorded source clock")
    return run, frames

def snapshot(state, folder, metrics_path, original, expected_original, prompt_ids):
    metrics=c.read(metrics_path)
    run,frames=bind_run(state,metrics)
    if c.sha(original)!=expected_original:
        raise ValueError("Reference input differs from the reviewed asset")
    inputs=metrics.get("inputs",metrics.get("injections",[]))
    if [x["id"] for x in inputs]!=prompt_ids:
        raise ValueError("Incomplete microphone input sequence")
    folder.mkdir(exist_ok=False)
    native_image=run/"input_avatar.png"
    pcm=run/"stream_audio.pcm"
    if any(p.is_symlink() or not p.is_file() for p in (native_image,pcm)):
        raise ValueError("Worker image or real streaming PCM missing")
    shutil.copyfile(native_image,folder/"worker-reference.png")
    original_copy = folder/("original-reference"+original.suffix.lower())
    shutil.copyfile(original,original_copy)
    points=[r["source_index"] for r in frames]
    if any(x<0 for x in points):
        raise ValueError("Negative source-frame index")
    start,stop=min(points)*RATE//FPS,(max(points)+1)*RATE//FPS
    length=2*(stop-start)
    if not 0<length<=RATE*2*300:
        raise ValueError("Unbounded selected source window")
    def interval():
        with pcm.open("rb") as stream:
            stream.seek(start*2)
            data=stream.read(length)
        if len(data)!=length: raise ValueError("Renderer PCM does not cover displayed frame interval")
        return data
    data=interval()
    wav=folder/"driver-24000.wav"
    with wave.open(str(wav),"wb") as stream:
        stream.setparams((1,2,RATE,0,"NONE","not compressed"));stream.writeframes(data)
    with wave.open(str(wav),"rb") as stream:
        if stream.readframes(stream.getnframes())!=data: raise ValueError("PCM container mismatch")
    if digest(interval())!=digest(data) or c.sha(native_image)!=c.sha(folder/"worker-reference.png"):
        raise ValueError("Selected worker input changed while captured")
    samples=array.array("h");samples.frombytes(data)
    if os.sys.byteorder!="little": samples.byteswap()
    if not any(abs(x)>262 for x in samples):
        raise ValueError("Selected stream has no observed voice signal")
    last=max(i for i,x in enumerate(samples) if abs(x)>196)
    tail=(len(samples)-last-1)/RATE
    turn_end=max(x["last_spoken_t_ms"] for x in inputs)
    jumps=[dict(from_index=a,to_index=b) for a,b in zip(points,points[1:]) if b<a or b-a>=10]
    events=[e for e in metrics["logs"] if e["type"] in ("llm_done","asr_final","avatar_audio_start","bot_done","avatar_action_plan","comparison_release_requested")]
    text=next((x.get("text","") for x in events if x["type"]=="llm_done"),"")
    sentences=sentence_text(text)
    quiet=feedback_study.quiet_tail(metrics,prompt_ids)
    comparison=dict(run_id=run.name,receiver_metrics_sha256=c.sha(metrics_path),original_reference_file=original_copy.name,
        original_reference_sha256=expected_original,worker_reference_sha256=c.sha(native_image),source_pcm_path=pcm.name,
        source_pcm_sha256=digest(data),driver_wav_sha256=c.sha(wav),rate=RATE,channels=1,sample_count=len(samples),
        start_sample_in_run=start,end_sample_exclusive_in_run=stop,source_fps=FPS,first_stamp=frames[0],last_stamp=frames[-1],
        source_index_jumps=jumps,source_native_quiet_tail_seconds=tail,measured_incoming_tail=quiet,
        first_reply_text=text,first_reply_text_sentences=sentences,microphone_inputs=inputs,events=events,
        stopped_speaking_mic_time_ms=turn_end,voice_id=demo_assets.VOICES["R5"],no_new_tts=True,
        action_execution_and_visual_quality="review required",original_receiver_video_retained=True)
    c.save(folder/"paired-inputs.json",comparison)
    if prompt_ids==["p02"] and (tail<14 or not quiet["passed"]):
        raise ValueError("White sweater: fewer than 14 seconds of observed silent audio or video")
    if len(prompt_ids)==2 and len(sentences)!=3:
        raise ValueError("Actual first reply text did not contain three sentences")
    return dict(run_id=run.name,manifest_sha256=c.sha(folder/"paired-inputs.json"),inputs_ready=True)

def record(args,origin,voices,selected,observer,recorder):
    from playwright.sync_api import sync_playwright
    plan=c.read(Path(__file__).with_name("comparison-plan.json"))
    if (plan["submitted_user_choice"]["question_item_id"]!=["request_user_input_async","call_b07412c7debe4019935f5af66efcb4e5",0]
            or plan["submitted_user_choice"]["answer"]!="采用，LongCat 新增上限 7.20 元"
            or plan["r13"]["max_cny"]!="9.00" or plan["longcat"]["max_cny"]!="7.20"
            or plan["voice_id"]!=demo_assets.VOICES["R5"]):
        raise ValueError("Comparison execution does not match the reviewed scope")
    state=args.directory
    results={}
    white=state/"page-interaction"/"R5"
    black=state/"captures"/"R5-compare_chin_release"
    voice=next(v for v in voices if v["id"]==demo_assets.VOICES["R5"])
    try:
        page_result=c.read(white/"result.json")
        m=c.read(white/"metrics.json")
        selection=urllib.parse.parse_qs(urllib.parse.urlsplit(m["urls"][-1]).query)
        if selection["voice_id"]!=[voice["id"]] or selection["image_id"]!=[page_result["selected_image"]]:
            raise ValueError("Selected page avatar or voice differs")
        results["white_rest"]=snapshot(state,white/"paired",white/"metrics.json",
             c.ROOT/"inputs/page-upload/gloria.jpg",WHITE,["p02"])
    except (OSError,ValueError,KeyError,IndexError,RuntimeError) as error:
        results["white_rest"]={"inputs_ready":False,"error":str(error)}
    query=dict(voice_id=voice["id"],voice_revision=voice["revision"],lang="zh",image_id=selected["id"],image_revision=selected["revision"])
    fixtures={row["id"]:row for row in recorder.FIXTURES}
    config=dict(query,job_id=args.job_id,calibration=False,voice_label="R5",feedback_study=True,
                gateway_ws=origin.replace("http://","ws://",1)+"/ws?"+urllib.parse.urlencode(query),
                first_input_sha256=fixtures["p11"]["sha256"],input_sha256=[fixtures[i]["sha256"] for i in ("p11","p13")])
    try:
        with sync_playwright() as browser:
            row=recorder.capture(browser,black,config,BLACK_CASE,observer)
        metrics,=black.glob("[0-9]*.json")
        original,=[c.ROOT/part["target"] for part in demo_assets.verify(c.ROOT)["copy_files"] if part["sha256"]==BLACK]
        results["chin_release"]=snapshot(state,black/"paired",metrics,original,BLACK,["p11","p13"])
        results["chin_release"]["recording_checks"]=row.get("mechanical_checks_passed",False)
    except (OSError,ValueError,KeyError,IndexError,RuntimeError) as error:
        results["chin_release"]={"inputs_ready":False,"error":str(error)}
    correct=all(r["inputs_ready"] for r in results.values()) and results["chin_release"].get("recording_checks",False)
    c.save(state/"paired-comparison.json",dict(passed=correct,scenes=results,job_id=args.job_id))
    if not correct: raise RuntimeError("Comparison evidence incomplete; preserve the recordings and original source inputs")
