"""The five original-speed sessions run in a private Chromium process on the compute node."""
import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.parse
import zlib

import browser_ports
import demo_assets
import feedback_study
from full_browser import PlanObserver, fetch
import reference_contract as c
from playwright.async_api import async_playwright

HERE = PAYLOAD = Path(__file__).resolve().parent
DEFAULT_OUT = c.ROOT / 'inputs/personal'
CORE = ('duplex-audio.js','acceptance-input-r8.js','capture_contract.js','full-capture.js')


def digest(data):
    return hashlib.sha256(data).hexdigest()


@asynccontextmanager
async def chromium():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=[
            '--disable-gpu', '--disable-dev-shm-usage', '--autoplay-policy=no-user-gesture-required',
            '--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
        try:
            yield await browser.new_page(viewport={'width':1152,'height':950})
        finally:
            await browser.close()


async def navigate(page, origin):
    await page.goto(origin + '/', wait_until='domcontentloaded')
    await page.wait_for_function("typeof endpointProof === 'function'")


class CaptureDeadline(Exception):
    pass


@contextmanager
def pages(folder, config, files, out=DEFAULT_OUT):
    by_id = {r["id"]:r for r in files}
    static = {"/"+name:(PAYLOAD/name,"text/javascript") for name in CORE}
    static["/real_input.js"]=(HERE/"real_input.js","text/javascript")
    html=(PAYLOAD/"full_capture.html").read_text(encoding="utf-8")
    html=html.replace("</html>",'<script src="/real_input.js"></script></html>')
    active_id=[None]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_): pass
        def send(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Referrer-Policy","no-referrer")
            self.end_headers()
            try: self.wfile.write(data)
            except (ConnectionResetError,BrokenPipeError): pass
        def owned(self):
            return self.headers.get("Host")==self.server.origin.removeprefix("http://")
        def do_GET(self):
            if not self.owned(): return self.send_error(403)
            if self.path=="/": return self.send(html.encode(),"text/html; charset=utf-8")
            if self.path=="/fixtures.json":
                return self.send(json.dumps(dict(config,files=files)).encode(),"application/json")
            if self.path in static:
                path,mime=static[self.path]
                return self.send(path.read_bytes(),mime)
            m=re.fullmatch(r"/fixture/(q0[1-9])\.wav",self.path)
            if not m or m[1] not in by_id: return self.send_error(404)
            row=by_id[m[1]]
            data=(out/"audio"/row["path"]).read_bytes()
            if digest(data)!=row["sha256"]: return self.send_error(409)
            self.send(data,"audio/wav")
        def do_POST(self):
            if folder is None or not self.owned() or self.headers.get("Origin")!=self.server.origin:
                return self.send_error(403)
            m=re.fullmatch(r"/save/([0-9]{17})\.(json|webm)",self.path)
            if not m: return self.send_error(404)
            with self.server.guard:
                if active_id[0] not in (None,m[1]): return self.send_error(409)
                active_id[0]=m[1]
            try: size=int(self.headers.get("Content-Length","0"))
            except ValueError: return self.send_error(400)
            ext=m[2]
            if not 0<size<=(96 if ext=="json" else 256)*1024**2: return self.send_error(413)
            target=folder/("metrics.json" if ext=="json" else "original.webm")
            temp=target.with_suffix(target.suffix+".partial")
            if temp.exists() or target.exists(): return self.send_error(409)
            try:
                self.connection.settimeout(25)
                with temp.open("xb") as f:
                    while size:
                        data=self.rfile.read(min(size,1024*1024))
                        if not data: raise EOFError("incomplete browser save")
                        f.write(data)
                        size-=len(data)
                if ext=="json":
                    obj=json.loads(temp.read_bytes())
                    if not (obj["run_id"]==m[1] and obj["bound_job"]==config["job_id"] and
                            obj["calibration"] is config["calibration"] and
                            obj["physical_microphone"] is False and
                            obj["recording_audio_sources"]==["outgoing_input","incoming_avatar"]):
                        raise ValueError("capture binding differs")
                temp.rename(target)
                self.send(b'{"saved":true}',"application/json")
            except (OSError,ValueError,EOFError,KeyError) as exc:
                self.send_error(422,type(exc).__name__)
    server=browser_ports.http_server(Handler)
    server.origin=f"http://127.0.0.1:{server.server_port}"
    server.guard=threading.Lock()
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try: yield server.origin
    finally:
        server.shutdown()
        thread.join(5)
        server.server_close()

async def cpu_check(files):
    # CPU-only: decode all nine in Chrome; no WebSocket, avatar session or GPU access.
    with pages(None,{"job_id":"CPU_INPUT_CHECK","calibration":True},files) as origin:
        async with chromium() as page:
            await navigate(page,origin)
            await page.evaluate("fixtures().then(()=>true)")
            rows=await page.evaluate("""[...buffers].map(([id,b])=>({id,frames:b.length,channels:b.numberOfChannels,rate:b.sampleRate}))""")
            safe=await page.evaluate("closed===true && !pc && !ws && !recorder && injections.length===0")
    expect=[dict(id=f["id"],frames=f["samples"],channels=f["channels"],rate=f["sample_rate"]) for f in files]
    if not safe or rows!=expect: raise ValueError("Chrome input decode mismatch or unexpected transport")
    return dict(browser_decoded_all=True,rows=rows,real_avatar_sessions=0)

async def capture(page, folder, cfg, scene, files, observe, allowed):
    ids=[f"q{n:02d}" for n in scene["takes"]]
    case=scene["name"]
    def guard():
        msg=allowed()
        if msg: raise CaptureDeadline(msg)
    async def wait_for(expr,seconds,label,action=False):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            guard()
            if await page.evaluate("logs.some(e=>['busy','error','client_error','websocket_closed'].includes(e.type))"):
                raise RuntimeError("The public session is busy, closed or reported an error")
            if action:
                key=await page.evaluate("bindingForPlan()")
                if key:
                    value=await observe(key)
                    if value:
                        await page.evaluate("fullObserve("+json.dumps(value,ensure_ascii=True)+");true")
            if await page.evaluate(expr): return
            await asyncio.sleep(.12 if action or label=="speech cue" else .25)
        raise TimeoutError(label)
    result={"scene":case,"title":scene["label"],"takes":scene["takes"],"job":cfg["job_id"],
            "original_speed":True,"input":"user prerecorded microphone","outcome":"incomplete",
            "perceptual_review_pending":True,"started":time.time()}
    with pages(folder,cfg,files) as origin:
        await navigate(page,origin)
        started=False
        try:
            guard()
            started=True
            await page.evaluate("connect().then(()=>true)")
            await wait_for("pc?.connectionState==='connected' && analyser && frames.filter(f=>Number.isInteger(f.source_index)).length>=15",360,"return audio/video")
            await page.evaluate(f"inject('{ids[0]}').then(()=>true)")
            action=case in ("stop","change")
            if case in ("barge","stop","change"):
                flag="true" if action else "false"
                await wait_for(f"sendInterruption('{ids[1]}',{flag})",100,"action cue" if action else "speech cue",action=action)
                if action:
                    await wait_for("logs.some(e=>e.type==='human_voice_onset_check')",20,"onset evidence",action=True)
            else:
                await wait_for(f"completedReply('{ids[0]}')",125,"first complete answer")
                if case=="context":
                    await wait_for("("+feedback_study.CAPTURE_TAIL+")("+json.dumps(ids[:1])+")",65,"14 seconds of answer-end silence")
                await page.evaluate(f"event('after_complete_previous_reply',{{next_id:'{ids[1]}'}});inject('{ids[1]}').then(()=>true)")
            if case=="stop":
                await wait_for("("+feedback_study.STOP_DONE+")('q08') && heardHandDown('q08')",110,"spoken stop")
            elif case=="gesture":
                await wait_for("heardHandDown('q06')",80,"spoken hand release")
                # Retain any generated reply and wait for silence after the final command.
                await wait_for("("+feedback_study.CAPTURE_TAIL+")("+json.dumps(ids)+")",105,"release tail")
            else:
                await wait_for(f"completedReply('{ids[1]}')",135,"complete final reply")
            await wait_for("("+feedback_study.CAPTURE_TAIL+")("+json.dumps(ids)+")",75,"ending and tail")
            result["outcome"]="recorded"
        except CaptureDeadline as exc:
            result.update(outcome="yielded",detail=str(exc))
        except Exception as exc:
            result["detail"]=type(exc).__name__+": "+str(exc)
        finally:
            if started:
                try:
                    result["proof"]=await page.evaluate("endpointProof()")
                    # Close our own public call immediately; save operations may take longer than a CDP timeout.
                    await page.evaluate("window.captureSave='pending';end().then(()=>{window.captureSave='done'},e=>{window.captureSave=String(e)});true")
                    for _ in range(230):
                        saved=await page.evaluate("window.captureSave")
                        if saved!="pending": break
                        await asyncio.sleep(.2)
                    if saved!="done": result["save_error"]=str(saved)
                except Exception as exc: result["save_error"]=str(exc)
    result["ended"]=time.time()
    return result

def checked_inputs():
    manifest = c.read(DEFAULT_OUT/'manifest.json')
    seq = [(s['name'], s['takes']) for s in manifest['scenes']]
    assert seq == [('context',[1,2]),('barge',[3,4]),('gesture',[5,6]),('stop',[7,8]),('change',[7,9])]
    assert manifest['image_id'] == demo_assets.IMAGE and manifest['voice_id'] == demo_assets.VOICES['R5']
    rows=manifest['files']
    assert [r['id'] for r in rows] == [f'q{n:02d}' for n in range(1,10)]
    assert sum(r['samples'] for r in rows) == manifest['sample_frames_total'] == 3257344
    for i,r in enumerate(rows,1):
        assert r['path'] == f'take-{i:02d}.wav' and c.sha(DEFAULT_OUT/'audio'/r['path']) == r['sha256']
    return manifest


async def record(args, manifest):
    state=args.directory
    c.need(state == c.ROOT/'state'/args.job_id/'full', 'wrong recording directory')
    binding=c.read(c.ROOT/'payload/job-binding.json')
    c.need(binding['job']==args.job_id, 'wrong job attachment')
    files=c.sources(c.ROOT,[__file__]);c.qualification(c.ROOT,files,binding);c.execution_freeze(c.ROOT,files)
    demo_assets.verify(c.ROOT)
    ready=c.read(state.parent/'service-ready.json')
    c.need(ready['binding']==binding and ready['ports']['engine']==args.engine_port and
           ready['ports']['liveact']==args.worker_port, 'service identity differs')
    origin=f'http://127.0.0.1:{args.engine_port}'
    voice=next(v for v in fetch(origin+'/api/voices?lang=zh')['voices'] if v['id']==manifest['voice_id'])
    image=next(v for v in fetch(origin+'/api/images')['images'] if v['id']==manifest['image_id'])
    query=dict(voice_id=voice['id'], voice_revision=voice['revision'], image_id=image['id'], image_revision=image['revision'], lang='zh')
    observer=PlanObserver(state,args.worker_port)
    async def observe(key):
        run=key.get('run','');code=key.get('code')
        if not re.fullmatch('[a-zA-Z0-9_-]{1,128}',run) or type(code)!=int or (zlib.crc32(run.encode()) & 65535)!=code:
            return None
        try:
            result=await asyncio.to_thread(observer.observe,code)
        except (OSError, ValueError):
            return None
        return result if result and result['run_id']==run else None
    def cutoff():
        if time.time() >= ready['deadline_epoch']-35: return 'recording deadline'
    root=state/'captures'
    root.mkdir()
    results=[]
    for scene in manifest['scenes']:
        if cutoff(): break
        folder=root/scene['name'];folder.mkdir()
        cfg=dict(query, job_id=args.job_id, calibration=False,voice_label='R5',scenario=scene['name'],
                 scenario_label='真人预录提问 · '+scene['label'],
                 gateway_ws=f'ws://127.0.0.1:{args.engine_port}/ws?'+urllib.parse.urlencode(query))
        c.save(folder/'selection.json',cfg)
        print('Start scene',scene['name'],flush=True)
        try:
            async with chromium() as page:
                result=await capture(page,folder,cfg,scene,manifest['files'],observe,cutoff)
        except Exception as exc:
            result=dict(job=args.job_id,scene=scene['name'],takes=scene['takes'],outcome='incomplete',detail=f'{type(exc).__name__}: {exc}')
        if (folder/'original.webm').is_file():
            result['original_video_sha256']=c.sha(folder/'original.webm')
        if (folder/'metrics.json').is_file():
            result['metrics_sha256']=c.sha(folder/'metrics.json')
        c.save(folder/'result.json',result);results.append(result)
        print('End scene',scene['name'],result['outcome'],result.get('detail',''), flush=True)
    complete=len(results)==5 and all(r['outcome']=='recorded' and not r.get('save_error') and
                     r.get('original_video_sha256') and r.get('metrics_sha256') for r in results)
    c.save(state/'browser-result.json',dict(binding=binding,capture_complete=complete,all_cases_passed=False,
        perceptual_review_pending=True, local_gallery_verification_pending=True,sessions=results))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--job-id');parser.add_argument('--directory',type=Path)
    parser.add_argument('--engine-port',type=int);parser.add_argument('--worker-port',type=int)
    args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    manifest=checked_inputs()
    if args.check_inputs:
        assert all(x is None for x in (args.job_id,args.directory,args.engine_port,args.worker_port))
        print(json.dumps(asyncio.run(cpu_check(manifest['files']))));return
    assert args.job_id and args.directory and browser_ports.browser_port(args.engine_port) and 1<=args.worker_port<=65535
    asyncio.run(record(args,manifest))


if __name__=='__main__':
    main()

