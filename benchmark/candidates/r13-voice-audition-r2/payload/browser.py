"""Drive actual RTP speech and record both directions using one isolated browser per call."""
import argparse
import hashlib
import http.server
import json
import os
import re
import statistics
import subprocess
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright
from imageio_ffmpeg import get_ffmpeg_exe
from browser_ports import http_server, browser_port

P = Path(__file__).resolve().parent
FIXTURES = json.loads((P/"fixtures.json").read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def serve(folder, config):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def respond(self, data, kind):
            self.send_response(200)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            name = self.path
            if name == "/fixtures.json":
                return self.respond(json.dumps(dict(config,files=FIXTURES)).encode(),"application/json")
            files = {"/":("av_acceptance.html","text/html; charset=utf-8"),
                     "/acceptance-input-r8.js":("acceptance-input-r8.js","application/javascript"),
                     "/duplex-audio.js":("duplex-audio.js","application/javascript")}
            files.update({"/fixture/"+f["id"]+".wav":("fixtures/"+f["id"]+".wav","audio/wav") for f in FIXTURES})
            if name not in files:return self.send_error(404)
            path,kind=files[name]
            self.respond((P/path).read_bytes(),kind)
        def do_POST(self):
            if self.headers.get("Origin")!=self.server.origin:return self.send_error(403)
            m = re.fullmatch(r"/save/([0-9]{17})\.(json|webm)",self.path)
            if not m:return self.send_error(404)
            n = int(self.headers.get("Content-Length",0))
            if not 0<n<=(200 if m[2]=="webm" else 64)*1024**2:return self.send_error(413)
            final = folder/(m[1]+"."+m[2])
            if final.exists():return self.send_error(409)
            partial = final.with_suffix(final.suffix+".partial")
            with partial.open("xb") as f:
                while n:
                    chunk=self.rfile.read(min(n,1048576))
                    if not chunk:raise EOFError("truncated capture")
                    f.write(chunk)
                    n-=len(chunk)
            if m[2]=="json":
                d=json.loads(partial.read_text())
                assert d["run_id"]==m[1] and d["physical_microphone"] is False
            partial.rename(final)
            self.respond(json.dumps({"saved":final.name}).encode(),"application/json")
    server=http_server(Handler)
    server.origin=f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server

DONE = """({id,count,cpu})=>{
 const inj=injections.filter(x=>x.id===id)[count-1];
 if(!inj)return false;
 const start=inj.last_spoken_t_ms;
 const asr=logs.find(x=>x.type==='asr_final'&&x.t_ms>start-300);
 const answer=logs.find(x=>x.type==='avatar_audio_start'&&x.t_ms>start-300);
 if(!asr||!answer)return false;
 const heard=levels.filter(x=>x.t_ms>answer.t_ms-300 && x.rms>.008);
 if(!heard.length||performance.now()-heard.at(-1).t_ms<1150)return false;
 return cpu||logs.some(x=>x.type==='avatar_status'&&x.state==='idle'&&x.t_ms>answer.t_ms);
}"""

def session(pw, directory, config, warm):
    directory.mkdir()
    stress=directory.name.startswith("stress-")
    config=dict(config,long_id="p11" if stress else "p10", interrupt_id="p12" if stress else "p03",
                delay_ms={"stress-early":350,"stress-late":1850}.get(directory.name,1000))
    server=serve(directory,config)
    result=dict(phase=directory.name,passed=False,browser_http_port=server.server_port)
    browser=None
    page=None
    errors=[]
    try:
        browser=pw.chromium.launch(headless=True,args=["--disable-gpu","--disable-dev-shm-usage","--autoplay-policy=no-user-gesture-required",
             "--disable-background-timer-throttling","--disable-renderer-backgrounding"])
        page=browser.new_page(viewport={"width":1152,"height":900})
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(server.origin)
        page.locator("#connect").click()
        page.wait_for_function("frames.length>15 && !document.getElementById('send').disabled && recorder?.state==='recording'",timeout=65000)
        def query(key, count=1):
            page.locator("#fixture").select_option(key)
            page.locator("#send").click()
            finished(key,count)
        def finished(key,count=1):
            page.wait_for_function(DONE,arg=dict(id=key,count=count,cpu=config["calibration"]),timeout=70000)
        if warm:
            query("p01")
        else:
            query("p02")
            page.wait_for_timeout(15000)
            page.locator("#barge").click()
            page.wait_for_function("id=>injections.some(x=>x.id===id)",arg=config["interrupt_id"],timeout=60000)
            finished(config["interrupt_id"])
            page.wait_for_timeout(15000)
            query("p02",2)
        page.wait_for_timeout(1350)
        result["scenario_complete"]=True
    except Exception as exc:
        result["error"]=str(exc)[:700]
    finally:
        if page:
            try:
                page.screenshot(path=str(directory/"last-frame.png"), timeout=5000)
                if page.evaluate("!closed"):
                    page.locator("#end").click(timeout=4000)
                    page.wait_for_function("document.getElementById('state').textContent.startsWith('已保存')",timeout=45000)
            except Exception as exc: errors.append(str(exc)[:400])
        if browser:browser.close()
        server.shutdown()
        server.server_close()
    result["page_errors"]=errors
    metrics=list(directory.glob("[0-9]*.json")); videos=list(directory.glob("[0-9]*.webm"))
    if len(metrics)==len(videos)==1:
        d=json.loads(metrics[0].read_text())
        assert d["recording_audio_sources"]==["outgoing_input","incoming_avatar"] and d["audio_meter_source"]=="incoming_avatar_only"
        decode=subprocess.run([get_ffmpeg_exe(),"-v","error","-xerror","-i",str(videos[0]),"-map","0:v:0","-map","0:a:0","-f","null","-"],capture_output=True,timeout=65)
        rates=[1000*(y["callbacks"]-x["callbacks"])/(y["t_ms"]-x["t_ms"]) for x,y in zip(d["rtc_stats_samples"],d["rtc_stats_samples"][1:]) if 700<y["t_ms"]-x["t_ms"]<1600]
        result.update(run=d["run_id"],metrics_sha=digest(metrics[0]),video_sha=digest(videos[0]),media_decode=decode.returncode==0,
            rendered_fps_median=round(statistics.median(rates),2) if rates else 0,
            stamped=sum("source_index" in f for f in d["frames"]),frames=len(d["frames"]),
            maps=len(d["generated_frame_maps"]),inputs=[x["id"] for x in d["injections"]],
            interrupts=sum(x["type"] in ("interrupt","calibration_cancelled") for x in d["logs"]))
        result["passed"]=bool(result.get("scenario_complete") and not errors and result["media_decode"] and
            result["rendered_fps_median"]>=17 and result["stamped"] and result["inputs"]==(["p01"] if warm else ["p02",config["long_id"],config["interrupt_id"],"p02"]) and
            (warm or result["interrupts"]>0))
    (directory/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    return result

def main():
    args=argparse.ArgumentParser()
    args.add_argument("arm")
    args.add_argument("--suite",choices=("short","formal"),default="formal")
    args.add_argument("--job-id")
    args.add_argument("--directory",type=Path,required=True)
    args.add_argument("port",type=int)
    opt=args.parse_args()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if opt.arm=="port-check":
        from port_browser_smoke import run
        run(opt.directory)
        return
    assert browser_port(opt.port),"Gateway must use a browser-compatible owned port"
    cpu=opt.arm=="cpu"
    config=dict(job_id=None if cpu else (opt.job_id or opt.directory.parent.name),calibration=cpu,gateway_ws=f"ws://127.0.0.1:{opt.port}/ws")
    out=opt.directory/"captures";out.mkdir()
    tests=[]
    with sync_playwright() as pw:
        names=(["warmup","pair-1","stress-early","stress-late"] if cpu else (["warmup","pair-1"] if opt.suite=="short" else ["warmup","pair-1","pair-2","pair-3","stress-early","stress-late"]))
        for name in names:
            run=session(pw,out/name,config,name=="warmup")
            tests.append(run)
            if not run.get("media_decode"):break
    expected=4 if cpu else (2 if opt.suite=="short" else 6)
    # A failed spoken interrupt is an experimental result; keep the other arm and every attempt.
    usable=len(tests)==expected and all(x.get("media_decode") for x in tests)
    summary=dict(arm=opt.arm,usable=usable,all_cases_passed=all(x["passed"] for x in tests) and len(tests)==expected,sessions=tests)
    (opt.directory/"browser-result.json").write_text(json.dumps(summary,indent=2))
    if not usable or (cpu and not summary["all_cases_passed"]):raise SystemExit(1)

if __name__=="__main__":main()
