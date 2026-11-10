import json,subprocess,sys,time
from pathlib import Path
H=Path("deployment/r13-host-step-observe-20261110-r1").resolve()
steps=[("check_admission.py",[]),("revision_operator.py",["upload","AX"]),("revision_operator.py",["upload","AY"]),
("revision_operator.py",["qualify","AX"]),("revision_operator.py",["qualify","AY"]),
("check_vad.py",[]),("check_entry.py",[]),("check_window.py",[]),("check_ports.py",[]),("check_tts_link.py",[]),
("check_allocator.py",[]),("stage.py",["arms"]),("stage.py",["browser"])]
for index,(name,args) in enumerate(steps):
    cmd=[sys.executable,"-X","utf8","-I","-B",str(H/name),*args]
    start=time.time()
    print(json.dumps(dict(step=index,script=name,args=args,state="started")),flush=True)
    result=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    logfile=H/("qualification-"+str(index).zfill(2)+"-"+Path(name).stem+".log")
    logfile.write_text(result.stdout+"\n"+result.stderr,encoding="utf-8")
    progress=dict(step=index,script=name,args=args,exit=result.returncode,elapsed=time.time()-start,log=logfile.name,epoch=time.time())
    (H/"qualification-progress.json").write_text(json.dumps(progress,indent=2)+"\n")
    print(json.dumps(progress),flush=True)
    if result.returncode:
        print((result.stdout+result.stderr)[-5000:],flush=True)
        raise SystemExit(result.returncode)
print("CPU_QUALIFICATION_SEQUENCE_COMPLETED",flush=True)

