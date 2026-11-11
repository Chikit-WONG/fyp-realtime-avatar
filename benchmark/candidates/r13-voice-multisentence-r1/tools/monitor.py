"""Single local owner. Queue time is not consumption; never resubmit/release."""
from contextlib import contextmanager
import importlib.util,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent

@contextmanager
def single_owner(path):
    import msvcrt
    f=path.open('a+b');held=False
    try:
        if path.stat().st_size==0:f.write(b'\0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);held=True;yield
    finally:
        if held:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        f.close()

def finish_terminal(op,binding,exporter,note):
    op.remote('terminal',binding);note('settling');result=op.settle()
    note('exporting',settlement=result['settlement'])
    exporter()
    note('export_ready_for_listening_review')

def main():
    with single_owner(H/'monitor.lock'):
        sp=importlib.util.spec_from_file_location('reference_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
        binding=op.binding();previous=None;failures=0
        def note(stage,**detail):
            row=dict(stage=stage,binding=binding,pid=os.getpid(),checked_epoch=time.time(),**detail)
            temporary=H/('monitor-'+str(os.getpid())+'.tmp');temporary.write_text(json.dumps(row,indent=2)+'\n');temporary.replace(H/'monitor-current.json')
        try:
            while True:
                try:s=op.remote('status',binding)
                except Exception as e:
                    failures+=1;note('status_retry',failures=failures,error=type(e).__name__)
                    if failures>=6:raise
                    time.sleep(45);continue
                failures=0;f=s['scheduler'] or {};a=s['accounting'];state=f.get('JobState') or (a[1] if a else None)
                key=(state,f.get('Reason'),bool(s['evidence']['service-ready.json']))
                note('observing',state=state,reason=f.get('Reason'),service_ready=key[2])
                if key!=previous:
                    event=dict(job=binding['job'],state=state,reason=key[1],service_ready=key[2],epoch=time.time())
                    with (H/'monitor.jsonl').open('a') as f2:f2.write(json.dumps(event)+'\n')
                    print(json.dumps(event),flush=True);previous=key
                if a and a[1].split()[0].rstrip('+') in op.guard.TERMINAL_STATES and not s['queue'] and not s['line_queue']:break
                time.sleep(100 if state=='PENDING' else 32)
            es=importlib.util.spec_from_file_location('owned_export',H/'export.py');exporter=importlib.util.module_from_spec(es);es.loader.exec_module(exporter)
            finish_terminal(op,binding,exporter.main,note)
        except BaseException as e:note('stopped',error=type(e).__name__);raise
if __name__=='__main__':main()
