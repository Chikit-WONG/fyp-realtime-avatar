"""Two-rank public LiveAct worker with bounded local PCM/RGB transport."""
import argparse,io,json,os,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import numpy as np
from services.liveact_stream import StreamState

def make_handler(state,ready):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def reply(self,status,body=b'',kind='application/json'):
            if not isinstance(body,bytes):body=json.dumps(body).encode()
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers()
            if body:self.wfile.write(body)
        def do_GET(self):
            try:
                path=urlsplit(self.path).path
                if path=='/health':return self.reply(200 if ready.is_set() else 503,{'ready':ready.is_set(),'sample_rate':24000,'fps':25,'max_seconds':60,'renderer':'official-liveact-public-adapter'})
                if path.startswith('/block/'):
                    result=state.pop(path.split('/')[-1])
                    if result is None:return self.reply(204)
                    if isinstance(result,str):return self.reply(200,{'done':True})
                    work,frames=result;buffer=io.BytesIO()
                    np.savez(buffer,video=frames,audio=work.pcm,epoch=np.array(work.epoch),block=np.array(work.block),frame_offset=np.array(work.frame_offset))
                    return self.reply(200,buffer.getvalue(),'application/x-numpy-archive')
                return self.reply(404)
            except KeyError:self.reply(410,{'error':'retired'})
            except RuntimeError:self.reply(500,{'error':'renderer_failed'})
            except (BrokenPipeError,ConnectionResetError):pass
        def do_POST(self):
            try:
                url=urlsplit(self.path);length=int(self.headers.get('Content-Length','0'))
                if length<0 or length>24000*10*4:return self.reply(413)
                raw=self.rfile.read(length)
                if not ready.is_set():return self.reply(503,{'error':'not_ready'})
                if url.path=='/turn':return self.reply(200,{'key':state.begin()})
                if url.path.startswith('/cancel/'):
                    state.cancel(url.path.split('/')[-1]);return self.reply(200,{'cancelled':True})
                if url.path.startswith('/audio/'):
                    args=parse_qs(url.query,strict_parsing=True)
                    offset=int(args['offset'][0]);final=args.get('final',['0'])[0]=='1'
                    if len(raw)%4:raise ValueError('Incomplete sample')
                    return self.reply(200,state.append(url.path.split('/')[-1],offset,np.frombuffer(raw,dtype='<f4'),final))
                return self.reply(404)
            except KeyError:self.reply(410,{'error':'retired'})
            except (ValueError,TypeError):self.reply(400,{'error':'invalid_input'})
            except (BrokenPipeError,ConnectionResetError):pass
    return Handler

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--wav2vec',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18233);parser.add_argument('--receipt',type=Path,required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm allocation required')
    from services.liveact_model import LiveActModel
    model=LiveActModel(args.source,args.checkpoint,args.wav2vec,args.reference)
    import torch.distributed as dist
    control=dist.new_group(backend='gloo');state=StreamState();ready=threading.Event();server=None
    if model.rank==0:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(state,ready));server.daemon_threads=True
        threading.Thread(target=server.serve_forever,daemon=True).start()
    # Warm through the actual public attention/VAE path before accepting a user.
    warm=StreamState();key=warm.begin();warm.append(key,0,np.zeros(24000*3,np.float32),True)
    while True:
        # Only rank zero schedules: all ranks must observe the same end marker.
        packet=[warm.take_work() if model.rank==0 else None];dist.broadcast_object_list(packet,src=0,group=control);job=packet[0]
        if job is None:break
        frames=model.render(job)
        # Rank one never advances its independent scheduler; rank zero controls subsequent warm blocks.
        if model.rank==0:warm.complete(job,frames);warm.pop(key)
    dist.barrier()
    if model.rank==0:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        args.receipt.write_text(json.dumps({'ready':True,'job_id':os.environ['SLURM_JOB_ID'],'renderer':'public-liveact','world_size':2,'width':512,'height':512,
            'fps':25,'sample_rate':24000,'gemm':'bf16','kv':'bf16','attention':'upstream SAGE_FP8_SM90','compile':False,'reference_sha256':__import__('hashlib').sha256(args.reference.read_bytes()).hexdigest()}))
        ready.set()
    try:
        while True:
            if model.rank==0:
                job=state.take_work()
                if job is None:
                    with state.lock:state.lock.wait(.02)
            else:job=None
            packet=[job];dist.broadcast_object_list(packet,src=0,group=control);job=packet[0]
            if job is None:continue
            frames=model.render(job)
            if model.rank==0:state.complete(job,frames)
    finally:
        ready.clear()
        if server:server.shutdown()
        dist.destroy_process_group()
if __name__=='__main__':main()
