"""Same-origin benchmark UI, signaling proxy, and crash-resumable recordings.

Loopback is the default; private-node access requires a scoped bearer key.
Run metadata and fixture hashes are fixed before a session. No inference API
accepts arbitrary files or server addresses.
"""
import argparse,asyncio,hashlib,ipaddress,json,re,secrets,uuid
from pathlib import Path
import httpx
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles

def create_app(config_path,output,upstream,access_token=None):
    config=json.loads(Path(config_path).read_text());output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    fixtures=Path(config.pop('fixture_directory')).resolve();rows={row['id']:row for row in config['fixtures']}
    for key,row in rows.items():
        if not re.fullmatch(r'[a-z0-9_-]+',key):raise ValueError('Invalid fixture ID')
        path=fixtures/(key+'.wav')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Fixture hash mismatch')
    app=FastAPI();locks={}
    @app.middleware('http')
    async def no_stale_measurement_client(request,call_next):
        if access_token is not None and not secrets.compare_digest(request.headers.get('authorization',''),'Bearer '+access_token):
            return JSONResponse({'error':'Unauthorized'},status_code=401)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        return response
    def folder(key):
        if not re.fullmatch(r'[a-f0-9]{32}',key):raise HTTPException(404)
        path=output/key
        if not (path/'owner.json').exists():raise HTTPException(404)
        return path
    @app.get('/')
    async def index():return FileResponse(Path(__file__).parent/'web/index.html')
    app.mount('/web',StaticFiles(directory=Path(__file__).parent/'web'),name='web')
    @app.get('/api/config')
    async def get_config():return config
    @app.get('/fixtures/{name}')
    async def get_fixture(name:str):
        if name not in {key+'.wav' for key in rows}:raise HTTPException(404)
        return FileResponse(fixtures/name,media_type='audio/wav')
    @app.post('/api/offer')
    async def offer(request:Request):
        body=await request.body()
        if len(body)>100000:raise HTTPException(413)
        data=json.loads(body)
        if data.get('type')!='offer' or not isinstance(data.get('sdp'),str):raise HTTPException(400)
        async with httpx.AsyncClient(timeout=60,trust_env=False) as client:
            result=await client.post(upstream.rstrip('/')+'/webrtc/offer',json=data)
        return JSONResponse(result.json(),status_code=result.status_code)
    @app.post('/api/record')
    async def begin(kind:str='presentation-composite'):
        if kind not in {'presentation-composite','decoded-native-output'}:raise HTTPException(400)
        key=uuid.uuid4().hex;path=output/key;path.mkdir()
        (path/'owner.json').write_text(json.dumps({'run':config,'id':key,'kind':kind}));locks[key]=asyncio.Lock()
        return {'id':key}
    @app.put('/api/record/{key}/{sequence}')
    async def chunk(key:str,sequence:int,request:Request):
        path=folder(key)
        if not 0<=sequence<3600:raise HTTPException(400)
        if key not in locks:locks[key]=asyncio.Lock()
        async with locks[key]:
            target=path/f'{sequence:06d}.webm-part';temp=target.with_suffix('.upload')
            if (path/'complete.json').exists():raise HTTPException(409)
            size=0;digest=hashlib.sha256()
            try:
                with temp.open('wb') as stream:
                    async for block in request.stream():
                        size+=len(block)
                        if size>32*1024*1024:raise HTTPException(413)
                        stream.write(block);digest.update(block)
                if not size:raise HTTPException(400)
                if target.exists():
                    if target.stat().st_size!=size or hashlib.sha256(target.read_bytes()).hexdigest()!=digest.hexdigest():raise HTTPException(409)
                    temp.unlink()
                else:temp.replace(target)
                return {'sequence':sequence,'bytes':size,'sha256':digest.hexdigest()}
            finally:
                if temp.exists():temp.unlink()
    @app.post('/api/record/{key}/finish')
    async def finish(key:str,request:Request):
        path=folder(key);body=await request.body()
        if len(body)>32*1024*1024:raise HTTPException(413)
        metrics=json.loads(body)
        if metrics.get('run')!=config:raise HTTPException(400,'Run metadata changed')
        if key not in locks:locks[key]=asyncio.Lock()
        async with locks[key]:
            if (path/'complete.json').exists():return json.loads((path/'complete.json').read_text())
            parts=sorted(path.glob('*.webm-part'))
            if not parts or [p.name for p in parts]!=[f'{i:06d}.webm-part' for i in range(len(parts))]:raise HTTPException(409,'Missing recording chunk')
            digest=hashlib.sha256();size=0
            with (path/'recording.webm.tmp').open('wb') as stream:
                for part in parts:
                    with part.open('rb') as incoming:
                        for block in iter(lambda:incoming.read(1024*1024),b''):stream.write(block);digest.update(block);size+=len(block)
            (path/'recording.webm.tmp').replace(path/'recording.webm');(path/'events.json').write_text(json.dumps(metrics,ensure_ascii=False))
            owner=json.loads((path/'owner.json').read_text())
            receipt={'relative_path':key+'/recording.webm','bytes':size,'sha256':digest.hexdigest(),'chunks':len(parts),'phase':config['phase'],
                     'kind':owner['kind'],'not_physical_audio_test':True,'native_decode_is_not_presentation_timing':True}
            (path/'complete.json').write_text(json.dumps(receipt,indent=2));return receipt
    return app

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--upstream',default='http://127.0.0.1:18381');p.add_argument('--port',type=int,default=18683)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--access-token-file',type=Path);args=p.parse_args()
    if not args.upstream.startswith('http://127.0.0.1:'):raise ValueError('Only a local owned service is allowed')
    address=ipaddress.ip_address(args.host);token=args.access_token_file.read_text().strip() if args.access_token_file else None
    if not address.is_loopback and (not address.is_private or address.is_unspecified or not token or len(token)<32):raise ValueError('Private-node binding requires a scoped access token')
    import uvicorn
    uvicorn.run(create_app(args.config,args.output,args.upstream,token),host=args.host,port=args.port)
if __name__=='__main__':main()
